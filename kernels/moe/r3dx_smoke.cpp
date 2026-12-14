/* r3dx_smoke.cpp -- runtime smoke for the libr3dx slice on gfx1100 (RX 7900 XTX).
 *
 * Build + run (host has hipcc; the container does not):
 *   cd kernels/moe && /opt/rocm/bin/hipcc --offload-arch=gfx1100 -std=c++17 -O2 \
 *     -ffp-contract=off -I. -I/tmp/radiance_prefix/include/radiance r3dx_smoke.cpp \
 *     -L/tmp/r3dx_build/radiance_home/kernels -lr3dx \
 *     -Wl,-rpath,/tmp/r3dx_build/radiance_home/kernels -o /tmp/r3dx_smoke
 *   /tmp/r3dx_smoke
 *
 * Every operand lives in a device buffer (DevBuf): this ROCm stack faults -- "page not
 * present" -- on a bare host pointer handed to a kernel, so inputs are copied H2D and the
 * outputs D2H before the CPU reference compares them.
 *
 * Three checks, each against a CPU reference built from the operand-level law in the units'
 * header comments:
 *   1. moe_scatter_inv -> moe_gather_inv roundtrip (M=2, n_expert=256, top_k=8, n=64): the
 *      inverse table is the stable sort's exact inverse (one out-of-range id dropped, exercising
 *      the -1 path), and the gather reproduces sum_j w[t,j]*y_expert[inv[t,j],c] plus the shared
 *      arm with the kernel's two bf16 roundings -- in the bf16-weight and f32-weight forms.
 *   2. gemm_nt_q_multi (M=2, K=256, group 128, N0=32 and N1=16 sharing a0): the i8a8 group law
 *      term = round_f32(round_f32(dot_i8 * sa) * sbf), accumulated ascending in f32, compared
 *      bit for bit.
 *   3. gemm_nt_multi (M=2, K=32, N0=16 and N1=8 sharing a0): f32-accumulated bf16 dots through
 *      the vendored m16 kernel (split-K sk=4), compared to 1 bf16 ulp -- the reduce order is the
 *      kernel's, not the reference's.
 */

#include <hip/hip_runtime.h>
#include <rad_abi.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
int      r3dx_rad_moe_scatter_inv(const RadArgs* a, RadStream s);
int64_t  r3d_rad_moe_scatter_scratch(const RadArgs* a);
int      r3dx_rad_moe_gather_inv(const RadArgs* a, RadStream s);
int      r3dx_rad_gemm_i8a8_multi(const RadArgs* a, RadStream s);
int      r3dx_rad_gemm_nt_multi(const RadArgs* a, RadStream s);
int64_t  r3dx_rad_gemm_nt_multi_scratch(const RadArgs* a);
}

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) {                              \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); return 1; } } while (0)
#define CKV(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) {                              \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); abort(); } } while (0)

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { printf("  FAIL: "); printf(__VA_ARGS__);         \
    printf("\n"); ++failures; } } while (0)

/* -- device buffer ---------------------------------------------------------------------- */
struct DevBuf {
    void*  p = nullptr;
    size_t bytes = 0;
    explicit DevBuf(size_t n) : bytes(n) { CKV(hipMalloc(&p, n ? n : 1)); }
    ~DevBuf() { (void)hipFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void to_dev(const void* h) { CKV(hipMemcpy(p, h, bytes, hipMemcpyHostToDevice)); }
    void to_host(void* h) const { CKV(hipMemcpy(h, p, bytes, hipMemcpyDeviceToHost)); }
};

/* -- host bf16 -------------------------------------------------------------------------- */
static inline float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
static inline uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }
static inline int bf_ulp_diff(uint16_t x, uint16_t y) {  /* distance on the bf16 number line */
    int32_t ix = (x & 0x8000) ? (int32_t)x - 0x8000 : (int32_t)x;   /* monotone mapping */
    int32_t iy = (y & 0x8000) ? (int32_t)y - 0x8000 : (int32_t)y;
    int d = ix > iy ? ix - iy : iy - ix;
    return d > 1 ? 2 : d;                                       /* 0 = equal, 1 = one ulp */
}

/* -- tensor / args builders ---------------------------------------------------------------- */
static RadTensor ten(void* p, uint32_t dt, std::vector<int64_t> shape) {
    RadTensor t{}; t.data = p; t.dtype = dt; t.rank = (uint32_t)shape.size();
    int64_t st = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) { t.shape[i] = shape[i]; t.stride[i] = st; st *= shape[i]; }
    return t;
}
static RadTensor nullten() { RadTensor t{}; return t; }

static uint32_t g_state = 12345u;
static uint32_t rnd() { g_state = g_state * 1664525u + 1013904223u; return g_state; }
static float    rnd_f(float lo, float hi) { return lo + (hi - lo) * (float)(rnd() >> 8) / 16777216.0f; }

/* 1. the inverted-index MoE pair ------------------------------------------------------------------------- */
static int test_moe() {
    printf("[1] moe_scatter_inv + moe_gather_inv (M=2, n_expert=256, top_k=8, n=64)\n");
    constexpr int M = 2, TOPK = 8, NE = 256, T = M * TOPK, N = 64;

    std::vector<int32_t> ids(T);
    for (int t = 0; t < M; ++t)
        for (int j = 0; j < TOPK; ++j)
            ids[t * TOPK + j] = (t == 0 && j == 7) ? 300 : (int32_t)((t * TOPK + j * 7) % NE);
    /* slot (0,7) is out of range -> dropped, inv = -1; the rest are in range and distinct
     * within a token. */

    std::vector<int32_t> sorted(T, -7), off(NE + 1, -7), cnt(NE, -7), inv(T, -7);
    DevBuf d_ids((size_t)T * sizeof(int32_t)), d_sorted((size_t)T * sizeof(int32_t)),
           d_off((size_t)(NE + 1) * sizeof(int32_t)), d_cnt((size_t)NE * sizeof(int32_t)),
           d_inv((size_t)T * sizeof(int32_t));
    d_ids.to_dev(ids.data());
    d_sorted.to_dev(sorted.data());
    d_off.to_dev(off.data());
    d_cnt.to_dev(cnt.data());
    d_inv.to_dev(inv.data());
    RadTensor tids  = ten(d_ids.p,   RAD_I32, { T });
    RadTensor tsrt  = ten(d_sorted.p, RAD_I32, { T });
    RadTensor toff  = ten(d_off.p,   RAD_I32, { NE + 1 });
    RadTensor tcnt  = ten(d_cnt.p,   RAD_I32, { NE });
    RadTensor tinv  = ten(d_inv.p,   RAD_I32, { T });

    RadParam pp[] = { RAD_INT("M", M), RAD_INT("n_expert", NE), RAD_INT("top_k", TOPK),
                      RAD_INT("expert_base", 0) };
    RadTensor tt[] = { tids, tsrt, toff, tcnt, tinv };
    RadArgs sa{}; sa.t = tt; sa.n_t = 5; sa.p = pp; sa.n_p = 4;
    const int64_t need = r3d_rad_moe_scatter_scratch(&sa);
    CHECK(need == 0, "scatter scratch hook said %lld at T=%d <= %d", (long long)need, T, 1024);
    sa.scratch_bytes = need;

    int rc = r3dx_rad_moe_scatter_inv(&sa, nullptr);
    CK(hipDeviceSynchronize());
    CHECK(rc == 0, "scatter_inv rc=%d", rc);
    d_sorted.to_host(sorted.data());
    d_off.to_host(off.data());
    d_cnt.to_host(cnt.data());
    d_inv.to_host(inv.data());

    /* the stable count sort on the CPU: experts ascending, slots ascending inside an expert */
    std::vector<int32_t> cnt2(NE, 0), sorted2(T, -1), inv2(T, -1);
    for (int i = 0; i < T; ++i) if (ids[i] >= 0 && ids[i] < NE) ++cnt2[ids[i]];
    std::vector<int32_t> off2(NE + 1, 0);
    for (int e = 0; e < NE; ++e) off2[e + 1] = off2[e] + cnt2[e];
    int pos = 0;
    for (int e = 0; e < NE; ++e)
        for (int i = 0; i < T; ++i)
            if (ids[i] == e) { sorted2[pos] = i; inv2[i] = pos++; }
    for (int i = 0; i < T; ++i)
        CHECK(sorted[i] == sorted2[i], "sorted[%d]=%d want %d", i, sorted[i], sorted2[i]);
    for (int i = 0; i < T; ++i)
        CHECK(inv[i] == inv2[i], "inv[%d]=%d want %d", i, inv[i], inv2[i]);
    for (int e = 0; e < NE; ++e) {
        CHECK(cnt[e] == cnt2[e], "cnt[%d]=%d want %d", e, cnt[e], cnt2[e]);
        CHECK(off[e] == off2[e], "off[%d]=%d want %d", e, off[e], off2[e]);
    }
    CHECK(inv[7] == -1, "dropped slot's inv=%d want -1", inv[7]);

    /* the gather over that table, shared arm on, in both weight forms */
    std::vector<uint16_t> ye(T * N), ew(TOPK * M), sh(M * N), sg(M), y(M * N, 0);
    std::vector<float> ew32(M * TOPK);
    for (auto& v : ye) v = f2bf(rnd_f(-1.f, 1.f));
    for (int i = 0; i < M * TOPK; ++i) { ew[i] = f2bf(rnd_f(0.05f, 2.05f)); ew32[i] = rnd_f(0.05f, 2.05f); }
    for (auto& v : sh) v = f2bf(rnd_f(-1.f, 1.f));
    for (auto& v : sg) v = f2bf(rnd_f(-1.f, 1.f));
    DevBuf d_ye((size_t)T * N * sizeof(uint16_t)), d_ew((size_t)TOPK * M * sizeof(uint16_t)),
           d_ew32((size_t)M * TOPK * sizeof(float)), d_sh((size_t)M * N * sizeof(uint16_t)),
           d_sg((size_t)M * sizeof(uint16_t)), d_y((size_t)M * N * sizeof(uint16_t));
    d_ye.to_dev(ye.data());
    d_ew.to_dev(ew.data());
    d_ew32.to_dev(ew32.data());
    d_sh.to_dev(sh.data());
    d_sg.to_dev(sg.data());

    for (int form = 0; form < 2; ++form) {
        const bool f32w = form == 1;
        RadTensor ty  = ten(d_y.p,   RAD_BF16, { M, N });
        RadTensor tye = ten(d_ye.p,  RAD_BF16, { T, N });
        RadTensor twe = f32w ? ten(d_ew32.p, RAD_F32, { M, TOPK }) : ten(d_ew.p, RAD_BF16, { M, TOPK });
        RadTensor tsh = ten(d_sh.p,  RAD_BF16, { M, N });
        RadTensor tsg = ten(d_sg.p,  RAD_BF16, { M });
        RadParam pg[] = { RAD_INT("M", M), RAD_INT("n", N), RAD_INT("top_k", TOPK),
                          RAD_STR("act", "sigmoid") };
        RadTensor tg[] = { tye, twe, ten(d_inv.p, RAD_I32, { T }), tsh, tsg, ty };
        RadArgs ga{}; ga.t = tg; ga.n_t = 6; ga.p = pg; ga.n_p = 4;
        for (auto& v : y) v = 0;
        d_y.to_dev(y.data());
        int grc = r3dx_rad_moe_gather_inv(&ga, nullptr);
        CK(hipDeviceSynchronize());
        CHECK(grc == 0, "gather_inv(%s) rc=%d", f32w ? "f32w" : "bf16w", grc);
        d_y.to_host(y.data());
        int exact = 0, worst = 0;
        for (int t = 0; t < M; ++t) {
            const float gate = 1.0f / (1.0f + std::exp(-bf2f(sg[t])));
            for (int c = 0; c < N; ++c) {
                float acc = 0.0f;
                for (int j = 0; j < TOPK; ++j) {
                    const int i = inv[t * TOPK + j];
                    if (i < 0) continue;
                    const float wj = f32w ? ew32[t * TOPK + j] : bf2f(ew[t * TOPK + j]);
                    acc += wj * bf2f(ye[(size_t)i * N + c]);
                }
                const uint16_t g = f2bf(acc);
                const uint16_t p = f2bf(bf2f(sh[(size_t)t * N + c]) * gate);
                const uint16_t want = f2bf(bf2f(p) + bf2f(g));
                const int d = bf_ulp_diff(y[(size_t)t * N + c], want);
                if (d == 0) ++exact;
                if (d > worst) worst = d;
            }
        }
        printf("  %s-weight form: %d/%d exact, worst ulp %d\n", f32w ? "f32" : "bf16", exact, M * N, worst);
        CHECK(worst <= 1, "gather_inv %s-weight: worst bf16 ulp diff %d > 1", f32w ? "f32" : "bf16", worst);
    }
    return 0;
}

/* 2. gemm_nt_q_multi ------------------------------------------------------------------------------------ */
static int test_i8a8_multi() {
    printf("[2] gemm_nt_q_multi (M=2, K=256, group 128, N0=32 + N1=16 on one activation)\n");
    constexpr int M = 2, K = 256, G = 2, N0 = 32, N1 = 16;

    std::vector<int8_t> a((size_t)M * K);
    std::vector<float>  as((size_t)M * G);
    std::vector<int8_t> b0((size_t)N0 * K), b1((size_t)N1 * K);
    std::vector<uint16_t> bs0((size_t)N0 * G), bs1((size_t)N1 * G);
    std::vector<uint16_t> y0((size_t)M * N0), y1((size_t)M * N1);
    for (auto& v : a)  v = (int8_t)(rnd() >> 24);
    for (auto& v : as) v = rnd_f(0.005f, 0.05f);
    for (auto& v : b0) v = (int8_t)(rnd() >> 24);
    for (auto& v : b1) v = (int8_t)(rnd() >> 24);
    for (auto& v : bs0) v = f2bf(rnd_f(0.005f, 0.05f));
    for (auto& v : bs1) v = f2bf(rnd_f(0.005f, 0.05f));

    DevBuf d_a((size_t)M * K * sizeof(int8_t)), d_as((size_t)M * G * sizeof(float)),
           d_b0((size_t)N0 * K * sizeof(int8_t)), d_b1((size_t)N1 * K * sizeof(int8_t)),
           d_bs0((size_t)N0 * G * sizeof(uint16_t)), d_bs1((size_t)N1 * G * sizeof(uint16_t)),
           d_y0((size_t)M * N0 * sizeof(uint16_t)), d_y1((size_t)M * N1 * sizeof(uint16_t));
    d_a.to_dev(a.data());
    d_as.to_dev(as.data());
    d_b0.to_dev(b0.data());
    d_b1.to_dev(b1.data());
    d_bs0.to_dev(bs0.data());
    d_bs1.to_dev(bs1.data());

    std::vector<RadTensor> t(21, nullten());          /* kRadSo_105's 21 operands; nulls unused */
    t[0]  = ten(d_a.p,   RAD_I8,   { M, K });
    t[1]  = ten(d_as.p,  RAD_F32,  { M, G });
    t[6]  = ten(d_b0.p,  RAD_I8,   { N0, K });
    t[7]  = ten(d_bs0.p, RAD_BF16, { N0, G });
    t[8]  = ten(d_b1.p,  RAD_I8,   { N1, K });
    t[9]  = ten(d_bs1.p, RAD_BF16, { N1, G });
    t[16] = ten(d_y0.p,  RAD_BF16, { M, N0 });
    t[17] = ten(d_y1.p,  RAD_BF16, { M, N1 });

    RadParam pp[] = { RAD_INT("M", M), RAD_INT("K", K), RAD_INT("group", 128),
                      RAD_STR("dtype", "i8a8"),
                      RAD_INT("N0", N0), RAD_INT("N1", N1), RAD_INT("N2", 0),
                      RAD_INT("N3", 0), RAD_INT("N4", 0),
                      RAD_INT("src0", 0), RAD_INT("src1", 0), RAD_INT("src2", 0),
                      RAD_INT("src3", 0), RAD_INT("src4", 0) };
    RadArgs sa{}; sa.t = t.data(); sa.n_t = 21; sa.p = pp;
    sa.n_p = (int)(sizeof pp / sizeof pp[0]);
    int rc = r3dx_rad_gemm_i8a8_multi(&sa, nullptr);
    CK(hipDeviceSynchronize());
    CHECK(rc == 0, "gemm_nt_q_multi rc=%d", rc);
    d_y0.to_host(y0.data());
    d_y1.to_host(y1.data());

    /* the group law, bit for bit: term = round_f32(round_f32(dot_i8 * sa) * sbf), ascending g */
    int exact = 0, total = 0, worst = 0;
    for (int slice = 0; slice < 2; ++slice) {
        const int Ni = slice == 0 ? N0 : N1;
        const int8_t*  b  = slice == 0 ? b0.data() : b1.data();
        const uint16_t* bs = slice == 0 ? bs0.data() : bs1.data();
        uint16_t* y = slice == 0 ? y0.data() : y1.data();
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < Ni; ++n) {
                float acc = 0.0f;
                for (int g = 0; g < G; ++g) {
                    int32_t sub = 0;
                    for (int k = 0; k < 128; ++k)
                        sub += (int32_t)a[(size_t)m * K + g * 128 + k] *
                               (int32_t)b[(size_t)n * K + g * 128 + k];
                    const float t1 = (float)sub * as[(size_t)m * G + g];
                    const float t2 = t1 * bf2f(bs[(size_t)n * G + g]);
                    acc += t2;
                }
                const uint16_t want = f2bf(acc);
                ++total;
                const int d = bf_ulp_diff(y[(size_t)m * Ni + n], want);
                if (d == 0) ++exact;
                if (d > worst) worst = d;
            }
    }
    printf("  group law: %d/%d exact, worst ulp %d\n", exact, total, worst);
    CHECK(worst == 0, "gemm_nt_q_multi: worst bf16 ulp diff %d != 0", worst);
    return 0;
}

/* 3. gemm_nt_multi -------------------------------------------------------------------------------------- */
static int test_bf16_multi() {
    printf("[3] gemm_nt_multi (M=2, K=32, N0=16 + N1=8 on one activation)\n");
    constexpr int M = 2, K = 32, N0 = 16, N1 = 8;

    std::vector<uint16_t> a((size_t)M * K), b0((size_t)N0 * K), b1((size_t)N1 * K);
    std::vector<uint16_t> y0((size_t)M * N0), y1((size_t)M * N1);
    for (auto& v : a)  v = f2bf(rnd_f(-1.f, 1.f));
    for (auto& v : b0) v = f2bf(rnd_f(-1.f, 1.f));
    for (auto& v : b1) v = f2bf(rnd_f(-1.f, 1.f));
    DevBuf d_a((size_t)M * K * sizeof(uint16_t)), d_b0((size_t)N0 * K * sizeof(uint16_t)),
           d_b1((size_t)N1 * K * sizeof(uint16_t)), d_y0((size_t)M * N0 * sizeof(uint16_t)),
           d_y1((size_t)M * N1 * sizeof(uint16_t));
    d_a.to_dev(a.data());
    d_b0.to_dev(b0.data());
    d_b1.to_dev(b1.data());

    std::vector<RadTensor> t(8, nullten());          /* kRadSo_286's 8 operands; a1 stays null */
    t[0] = ten(d_a.p,  RAD_BF16, { M, K });
    t[1] = ten(d_b0.p, RAD_BF16, { N0, K });
    t[2] = ten(d_b1.p, RAD_BF16, { N1, K });
    t[4] = ten(d_y0.p, RAD_BF16, { M, N0 });
    t[5] = ten(d_y1.p, RAD_BF16, { M, N1 });

    RadParam pp[] = { RAD_INT("M", M), RAD_INT("K", K), RAD_STR("dtype", "bf16"),
                      RAD_INT("N0", N0), RAD_INT("N1", N1), RAD_INT("N2", 0),
                      RAD_INT("src0", 0), RAD_INT("src1", 0), RAD_INT("src2", 0) };
    RadArgs sa{}; sa.t = t.data(); sa.n_t = 8; sa.p = pp;
    sa.n_p = (int)(sizeof pp / sizeof pp[0]);
    const int64_t need = r3dx_rad_gemm_nt_multi_scratch(&sa);
    CHECK(need > 0, "gemm_nt_multi scratch hook said %lld", (long long)need);
    void* scratch = nullptr;
    CK(hipMalloc(&scratch, (size_t)need));
    sa.scratch = scratch; sa.scratch_bytes = need;

    int rc = r3dx_rad_gemm_nt_multi(&sa, nullptr);
    CK(hipDeviceSynchronize());
    CHECK(rc == 0, "gemm_nt_multi rc=%d", rc);
    d_y0.to_host(y0.data());
    d_y1.to_host(y1.data());

    int exact = 0, total = 0, worst = 0;
    for (int slice = 0; slice < 2; ++slice) {
        const int Ni = slice == 0 ? N0 : N1;
        const uint16_t* b = slice == 0 ? b0.data() : b1.data();
        uint16_t* y = slice == 0 ? y0.data() : y1.data();
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < Ni; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k)
                    acc += bf2f(a[(size_t)m * K + k]) * bf2f(b[(size_t)n * K + k]);
                const uint16_t want = f2bf(acc);
                ++total;
                const int d = bf_ulp_diff(y[(size_t)m * Ni + n], want);
                if (d == 0) ++exact;
                if (d > worst) worst = d;
            }
    }
    printf("  bf16 dots: %d/%d exact, worst ulp %d\n", exact, total, worst);
    CHECK(worst <= 1, "gemm_nt_multi: worst bf16 ulp diff %d > 1", worst);
    CK(hipFree(scratch));
    return 0;
}

int main() {
    CK(hipSetDevice(0));
    hipDeviceProp_t prop{};
    CK(hipGetDeviceProperties(&prop, 0));
    printf("device: %s (%s, %d CUs)\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);

    test_moe();
    test_i8a8_multi();
    test_bf16_multi();

    printf(failures == 0 ? "ALL PASS (%d)\n" : "FAILURES: %d\n", failures);
    return failures == 0 ? 0 : 1;
}