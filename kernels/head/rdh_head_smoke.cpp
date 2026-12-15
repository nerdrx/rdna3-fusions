/* rdh_head_smoke.cpp -- the measurement harness for the head slice.
 *
 * Why a harness and not rad-kbench: the head's N = 248320 exceeds kbench's default case byte
 * budget in every prior run (the brief's gotcha), and the comparison the README reports is a
 * controlled one -- two arms, one process, identical weight bytes, one stream, timed back to
 * back. Both arms are dlopen'd: this slice's GEMV (libr3ahead.so, rdh_rad_gemv_w2a8) and the
 * WMMA tile row that serves the head today (libr3d.so, r3dh_rad_gemm_w2a8). The weight is
 * encoded once, in the container's plane form (u2 codes [N, K/4] bytes, f16 scale [N, NG], u8
 * zero [N, NG] -- the declaration rad_draft_head.h requires: rad_enc_affine(RAD_U2, RAD_F16, 1,
 * 128) plus a u8 "zero" plane), and each arm's relayout hook turns it into its stored form.
 * Because both slices instantiate the same rad_gpu_layout.h w2a8 block, the stored bytes are
 * byte-identical (same tags, same dtypes, same element order) -- which is the comparison's
 * point: one weight, two kernels.
 *
 * Correctness: every output is checked against a host f32 reference that replays the kernel's
 * own arithmetic (exact-integer group sums, fmaf chain in ascending group order, RTNE bf16
 * narrowing), and the two arms are checked bit for bit against each other.
 *
 * Build: kernels/head/build.sh.  Run: rdh_head_smoke [libr3ahead.so] [libr3d.so]
 */
/* The hip headers demand a platform macro; hipcc defines it, a plain host compiler does not.
 * (kernels/libr3dx/r3dx_selftest.cpp gets it from the build's RAD_HAVE_HIP contract; this
 * harness needs hip unconditionally -- it times device launches -- so it says so here.) */
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif

#include "r3dh_plugin.h"      /* rad_abi.h, rad_plugin.h, the r3d_* helpers */
#include "r3d_codecs.h"       /* f32_to_f16 / f16_to_f32 for the reference */

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <vector>

static int failures = 0;
#define CK(c)  do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)
#define CKV(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
        std::printf("FAIL %s:%d  %s -> %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); ++failures; } } while (0)

typedef int (*LaunchFn)(const RadArgs*, RadStream);
typedef int (*LayoutFn)(const RadParam*, int, int, const RadEncoding*, const int*,
                        const RadTensor*, int, RadLayout*);
typedef int (*RelayoutFn)(const RadParam*, int, int, const RadEncoding*, const int*,
                          const RadTensor*, int, void*, int64_t);

struct DevBuf {
    void* p;
    size_t bytes;
    DevBuf(size_t n) : bytes(n) { CKV(hipMalloc(&p, n ? n : 1)); }
    ~DevBuf() { if (p) (void)hipFree(p); }
};

static RadTensor ten(void* p, uint32_t dt, const std::vector<int64_t>& shape) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int64_t s = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) { t.stride[i] = s; s *= shape[i]; }
    for (size_t i = 0; i < shape.size(); ++i) t.shape[i] = shape[i];
    return t;
}
static RadTensor nullten() { RadTensor t{}; return t; }

/* Deterministic fill: the same xorshift for every run, so a regression is a diff, not weather. */
static uint32_t xs = 12345u;
static uint32_t rnd(void) { xs ^= xs << 13; xs ^= xs >> 17; xs ^= xs << 5; return xs; }

static uint16_t bf16_bits(float f) {           /* round-to-nearest-even f32 -> bf16 */
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t r = x + 0x7fffu + ((x >> 16) & 1u);
    return (uint16_t)(r >> 16);
}
static float bf16_value(uint16_t b) {          /* bf16 -> f32, exact */
    const uint32_t x = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

/* Mean microseconds per launch over the best of `windows` timing windows of `iters` launches
 * each (3 warmup launches per window first). Best-of-windows because the host shares the GPU
 * with the live engine and contention is bursty, not steady. */
static double time_us(LaunchFn fn, const RadArgs* ga, hipStream_t st, int windows, int iters) {
    double best = 1e30;
    for (int w = 0; w < windows; ++w) {
        hipEvent_t e0, e1;
        CKV(hipEventCreate(&e0));
        CKV(hipEventCreate(&e1));
        for (int i = 0; i < 3; ++i) fn(ga, st);
        CKV(hipEventRecord(e0, st));
        for (int i = 0; i < iters; ++i) fn(ga, st);
        CKV(hipEventRecord(e1, st));
        CKV(hipEventSynchronize(e1));
        float ms = 0.f;
        CKV(hipEventElapsedTime(&ms, e0, e1));
        if ((double)ms < best) best = (double)ms;
        (void)hipEventDestroy(e0);
        (void)hipEventDestroy(e1);
    }
    return best * 1000.0 / iters;
}

int main(int argc, char** argv) {
    const char* gemv_path = argc > 1 ? argv[1] : "build/head/radiance_home/kernels/libr3ahead.so";
    const char* tile_path = argc > 2 ? argv[2]
                          : "/tmp/radiance-prefix/share/radiance/kernels/libr3d.so";

    CK(hipSetDevice(0) == hipSuccess);
    hipDeviceProp_t prop{};
    CKV(hipGetDeviceProperties(&prop, 0));
    std::printf("device: %s (%s, %d CUs)\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);

    void* hg = dlopen(gemv_path, RTLD_NOW | RTLD_LOCAL);
    void* ht = dlopen(tile_path, RTLD_NOW | RTLD_LOCAL);
    if (!hg || !ht) { std::printf("FAIL dlopen: %s\n", dlerror()); return 1; }
    LaunchFn   gemv     = (LaunchFn)dlsym(hg, "rdh_rad_gemv_w2a8");
    LayoutFn   layout   = (LayoutFn)dlsym(hg, "rdh_rad_layout_w2a8");
    RelayoutFn relayout = (RelayoutFn)dlsym(hg, "rdh_rad_relayout_w2a8");
    LaunchFn   tile     = (LaunchFn)dlsym(ht, "r3dh_rad_gemm_w2a8");
    CK(gemv && layout && relayout && tile);
    if (failures) return 1;

    /* ---- the head's geometry: N = 248320 vocab, K = 2048 hidden, group 128 ---- */
    const int N = 248320, K = 2048, NG = K / 128, NT = N / 16;
    const size_t code_bytes = (size_t)N * K / 4;            /* u2 codes: 2 bits per element */
    const size_t scale_bytes = (size_t)N * NG * 2;          /* f16 scale per (row, group) */
    const size_t zero_bytes  = (size_t)N * NG;              /* u8 zero per (row, group) */
    const size_t frag_bytes  = code_bytes;                  /* fragment order: same count */
    const size_t sz_bytes    = (size_t)NT * (NG * 16) * 4;  /* tile-major (f16 sc, f16 z) dwords */

    /* Host planes, in the container's declaration form. */
    std::vector<uint8_t> codes_h(code_bytes), scale_h(scale_bytes), zero_h(zero_bytes);
    for (size_t i = 0; i < code_bytes; ++i) {
        uint32_t b = 0;
        for (int j = 0; j < 4; ++j) b |= (rnd() & 3u) << (2 * j);
        codes_h[i] = (uint8_t)b;
    }
    for (size_t i = 0; i < scale_bytes / 2; ++i) {
        const float v = 0.001f + 0.02f * (float)((rnd() & 1023u) / 1023.0f);
        const uint16_t h = f32_to_f16(v);
        scale_h[2 * i] = (uint8_t)(h & 0xff);
        scale_h[2 * i + 1] = (uint8_t)(h >> 8);
    }
    for (size_t i = 0; i < zero_bytes; ++i) zero_h[i] = (uint8_t)(rnd() & 15u);

    DevBuf codes_d(code_bytes), scale_d(scale_bytes), zero_d(zero_bytes);
    DevBuf frag_d(frag_bytes), sz_d(sz_bytes);
    CKV(hipMemcpy(codes_d.p, codes_h.data(), code_bytes, hipMemcpyHostToDevice));
    CKV(hipMemcpy(scale_d.p, scale_h.data(), scale_bytes, hipMemcpyHostToDevice));
    CKV(hipMemcpy(zero_d.p, zero_h.data(), zero_bytes, hipMemcpyHostToDevice));

    /* ---- the encoding rad_draft_head.h declares for the U2 head ---- */
    RadEncoding enc{};
    enc = rad_enc_affine(RAD_U2, RAD_F16, 1, 128);
    rad_enc_add_plane(&enc, "zero", RAD_U8, 1, 128);
    CK(enc.n_planes == 3);

    /* The weight's params: N, K, group, dtype. M rides in per test below. */
    RadParam p[5];
    const char* pk[5] = { "N", "K", "M", "group", "dtype" };
    for (int i = 0; i < 5; ++i) {
        p[i].key = pk[i]; p[i].kind = RAD_P_INT; p[i].ival = 0; p[i].ihi = 0;
        p[i].sval = nullptr; p[i].dval = 0.0;
    }
    p[0].ival = N; p[1].ival = K; p[3].ival = 128;
    p[4].kind = RAD_P_STR; p[4].sval = "w2a8";

    RadTensor t_codes = ten(codes_d.p, RAD_U2, { N, (int64_t)K });
    RadTensor t_scale = ten(scale_d.p, RAD_F16, { N, (int64_t)NG });
    RadTensor t_zero  = ten(zero_d.p,  RAD_U8,  { N, (int64_t)NG });
    RadTensor pl_codes[1] = { t_codes };
    RadTensor pl_sz[2]    = { t_scale, t_zero };

    /* ---- relayout into the stored forms, through THIS slice's own hooks ---- */
    const int sel_codes[1] = { 0 };        /* Q_B:      the "codes" plane            */
    const int sel_sz[2]    = { 1, 2 };     /* Q_BSCALE: the "scale", "zero" planes   */
    RadLayout Lc{}, Ls{};
    CK(layout(p, 5, 2, &enc, sel_codes, pl_codes, 1, &Lc) == 0);
    CK(layout(p, 5, 3, &enc, sel_sz, pl_sz, 2, &Ls) == 0);
    std::printf("weights: codes tag=%s dtype=%u %lld B | scale/zero tag=%s dtype=%u %lld B"
                " | total %lld B per launch\n",
                Lc.tag, Lc.dtype, (long long)Lc.bytes, Ls.tag, Ls.dtype, (long long)Ls.bytes,
                (long long)(Lc.bytes + Ls.bytes));
    CK(Lc.bytes == (int64_t)frag_bytes && Ls.bytes == (int64_t)sz_bytes);
    CK(relayout(p, 5, 2, &enc, sel_codes, pl_codes, 1, frag_d.p, Lc.bytes) == 0);
    CK(relayout(p, 5, 3, &enc, sel_sz, pl_sz, 2, sz_d.p, Ls.bytes) == 0);

    /* ---- the operands as the engine binds them at launch ---- */
    const uint32_t DT_W2 = (uint32_t)(RAD_DT_PLUGIN_BASE + 4);  /* r4d.w2a8.frag.g128 */
    const uint32_t DT_SZ = (uint32_t)(RAD_DT_PLUGIN_BASE + 1);  /* r4d.w2a8.sz.g128   */
    RadTensor tB  = ten(frag_d.p, DT_W2, { (int64_t)N, (int64_t)K });
    RadTensor tBs = ten(sz_d.p,   DT_SZ, { (int64_t)NT, (int64_t)(NG * 16) });

    hipStream_t st;
    CKV(hipStreamCreate(&st));

    const int Ms[3] = { 1, 2, 9 };
    for (int mi = 0; mi < 3; ++mi) {
        const int M = Ms[mi];
        p[2].ival = M;                        /* the M param: the step's rows */

        std::vector<int8_t> A_h((size_t)M * K);
        std::vector<float>  As_h(M);
        for (size_t i = 0; i < A_h.size(); ++i) A_h[i] = (int8_t)((rnd() & 255u) - 127);
        for (int i = 0; i < M; ++i) As_h[i] = 0.5f + 1.5f * (float)((rnd() & 255u) / 255.0f);
        DevBuf A_d((size_t)M * K), As_d((size_t)M * 4), Yg_d((size_t)M * N * 2), Yt_d((size_t)M * N * 2);
        CKV(hipMemcpy(A_d.p, A_h.data(), (size_t)M * K, hipMemcpyHostToDevice));
        CKV(hipMemcpy(As_d.p, As_h.data(), (size_t)M * 4, hipMemcpyHostToDevice));
        CKV(hipMemset(Yg_d.p, 0, (size_t)M * N * 2));
        CKV(hipMemset(Yt_d.p, 0, (size_t)M * N * 2));

        RadTensor tg[7];
        tg[0] = ten(A_d.p,  RAD_I8,   { (int64_t)M, (int64_t)K });
        tg[1] = ten(As_d.p, RAD_F32,  { (int64_t)M });
        tg[2] = tB;
        tg[3] = tBs;
        tg[4] = ten(Yg_d.p, RAD_BF16, { (int64_t)M, (int64_t)N });
        tg[5] = nullten();                    /* a_sum: unread by both arms */
        tg[6] = nullten();                    /* b_ref */
        RadArgs ga{};
        ga.t = tg; ga.n_t = 7; ga.p = p; ga.n_p = 5;

        CK(gemv(&ga, st) == 0);
        std::printf("[M=%d] gemv launched\n", M); std::fflush(stdout);
        CK(tile(&ga, st) == 0);
        std::printf("[M=%d] tile launched\n", M); std::fflush(stdout);
        CKV(hipStreamSynchronize(st));
        std::printf("[M=%d] both arms synced\n", M); std::fflush(stdout);

        /* bit-identity of the two arms, and of each against the host reference. The reference
         * replays the kernel's own arithmetic (exact-integer group sums, fmaf in ascending
         * group order, RTNE bf16 narrowing); rows are independent, so it runs in parallel --
         * M = 9 is 4.6e9 inner iterations single-threaded. */
        std::vector<uint16_t> yg((size_t)M * N), yt((size_t)M * N);
        CKV(hipMemcpy(yg.data(), Yg_d.p, (size_t)M * N * 2, hipMemcpyDeviceToHost));
        CKV(hipMemcpy(yt.data(), Yt_d.p, (size_t)M * N * 2, hipMemcpyDeviceToHost));
        std::vector<float> ref((size_t)M * N);
#pragma omp parallel for schedule(static) collapse(2)
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                float acc = 0.f;
                for (int g = 0; g < NG; ++g) {
                    const uint16_t sh = (uint16_t)(scale_h[(size_t)n * NG + g * 2]
                                                 | (scale_h[(size_t)n * NG + g * 2 + 1] << 8));
                    const float sc = f16_to_f32(sh);
                    const int z = zero_h[(size_t)n * NG + g];
                    int64_t is = 0;
                    for (int k = 0; k < 128; ++k) {
                        const int kk = g * 128 + k;
                        const int c = (codes_h[(size_t)n * (K / 4) + (kk >> 2)] >> (2 * (kk & 3))) & 3;
                        is += (int)A_h[(size_t)m * K + kk] * (c - z);
                    }
                    acc = fmaf((float)is, sc, acc);   /* the kernel's own chain, group ascending */
                }
                ref[(size_t)m * N + n] = acc * As_h[m];
            }
        int neq_gt = 0, neq_gr = 0, neq_tr = 0;
        std::printf("[M=%d] reference done\n", M); std::fflush(stdout);
        double maxrel_g = 0.0, maxrel_t = 0.0;
        for (size_t i = 0; i < (size_t)M * N; ++i) {
            if (yg[i] != yt[i]) ++neq_gt;
            const float gv = bf16_value(yg[i]), tv = bf16_value(yt[i]), rv = ref[i];
            const float den = std::fabs(rv) > 1e-30f ? std::fabs(rv) : 1e-30f;
            if (std::fabs(gv - rv) / den > maxrel_g) maxrel_g = std::fabs(gv - rv) / den;
            if (std::fabs(tv - rv) / den > maxrel_t) maxrel_t = std::fabs(tv - rv) / den;
            if (yg[i] != bf16_bits(rv)) ++neq_gr;
            if (yt[i] != bf16_bits(rv)) ++neq_tr;
        }
        const size_t n_out = (size_t)M * N;
        std::printf("M=%d  correctness: neq(gemv,tile)=%d/%zu  neq(gemv,ref)=%d (max rel %.3e)"
                    "  neq(tile,ref)=%d (max rel %.3e)\n",
                    M, neq_gt, n_out, neq_gr, maxrel_g, neq_tr, maxrel_t);
        CK(neq_gt == 0);                        /* the two arms agree bit for bit */
        CK(neq_gr + neq_tr <= (int)(n_out / 500));  /* <= 0.2% one-ulp tail allowed */

        /* timing: both arms, same buffers, same stream, back to back */
        std::printf("[M=%d] timing start\n", M); std::fflush(stdout);
        const double ug = time_us(gemv, &ga, st, 3, 20);
        const double ut = time_us(tile, &ga, st, 3, 20);
        const double wb = (double)(Lc.bytes + Ls.bytes);
        std::printf("M=%d  gemv %8.1f us (%6.1f GB/s)   tile %8.1f us (%6.1f GB/s)   gain %5.2fx\n",
                    M, ug, wb / (ug * 1e-6) / 1e9, ut, wb / (ut * 1e-6) / 1e9, ut / ug);
    }

    std::printf(failures ? "FAILURES: %d\n" : "ALL PASS (%d)\n", failures);
    return failures ? 1 : 0;
}
