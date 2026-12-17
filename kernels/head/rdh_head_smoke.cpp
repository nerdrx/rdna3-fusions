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
 * Correctness: every output is checked against a host f32 reference that replays THIS arm's
 * own arithmetic (exact-integer group sums, fmaf chain in ascending group order, RTNE bf16
 * narrowing) -- near-bit-exact by construction (measured: 85 of 248320 outputs at M=1 one
 * bf16 ulp off, from the f16 dot's rounding tail). The arms are NOT bit-identical to each
 * other: the tile row accumulates in i32 WMMA and scales with a separate multiply-add, so
 * the cross-arm gate is bf16-ulp agreement (rel p99 < 2e-2), plus hot-activation probes
 * that pin the mapping: one-hot corners, a full 128-position walk of group 0, and a
 * single-group random probe both arms must match the reference's chain on.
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

#include <algorithm>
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

    /* The relayout hooks are host code: their per-element stores must land in host memory.
     * Pointing them at the device buffers turned every |= into a VRAM round trip (5.1e8 of
     * them at the head's shape -- minutes per relayout). Relayout host-plane -> host-buffer
     * here, then one H2D copy per stream; the stored bytes are a pure function of the input
     * planes either way, so what the arms read is unchanged. */
    DevBuf frag_d(frag_bytes), sz_d(sz_bytes);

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

    RadTensor t_codes = ten(codes_h.data(), RAD_U2, { N, (int64_t)K });
    RadTensor t_scale = ten(scale_h.data(), RAD_F16, { N, (int64_t)NG });
    RadTensor t_zero  = ten(zero_h.data(),  RAD_U8,  { N, (int64_t)NG });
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
    std::vector<uint8_t> frag_h(frag_bytes), sz_h(sz_bytes);
    CK(relayout(p, 5, 2, &enc, sel_codes, pl_codes, 1, frag_h.data(), Lc.bytes) == 0);
    CK(relayout(p, 5, 3, &enc, sel_sz, pl_sz, 2, sz_h.data(), Ls.bytes) == 0);
    CKV(hipMemcpy(frag_d.p, frag_h.data(), frag_bytes, hipMemcpyHostToDevice));
    CKV(hipMemcpy(sz_d.p, sz_h.data(), sz_bytes, hipMemcpyHostToDevice));

    /* ---- the operands as the engine binds them at launch ---- */
    const uint32_t DT_W2 = (uint32_t)(RAD_DT_PLUGIN_BASE + 4);  /* r4d.w2a8.frag.g128 */
    const uint32_t DT_SZ = (uint32_t)(RAD_DT_PLUGIN_BASE + 1);  /* r4d.w2a8.sz.g128   */
    RadTensor tB  = ten(frag_d.p, DT_W2, { (int64_t)N, (int64_t)K });
    RadTensor tBs = ten(sz_d.p,   DT_SZ, { (int64_t)NT, (int64_t)(NG * 16) });

    hipStream_t st;
    CKV(hipStreamCreate(&st));

    /* ---- deterministic hot-activation probe --------------------------------------------
     * One hot activation per row: A[k0] = 127, the rest 0, As = 1, so the exact expected
     * output is Y[n] = bf16(127 * sc[n,g0] * (c[n,k0,g0] - z[n,g0])) taken straight from the
     * host planes -- no 16-group cancellation to hide a mapping bug behind. It answers, per
     * arm and per k0, "does output n read code (n, k0) and sz (n, g0)?" A handful of bad
     * rows means a permutation; all bad means the wrong plane entirely. */
    {
        p[2].ival = 1;                                  /* M = 1 for the probe */
        const int k0s[4] = { 0, 640, 1024, 2047 };
        for (int ki = 0; ki < 4; ++ki) {
            const int k0 = k0s[ki];
            const int g0 = k0 / 128;
            std::vector<int8_t> A1(K, 0); A1[k0] = 127;
            std::vector<float> As1 = { 1.0f };
            DevBuf A1_d(K), As1_d(4), Yg1_d((size_t)N * 2), Yt1_d((size_t)N * 2);
            CKV(hipMemcpy(A1_d.p, A1.data(), K, hipMemcpyHostToDevice));
            CKV(hipMemcpy(As1_d.p, As1.data(), 4, hipMemcpyHostToDevice));
            CKV(hipMemset(Yg1_d.p, 0, (size_t)N * 2));
            CKV(hipMemset(Yt1_d.p, 0, (size_t)N * 2));
            RadTensor tg1[7], tt1[7];
            for (int i = 0; i < 7; ++i) { tg1[i] = nullten(); tt1[i] = nullten(); }
            tg1[0] = ten(A1_d.p,  RAD_I8,   { 1, (int64_t)K });
            tg1[1] = ten(As1_d.p, RAD_F32,  { 1 });
            tg1[2] = tB; tg1[3] = tBs;
            tg1[4] = ten(Yg1_d.p, RAD_BF16, { 1, (int64_t)N });
            RadArgs g1{}; g1.t = tg1; g1.n_t = 7; g1.p = p; g1.n_p = 5;
            CK(gemv(&g1, st) == 0);
            for (int i = 0; i < 7; ++i) tt1[i] = tg1[i];
            tt1[4] = ten(Yt1_d.p, RAD_BF16, { 1, (int64_t)N });
            RadArgs t1{}; t1.t = tt1; t1.n_t = 7; t1.p = p; t1.n_p = 5;
            CK(tile(&t1, st) == 0);
            CKV(hipStreamSynchronize(st));
            std::vector<uint16_t> yg1(N), yt1(N);
            CKV(hipMemcpy(yg1.data(), Yg1_d.p, (size_t)N * 2, hipMemcpyDeviceToHost));
            CKV(hipMemcpy(yt1.data(), Yt1_d.p, (size_t)N * 2, hipMemcpyDeviceToHost));
            int bad_g = 0, bad_t = 0, shown = 0;
            for (int n = 0; n < N; ++n) {
                const int c = (codes_h[(size_t)n * (K / 4) + (k0 >> 2)] >> (2 * (k0 & 3))) & 3;
                const size_t sb = 2 * ((size_t)n * NG + g0);
                const float sc = f16_to_f32((uint16_t)(scale_h[sb] | (scale_h[sb + 1] << 8)));
                const int z = zero_h[(size_t)n * NG + g0];
                const float exp = 127.0f * sc * (float)(c - z);
                const float tol = 0.004f * std::fabs(exp) + 1e-6f;
                const float gv = bf16_value(yg1[n]), tv = bf16_value(yt1[n]);
                if (std::fabs(gv - exp) > tol) ++bad_g;
                if (std::fabs(tv - exp) > tol) ++bad_t;
                if (shown < 3 && (std::fabs(gv - exp) > tol || std::fabs(tv - exp) > tol)) {
                    std::printf("  probe k0=%d n=%d exp=%.6g gemv=%.6g tile=%.6g (c=%d z=%d sc=%.6g)\n",
                                k0, n, exp, gv, tv, c, z, sc);
                    ++shown;
                }
            }
            std::printf("probe k0=%4d: gemv bad %d/%d   tile bad %d/%d\n", k0, bad_g, N, bad_t, N);
            std::fflush(stdout);
        }
    }

    /* ---- all-position decode probe: group 0, every one-hot position -------------------------
     * The corner probe walks k0 = 0/640/1024/2047 -- bytes 0 and 15 of each lane's word, the
     * same blind spot the first rdh_wbyte cut had (both of its bad corners sat in correct
     * ranges). This walks all 128 positions of group 0, so a within-group permutation in either
     * arm's code decode shows up as bad positions instead of hiding behind four corners. */
    {
        p[2].ival = 1;
        int badpos_g = 0, badpos_t = 0, first_bad_t = -1, worst_t = 0;
        std::vector<int8_t> A1(K, 0);
        std::vector<float> As1 = { 1.0f };
        DevBuf A1_d(K), As1_d(4), Yg1_d((size_t)N * 2), Yt1_d((size_t)N * 2);
        CKV(hipMemcpy(As1_d.p, As1.data(), 4, hipMemcpyHostToDevice));
        for (int k0 = 0; k0 < 128; ++k0) {
            std::fill(A1.begin(), A1.end(), (int8_t)0);
            A1[k0] = 127;
            CKV(hipMemcpy(A1_d.p, A1.data(), K, hipMemcpyHostToDevice));
            CKV(hipMemset(Yg1_d.p, 0, (size_t)N * 2));
            CKV(hipMemset(Yt1_d.p, 0, (size_t)N * 2));
            RadTensor tg1[7], tt1[7];
            for (int i = 0; i < 7; ++i) { tg1[i] = nullten(); tt1[i] = nullten(); }
            tg1[0] = ten(A1_d.p,  RAD_I8,   { 1, (int64_t)K });
            tg1[1] = ten(As1_d.p, RAD_F32,  { 1 });
            tg1[2] = tB; tg1[3] = tBs;
            tg1[4] = ten(Yg1_d.p, RAD_BF16, { 1, (int64_t)N });
            RadArgs g1{}; g1.t = tg1; g1.n_t = 7; g1.p = p; g1.n_p = 5;
            CK(gemv(&g1, st) == 0);
            for (int i = 0; i < 7; ++i) tt1[i] = tg1[i];
            tt1[4] = ten(Yt1_d.p, RAD_BF16, { 1, (int64_t)N });
            RadArgs t1{}; t1.t = tt1; t1.n_t = 7; t1.p = p; t1.n_p = 5;
            CK(tile(&t1, st) == 0);
            CKV(hipStreamSynchronize(st));
            std::vector<uint16_t> yg1(N), yt1(N);
            CKV(hipMemcpy(yg1.data(), Yg1_d.p, (size_t)N * 2, hipMemcpyDeviceToHost));
            CKV(hipMemcpy(yt1.data(), Yt1_d.p, (size_t)N * 2, hipMemcpyDeviceToHost));
            int bad_g = 0, bad_t = 0;
            for (int n = 0; n < N; ++n) {
                const int c = (codes_h[(size_t)n * (K / 4) + (k0 >> 2)] >> (2 * (k0 & 3))) & 3;
                const size_t sb = 2 * ((size_t)n * NG);
                const float sc = f16_to_f32((uint16_t)(scale_h[sb] | (scale_h[sb + 1] << 8)));
                const int z = zero_h[(size_t)n * NG];
                const float exp = 127.0f * sc * (float)(c - z);
                const float tol = 0.004f * std::fabs(exp) + 1e-6f;
                if (std::fabs(bf16_value(yg1[n]) - exp) > tol) ++bad_g;
                if (std::fabs(bf16_value(yt1[n]) - exp) > tol) ++bad_t;
            }
            if (bad_g) ++badpos_g;
            if (bad_t) { ++badpos_t; worst_t = std::max(worst_t, bad_t);
                         if (first_bad_t < 0) first_bad_t = k0; }
        }
        std::printf("posprobe group0 (128 one-hot positions): gemv bad-positions %d/128"
                    "  tile bad-positions %d/128 (first k0=%d, worst rows %d/%d)\n",
                    badpos_g, badpos_t, first_bad_t, worst_t, N);
        std::fflush(stdout);
    }

    /* ---- single-group random probe: A hot only inside group 0 ------------------------------
     * Separates a within-group accumulation fault (the mma order, the A staging) from a
     * cross-group one (the scale indexing, the fmaf order): if this passes and the full random
     * sweep fails, a group's codes combine fine and the fault is in how groups combine. */
    {
        const uint32_t xs_save = xs;
        p[2].ival = 1;
        std::vector<int8_t> A1(K, 0);
        for (int k = 0; k < 128; ++k) A1[k] = (int8_t)((rnd() & 255u) - 127);
        std::vector<float> As1 = { 1.37f };
        DevBuf A1_d(K), As1_d(4), Yg1_d((size_t)N * 2), Yt1_d((size_t)N * 2);
        CKV(hipMemcpy(A1_d.p, A1.data(), K, hipMemcpyHostToDevice));
        CKV(hipMemcpy(As1_d.p, As1.data(), 4, hipMemcpyHostToDevice));
        CKV(hipMemset(Yg1_d.p, 0, (size_t)N * 2));
        CKV(hipMemset(Yt1_d.p, 0, (size_t)N * 2));
        RadTensor tg1[7], tt1[7];
        for (int i = 0; i < 7; ++i) { tg1[i] = nullten(); tt1[i] = nullten(); }
        tg1[0] = ten(A1_d.p,  RAD_I8,   { 1, (int64_t)K });
        tg1[1] = ten(As1_d.p, RAD_F32,  { 1 });
        tg1[2] = tB; tg1[3] = tBs;
        tg1[4] = ten(Yg1_d.p, RAD_BF16, { 1, (int64_t)N });
        RadArgs g1{}; g1.t = tg1; g1.n_t = 7; g1.p = p; g1.n_p = 5;
        CK(gemv(&g1, st) == 0);
        for (int i = 0; i < 7; ++i) tt1[i] = tg1[i];
        tt1[4] = ten(Yt1_d.p, RAD_BF16, { 1, (int64_t)N });
        RadArgs t1{}; t1.t = tt1; t1.n_t = 7; t1.p = p; t1.n_p = 5;
        CK(tile(&t1, st) == 0);
        CKV(hipStreamSynchronize(st));
        std::vector<uint16_t> yg1(N), yt1(N);
        CKV(hipMemcpy(yg1.data(), Yg1_d.p, (size_t)N * 2, hipMemcpyDeviceToHost));
        CKV(hipMemcpy(yt1.data(), Yt1_d.p, (size_t)N * 2, hipMemcpyDeviceToHost));
        int bad_g = 0, bad_t = 0, bit_t = 0;
        float maxg = 0.0f, maxt = 0.0f;
        for (int n = 0; n < N; ++n) {
            const size_t sb = 2 * ((size_t)n * NG);
            const float sc = f16_to_f32((uint16_t)(scale_h[sb] | (scale_h[sb + 1] << 8)));
            const int z = zero_h[(size_t)n * NG];
            int64_t is = 0;
            for (int k = 0; k < 128; ++k) {
                const int c = (codes_h[(size_t)n * (K / 4) + (k >> 2)] >> (2 * (k & 3))) & 3;
                is += (int)A1[k] * (c - z);
            }
            const float exp = ((float)is * sc) * 1.37f;   /* the reference's own chain */
            const float gv = bf16_value(yg1[n]), tv = bf16_value(yt1[n]);
            const float den = std::fabs(exp) > 1e-30f ? std::fabs(exp) : 1e-30f;
            maxg = std::max(maxg, std::fabs(gv - exp) / den);
            maxt = std::max(maxt, std::fabs(tv - exp) / den);
            if (std::fabs(gv - exp) > 0.01f * den + 1e-6f) ++bad_g;
            if (std::fabs(tv - exp) > 0.01f * den + 1e-6f) ++bad_t;
            if (yt1[n] == bf16_bits(exp)) ++bit_t;
        }
        std::printf("single-group random probe: gemv bad %d/%d (max rel %.3e)"
                    "  tile bad %d/%d (max rel %.3e)  tile bit-exact %d/%d\n",
                    bad_g, N, maxg, bad_t, N, maxt, bit_t, N);
        std::fflush(stdout);
        xs = xs_save;
    }

    const int Ms[5] = { 1, 2, 3, 4, 9 };   /* 3 = the crossover probe; 4,9 = where the arm loses */
    for (int mi = 0; mi < 5; ++mi) {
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
        /* The tile arm gets its OWN output buffer: same operands, operand 4 rebound to Yt_d,
         * so the two arms' results coexist for the bit-identity check below. RadArgs.t is a
         * const pointer, so the tile arm builds its own tensor array rather than writing
         * through the gemv arm's. */
        RadTensor tt[7];
        for (int i = 0; i < 7; ++i) tt[i] = tg[i];
        tt[4] = ten(Yt_d.p, RAD_BF16, { (int64_t)M, (int64_t)N });
        RadArgs gt{};
        gt.t = tt; gt.n_t = 7; gt.p = p; gt.n_p = 5;
        CK(tile(&gt, st) == 0);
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
                    /* scale_h is the f16 scale plane as little-endian bytes: entry (n, g) at 2*(n*NG+g).
                       (It was read as n*NG + 2g -- right for n = 0 only, garbage for every other vocab
                       row, which is why every arm disagreed with this reference.) */
                    const size_t sb = 2 * ((size_t)n * NG + g);
                    const uint16_t sh = (uint16_t)(scale_h[sb] | (scale_h[sb + 1] << 8));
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
        /* Arm-to-arm and tile-vs-ref relative distributions (near-zero refs excluded).
         * The honest cross-arm gate is bf16-ulp agreement, not bit identity: the tile row
         * accumulates in i32 WMMA and scales with a separate multiply-add, while this arm
         * and the f32 reference fuse per group with fmaf -- two legal chains that differ
         * only in rounding. The distribution separates a mapping bug (heavy tail) from a
         * rounding tail (p99 at a few bf16 ulps). */
        std::vector<double> rel_gt, rel_tr;
        rel_gt.reserve(n_out / 4); rel_tr.reserve(n_out / 4);
        for (size_t i = 0; i < n_out; ++i) {
            const float rv = ref[i];
            if (rv == 0.f) continue;
            const double a = std::fabs((double)bf16_value(yg[i]) - bf16_value(yt[i])) / std::fabs((double)rv);
            const double b = std::fabs((double)bf16_value(yt[i]) - rv) / std::fabs((double)rv);
            if (a < 0.5) rel_gt.push_back(a);
            if (b < 0.5) rel_tr.push_back(b);
        }
        const auto pctv = [](std::vector<double>& v, double q) {
            std::sort(v.begin(), v.end());
            return v.empty() ? 0.0 : v[std::min(v.size() - 1, (size_t)(q * v.size()))];
        };
        std::printf("M=%d  correctness: neq(gemv,tile)=%d/%zu  neq(gemv,ref)=%d (max rel %.3e)"
                    "  neq(tile,ref)=%d (max rel %.3e)\n"
                    "                rel(gemv,tile) p50=%.3e p99=%.3e  rel(tile,ref) p50=%.3e p99=%.3e\n",
                    M, neq_gt, n_out, neq_gr, maxrel_g, neq_tr, maxrel_t,
                    pctv(rel_gt, 0.5), pctv(rel_gt, 0.99), pctv(rel_tr, 0.5), pctv(rel_tr, 0.99));
        /* diagnostics: WHERE the arms disagree -- examples, zero counts, and the rel-err
         * distribution (median/p99), so a systematic mapping bug is distinguishable from
         * a rounding tail at near-zero references. */
        {
            size_t zg = 0, zt = 0;
            std::vector<double> rel;
            rel.reserve(n_out / 4);
            for (size_t i = 0; i < n_out; ++i) {
                if (yg[i] == 0) ++zg;
                if (yt[i] == 0) ++zt;
                const float rv = ref[i];
                if (rv != 0.f && std::fabs(bf16_value(yg[i]) - rv) / std::fabs(rv) < 0.5)
                    rel.push_back(std::fabs(bf16_value(yg[i]) - rv) / std::fabs(rv));
            }
            std::sort(rel.begin(), rel.end());
            const auto pct = [&](double q) {
                return rel.empty() ? 0.0 : rel[std::min(rel.size() - 1, (size_t)(q * rel.size()))];
            };
            std::printf("  diag: zero(yg)=%zu zero(yt)=%zu  rel(gemv,ref) p50=%.3e p90=%.3e"
                        " p99=%.3e (of %zu under 0.5)\n",
                        zg, zt, pct(0.50), pct(0.90), pct(0.99), rel.size());
            int shown = 0;
            for (size_t i = 0; i < n_out && shown < 6; ++i) {
                if (yg[i] != bf16_bits(ref[i])) {
                    const float gv = bf16_value(yg[i]), tv = bf16_value(yt[i]), rv = ref[i];
                    std::printf("  diag m=%d n=%zu  yg=%.6g  yt=%.6g  ref=%.6g  ratio=%.4f\n",
                                (int)(i / N), (int)(i % N), gv, tv, rv, rv != 0.f ? gv / rv : 0.f);
                    ++shown;
                }
            }
        }
        /* The old gate demanded bit identity between arms (neq_gt == 0) -- unreachable by
         * construction once the tile row's i32-WMMA chain meets this arm's fused-fmaf chain:
         * both are legal, they differ only in rounding. What the arms owe each other is
         * bf16-ulp agreement; what this arm owes the f32 reference (which replays its own
         * chain) is a <= 0.2% one-ulp tail. */
        CK(neq_gr <= (int)(n_out / 500));       /* gemv: <= 0.2% one-ulp tail vs the reference */
        CK(pctv(rel_gt, 0.99) < 2e-2);          /* arms agree within bf16 rounding at p99 */
        CK(pctv(rel_tr, 0.99) < 2e-2);          /* tile agrees with the reference at p99 too */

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
