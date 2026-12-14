/* hch_mhc.hip -- the multi-hyper-connection fused chain for libr3d (gfx1100). [slice item 1]
 *
 * Ported from source/libr4d/r4d_ds41_elem.hip:
 *   kFzWave/kFzCols + fz_block_sum        :1758-1773
 *   R4D_CH_EMIT + ds_chain                :37-46        (chained-launch dispatch)
 *   ds_bf16/ds_bf                         :50-57        (libref's scalar rules, bit for bit)
 *   lin_step/mat/mat_s/last_stride/grid_rows  :410-434  (host-side operand checks)
 *   DS_COLLAPSE_NORM_PARAMS               :1935-1939
 *   collapse_norm_run                     :1940-2004
 *   collapse_norm_kernel                  :2006-2012
 *   DS_POST_COLLAPSE_NORM_PARAMS          :2018-2024
 *   post_collapse_norm_run                :2025-2107
 *   post_collapse_norm_kernel             :2109-2115
 *   collapse_norm_body                    :2266-2310
 *   post_collapse_norm_body               :2312-2358
 *
 * What the two rows do (the model's defining feature -- qwen4-35b-a3b's 4-stream gated
 * residual, ~243 launches on the hc path per forward):
 *
 *   mhc_collapse_rmsnorm_bf16
 *     x[m,i] = sum_j pre[m][j] * ds_bf(h[m][j*n+i])   (collapse the hc streams, one rounding)
 *     y[m,i] = f32_to_bf16(bf(xc) * rsqrtf(mean(xc^2)+eps) * (w[i]+wadd) * mult)
 *     reads h [M, hc*n], pre [M, hc], w [n]; writes x [M, n], y [M, n].
 *     Two conventional launches (mhc_collapse + rmsnorm) become one; x never round-trips --
 *     the norm consumes the collapse's output from registers.
 *
 *   mhc_post_collapse_rmsnorm_bf16
 *     out[m][k*n+i] = f32_to_bf16(sum_j comb[m][j][k] * h[m][j*n+i] + post[m][k] * x[m,i])
 *     xc[m,i] = sum_k pre[m][k] * bf(out[m][k*n+i])   (same rounding the chain stores)
 *     y[m,i]  = the rmsnorm above, from xc in registers.
 *     reads x, h, post [M, hc], comb [M, hc*hc], pre, w; writes out [M, hc*n], xc [M, n], y.
 *     Three conventional launches (mhc_post + mhc_collapse + rmsnorm) become one; out/xc/y
 *     are all formed in registers -- the traffic win is three bf16 intermediates that never
 *     touch DRAM between the steps.
 *
 * The bodies are the exact upstream text (guards, operand order, the FZ_* workgroup ladders
 * and the two-pass fallback included) under the slice's HCH_* names; every step forms its
 * values as its own row does and rounds where that row stores (rad_abi.h's exactness rule for
 * a published fuse).
 *
 * RDNA3 deltas: NONE in the device text. wave32 is native (kFzWave = 32 is upstream's own
 * value), no gfx12-only instructions appear in either kernel, and the chained-launch variants
 * (hchchain) stay -- they compile and simply never fire on a single card (ds_chain requires a
 * "chain" parameter and kR4dChainMaxRows). hch_cliff_rows keeps libr4d's logic (the call
 * sites are unchanged); libr3d's r3dh_cliff_rows returns rows unchanged -- recorded as a
 * deliberate delta in README.md.
 */
#include "hch.h"
#include "hch_args.h"
#include "hch_common.h"
#include "hch_emit.h"
#include "hch_chain.h"

#include <climits>

namespace {

/* ---- r4d_ds41_elem.hip:1758-1760: the fused norms' column constants ---- */
/* Columns a thread loads ahead per batch in the fused norms (rows of up to kFzCols * width stay
 * in registers). */
constexpr uint32_t kFzWave = 32;
constexpr int kFzCols = 4;

/* ---- r4d_ds41_elem.hip:1762-1773: r4d_model_bf16.hip's block_sum, verbatim ---- */
template <uint32_t NW>
__device__ __forceinline__ float fz_block_sum(float v, float* lds) {
    v = hch_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kFzWave - 1), wave = threadIdx.x / kFzWave;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

/* ---- r4d_ds41_elem.hip:37-39: the chained-launch dispatch ---- */
#define HCH_CH_EMIT(chain, ...)                                                                    \
    ((chain) ? [&] { using CH = r4dchain; return HCH_EMIT(__VA_ARGS__); }()                        \
             : [&] { using CH = HchUnchained; return HCH_EMIT(__VA_ARGS__); }())

/* ---- r4d_ds41_elem.hip:44-46: verbatim ---- */
bool ds_chain(const RadArgs* a, long rows) {
    return hch_geti_or(a, "chain", 0) != 0 && hch_chain_rows_ok(rows);
}

/* ---- r4d_ds41_elem.hip:50-57: libref's scalar rules, bit for bit (rad_f32_to_bf16) ---- */
__device__ __forceinline__ uint16_t ds_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float ds_bf(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

/* ---- r4d_ds41_elem.hip:410-434: the host-side operand checks, verbatim ---- */
bool mat(const RadTensor& t, uint32_t dt, long rows, long cols) { /* unit inner stride */
    return t.data && t.dtype == dt && t.rank == 2 && t.shape[0] == rows && t.shape[1] == cols &&
           t.stride[1] == 1 && t.stride[0] >= cols;
}
bool mat_s(const RadTensor& t, uint32_t dt, long rows, long cols) { /* any inner stride */
    return t.data && t.dtype == dt && t.rank == 2 && t.shape[0] == rows && t.shape[1] == cols;
}

/* ---- r4d_ds41_elem.hip:1935-2012: the collapse+norm chain, verbatim ---- */
#define DS_COLLAPSE_NORM_PARAMS                                                                    \
    const uint16_t* __restrict__ h, long hp, const float* __restrict__ pre, long pp, long pst,     \
    uint16_t* __restrict__ x, uint32_t x_ld, const void* __restrict__ w, uint16_t* __restrict__ y, \
    uint32_t y_ld, uint32_t n, int hc, float eps, float wadd, float mult, uint32_t M

template <bool WF32, uint32_t THR, int HCM>
__device__ __forceinline__ void collapse_norm_run(DS_COLLAPSE_NORM_PARAMS) {
    __shared__ float lds[THR / kFzWave];
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint16_t* __restrict__ hr = h + (long)m * hp;
    const float* __restrict__ pr    = pre + (long)m * pp;
    uint16_t* __restrict__ xr       = x + (size_t)m * x_ld;
    float pj[HCM];
#pragma unroll
    for (int j = 0; j < HCM; ++j)
        pj[j] = pr[(j < hc ? j : hc - 1) * pst];
    const bool one = n <= (uint32_t)kFzCols * THR;
    float xv[kFzCols], gv[kFzCols];
    float ss = 0.0f;
#pragma unroll 1
    for (uint32_t i0 = threadIdx.x; i0 < n; i0 += (uint32_t)kFzCols * THR) {
        uint32_t hv[kFzCols][HCM];
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = min(i0 + (uint32_t)c * THR, n - 1);
#pragma unroll
            for (int j = 0; j < HCM; ++j) hv[c][j] = hr[(long)(j < hc ? j : hc - 1) * n + i];
            gv[c] = WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        }
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = i0 + (uint32_t)c * THR;
            float v = 0;
#pragma unroll
            for (int j = 0; j < HCM; ++j)
                if (j < hc) v += pj[j] * ds_bf((uint16_t)hv[c][j]);
            const uint16_t b = ds_bf16(v);
            xv[c] = bf16_to_f32(b);
            if (i < n) { xr[i] = b; ss += xv[c] * xv[c]; }
        }
    }
    ss = fz_block_sum<THR / kFzWave>(ss, lds);
    const float s = rsqrtf(ss / (float)n + eps);
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    if (one) {                                    /* registers still hold xv/gv: single pass */
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = threadIdx.x + (uint32_t)c * THR;
            if (i < n) yr[i] = f32_to_bf16(xv[c] * s * (gv[c] + wadd) * mult);
        }
        return;
    }
#pragma unroll 1
    for (uint32_t i0 = threadIdx.x; i0 < n; i0 += (uint32_t)kFzCols * THR) { /* reload w */
        uint32_t xb[kFzCols];
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = min(i0 + (uint32_t)c * THR, n - 1);
            xb[c] = xr[i];
            gv[c] = WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        }
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = i0 + (uint32_t)c * THR;
            if (i < n) yr[i] = f32_to_bf16(bf16_to_f32((uint16_t)xb[c]) * s * (gv[c] + wadd) * mult);
        }
    }
}

template <bool WF32, uint32_t THR, int HCM, class CH>
__global__ __launch_bounds__(THR)
void collapse_norm_kernel(DS_COLLAPSE_NORM_PARAMS) {
    if (CH::on) hch_chain_wait();
    collapse_norm_run<WF32, THR, HCM>(
        h, hp, pre, pp, pst, x, x_ld, w, y, y_ld, n, hc, eps, wadd, mult, M);
    if (CH::on) hch_chain_done();
}

/* ---- r4d_ds41_elem.hip:2018-2115: the post-collapse chain, verbatim ---- */
/* mhc_post_collapse_rmsnorm: collapse_norm_kernel with mhc_post in front, column-local. For each of
 * its columns a thread forms every output stream k as mhc_post_kernel does (from zero, comb[j][k] *
 * h[j] over the source streams in order, then + post[k] * x, f32_to_bf16), stores it, and collapses
 * the stored values (collapse_kernel's sum over k, ds_bf16); the norm is collapse_norm_kernel's. */
#define DS_POST_COLLAPSE_NORM_PARAMS                                                               \
    const uint16_t* __restrict__ xin, long xp, const uint16_t* __restrict__ h, long hp,            \
    const float* __restrict__ post, long ptp, const float* __restrict__ comb, long cbp,            \
    uint16_t* __restrict__ out, long op, const float* __restrict__ pre, long pp, long pst,         \
    uint16_t* __restrict__ x, uint32_t x_ld, const void* __restrict__ w, uint16_t* __restrict__ y, \
    uint32_t y_ld, uint32_t n, int hc, float eps, float wadd, float mult, uint32_t M

template <bool WF32, uint32_t THR, int HCM>
__device__ __forceinline__ void post_collapse_norm_run(DS_POST_COLLAPSE_NORM_PARAMS) {
    __shared__ float lds[THR / kFzWave];
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint16_t* __restrict__ xir = xin + (long)m * xp;
    const uint16_t* __restrict__ hr  = h + (long)m * hp;
    uint16_t* __restrict__ orow = out + (long)m * op;
    const float* __restrict__ pr = pre + (long)m * pp;
    uint16_t* __restrict__ xr    = x + (size_t)m * x_ld;
    float pj[HCM], pk[HCM], cb[HCM][HCM];
#pragma unroll
    for (int k = 0; k < HCM; ++k) {
        const int kk = k < hc ? k : hc - 1;
        pj[k] = pr[(long)kk * pst];
        pk[k] = post[(long)m * ptp + kk];
#pragma unroll
        for (int j = 0; j < HCM; ++j) cb[j][k] = comb[(long)m * cbp + (j < hc ? j : hc - 1) * hc + kk];
    }
    const bool one = n <= (uint32_t)kFzCols * THR;
    float xv[kFzCols], gv[kFzCols];
    float ss = 0.0f;
#pragma unroll 1
    for (uint32_t i0 = threadIdx.x; i0 < n; i0 += (uint32_t)kFzCols * THR) {
        uint32_t hv[kFzCols][HCM], xi[kFzCols];
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = min(i0 + (uint32_t)c * THR, n - 1);
#pragma unroll
            for (int j = 0; j < HCM; ++j) hv[c][j] = hr[(long)(j < hc ? j : hc - 1) * n + i];
            xi[c] = xir[i];
            gv[c] = WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        }
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = i0 + (uint32_t)c * THR;
            float v = 0;
#pragma unroll
            for (int k = 0; k < HCM; ++k) {
                if (k >= hc) continue;
                float u = 0;
#pragma unroll
                for (int j = 0; j < HCM; ++j)
                    if (j < hc) u += cb[j][k] * bf16_to_f32((uint16_t)hv[c][j]);
                u += pk[k] * bf16_to_f32((uint16_t)xi[c]);
                const uint16_t o = f32_to_bf16(u);
                if (i < n) orow[(long)k * n + i] = o;
                v += pj[k] * ds_bf(o);
            }
            const uint16_t b = ds_bf16(v);
            xv[c] = bf16_to_f32(b);
            if (i < n) { xr[i] = b; ss += xv[c] * xv[c]; }
        }
    }
    ss = fz_block_sum<THR / kFzWave>(ss, lds);
    const float s = rsqrtf(ss / (float)n + eps);
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    if (one) {                                    /* registers still hold xv/gv: single pass */
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = threadIdx.x + (uint32_t)c * THR;
            if (i < n) yr[i] = f32_to_bf16(xv[c] * s * (gv[c] + wadd) * mult);
        }
        return;
    }
#pragma unroll 1
    for (uint32_t i0 = threadIdx.x; i0 < n; i0 += (uint32_t)kFzCols * THR) { /* reload w */
        uint32_t xb[kFzCols];
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = min(i0 + (uint32_t)c * THR, n - 1);
            xb[c] = xr[i];
            gv[c] = WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        }
#pragma unroll
        for (int c = 0; c < kFzCols; ++c) {
            const uint32_t i = i0 + (uint32_t)c * THR;
            if (i < n) yr[i] = f32_to_bf16(bf16_to_f32((uint16_t)xb[c]) * s * (gv[c] + wadd) * mult);
        }
    }
}

template <bool WF32, uint32_t THR, int HCM, class CH>
__global__ __launch_bounds__(THR)
void post_collapse_norm_kernel(DS_POST_COLLAPSE_NORM_PARAMS) {
    if (CH::on) hch_chain_wait();
    post_collapse_norm_run<WF32, THR, HCM>(
        xin, xp, h, hp, post, ptp, comb, cbp, out, op, pre, pp, pst, x, x_ld, w, y, y_ld,
        n, hc, eps, wadd, mult, M);
    if (CH::on) hch_chain_done();
}

/* ---- r4d_ds41_elem.hip:2266-2310 + :2312-2358: the two launcher bodies, verbatim ---- */
/* h [M, hc*n], pre [M, hc] f32, x [M, n] (the collapsed row, stored), w, y (rows as rmsnorm). */
int collapse_norm_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const long n = (long)hch_geti_or(a, "n", 0), hc = (long)hch_geti_or(a, "hc", 0);
    if (n <= 0 || hc < 2 || hc > 8 || hc * n > INT_MAX) return HCH_NO(RAD_E_SHAPE);
    const RadTensor &h = a->t[0], &pre = a->t[1], &x = a->t[2], &w = a->t[3], &y = a->t[4];
    if (!w.data || !y.data) return HCH_NO(RAD_E_INVAL);
    if (h.rank != 2 || h.shape[0] < 1) return HCH_NO(RAD_E_SHAPE);
    const long rows = h.shape[0];
    if (h.dtype != RAD_BF16 || pre.dtype != RAD_F32 || x.dtype != RAD_BF16 || y.dtype != RAD_BF16)
        return HCH_NO(RAD_E_DTYPE);
    if (!mat(h, RAD_BF16, rows, hc * n) || !mat_s(pre, RAD_F32, rows, hc) ||
        !mat(x, RAD_BF16, rows, n))
        return HCH_NO(RAD_E_SHAPE);
    if (!hch_contig(&w)) return HCH_NO(RAD_E_STRIDE);
    if (w.dtype != RAD_F32 && w.dtype != RAD_BF16) return HCH_NO(RAD_E_DTYPE);
    if (hch_numel(&w) < n) return HCH_NO(RAD_E_SHAPE);
    long long My = 0;
    const long long y_ld = hch_rows_pitch(&y, n, &My);
    if (y_ld < 0) return HCH_NO(RAD_E_STRIDE);
    if (My < rows || rows > INT_MAX) return HCH_NO(RAD_E_SHAPE);
    const float eps = (float)hch_getf(a, "eps", 1e-6), wadd = (float)hch_getf(a, "wadd", 0.0);
    const float mult = (float)hch_getf(a, "mult", 1.0);
    const int thr = hch_act_threads((int)rows, (int)n);
    const bool chain = ds_chain(a, rows);
#define FZ_CN(WF, T, HM)                                                                           \
    HCH_CH_EMIT(chain, stream, (collapse_norm_kernel<WF, T, HM, CH>),                              \
                dim3(hch_cliff_rows((uint32_t)rows, 1, T / kFzWave)), dim3(T), 0,                  \
                (const uint16_t*)h.data, (long)h.stride[0], (const float*)pre.data,                \
                (long)pre.stride[0], (long)pre.stride[1], (uint16_t*)x.data,                       \
                (uint32_t)x.stride[0], (const void*)w.data, (uint16_t*)y.data, (uint32_t)y_ld,     \
                (uint32_t)n, (int)hc, eps, wadd, mult, (uint32_t)rows)
#define FZ_CN_T(WF, HM)                                                                            \
    return thr == 1024 ? FZ_CN(WF, 1024, HM) : thr == 512 ? FZ_CN(WF, 512, HM) : FZ_CN(WF, 256, HM)
#define FZ_CN_W(WF)                                                                                \
    do { if (hc <= 4) FZ_CN_T(WF, 4); FZ_CN_T(WF, 8); } while (0)
    if (w.dtype == RAD_F32) FZ_CN_W(true);
    FZ_CN_W(false);
#undef FZ_CN_W
#undef FZ_CN_T
#undef FZ_CN
}

/* x [M, n], h [M, hc*n], post [M, hc], comb [M, hc*hc] f32 -> out [M, hc*n] (mhc_post_bf16's
 * checks: n <= 16384, out not h); pre, xc, w, y as mhc_collapse_rmsnorm. */
int post_collapse_norm_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    const long n = (long)hch_geti_or(a, "n", 0), hc = (long)hch_geti_or(a, "hc", 0);
    if (n <= 0 || n > 16384 || hc < 2 || hc > 8) return HCH_NO(RAD_E_SHAPE);
    const RadTensor &xi = a->t[0], &h = a->t[1], &po = a->t[2], &cb = a->t[3], &o = a->t[4];
    const RadTensor &pre = a->t[5], &x = a->t[6], &w = a->t[7], &y = a->t[8];
    if (!w.data || !y.data) return HCH_NO(RAD_E_INVAL);
    if (xi.rank != 2 || xi.shape[0] < 1 || xi.shape[0] > 65535) return HCH_NO(RAD_E_SHAPE);
    const long rows = xi.shape[0];
    if (xi.dtype != RAD_BF16 || h.dtype != RAD_BF16 || po.dtype != RAD_F32 || cb.dtype != RAD_F32 ||
        o.dtype != RAD_BF16 || pre.dtype != RAD_F32 || x.dtype != RAD_BF16 || y.dtype != RAD_BF16)
        return HCH_NO(RAD_E_DTYPE);
    if (!mat(xi, RAD_BF16, rows, n) || !mat(h, RAD_BF16, rows, hc * n) ||
        !mat(po, RAD_F32, rows, hc) || !mat(cb, RAD_F32, rows, hc * hc) ||
        !mat(o, RAD_BF16, rows, hc * n) || o.data == h.data || !mat_s(pre, RAD_F32, rows, hc) ||
        !mat(x, RAD_BF16, rows, n))
        return HCH_NO(RAD_E_SHAPE);
    if (!hch_contig(&w)) return HCH_NO(RAD_E_STRIDE);
    if (w.dtype != RAD_F32 && w.dtype != RAD_BF16) return HCH_NO(RAD_E_DTYPE);
    if (hch_numel(&w) < n) return HCH_NO(RAD_E_SHAPE);
    long long My = 0;
    const long long y_ld = hch_rows_pitch(&y, n, &My);
    if (y_ld < 0) return HCH_NO(RAD_E_STRIDE);
    if (My < rows) return HCH_NO(RAD_E_SHAPE);
    const float eps = (float)hch_getf(a, "eps", 1e-6), wadd = (float)hch_getf(a, "wadd", 0.0);
    const float mult = (float)hch_getf(a, "mult", 1.0);
    const int thr = hch_act_threads((int)rows, (int)n);
    const bool chain = ds_chain(a, rows);
#define FZ_PCN(WF, T, HM)                                                                          \
    HCH_CH_EMIT(chain, stream, (post_collapse_norm_kernel<WF, T, HM, CH>),                         \
                dim3(hch_cliff_rows((uint32_t)rows, 1, T / kFzWave)), dim3(T), 0,                  \
                (const uint16_t*)xi.data, (long)xi.stride[0], (const uint16_t*)h.data,             \
                (long)h.stride[0], (const float*)po.data, (long)po.stride[0],                      \
                (const float*)cb.data, (long)cb.stride[0], (uint16_t*)o.data, (long)o.stride[0],   \
                (const float*)pre.data, (long)pre.stride[0], (long)pre.stride[1],                  \
                (uint16_t*)x.data, (uint32_t)x.stride[0], (const void*)w.data, (uint16_t*)y.data,  \
                (uint32_t)y_ld, (uint32_t)n, (int)hc, eps, wadd, mult, (uint32_t)rows)
#define FZ_PCN_T(WF, HM)                                                                           \
    return thr == 1024 ? FZ_PCN(WF, 1024, HM) : thr == 512 ? FZ_PCN(WF, 512, HM) : FZ_PCN(WF, 256, HM)
#define FZ_PCN_W(WF)                                                                               \
    do { if (hc <= 4) FZ_PCN_T(WF, 4); FZ_PCN_T(WF, 8); } while (0)
    if (w.dtype == RAD_F32) FZ_PCN_W(true);
    FZ_PCN_W(false);
#undef FZ_PCN_W
#undef FZ_PCN_T
#undef FZ_PCN
}

}  // namespace

/* The two exports the row table names (r4d_ds41_elem.hip's tail, verbatim). */
extern "C" int hch_rad_mhc_collapse_rmsnorm(const RadArgs* a, RadStream s) {
    return collapse_norm_body(a, s);
}
extern "C" int hch_rad_mhc_post_collapse_rmsnorm(const RadArgs* a, RadStream s) {
    return post_collapse_norm_body(a, s);
}
