// hch_stretch.hip -- slice item 3: the token-gate steering kernels and the fused cast+tgate add.
//
//   hc_token_gate_eval   per-token multi-gate cosine soft-ramp evaluator: for each token row m and
//                        gate g with its eval bit set, reads h[m, 0:hc*n], centres it by the gate
//                        table's mean row, projects onto the gate's direction, and stores the
//                        soft-ramped gate value (raw e_t, or e_t * gscale) into row_gates[m, g];
//                        gates whose cfg phase is outside [2, 4] or whose pmask bit is clear get
//                        the abstain value (-1 raw, 0 scaled). Grid (M, n_gates).
//   hc_token_gate_add    per-token multi-gate steering: each sub-stream s = blockIdx.y steers the
//                        bf16 stream h in place by up to 8 gate directions, gated by the alpha
//                        values in row_gates, with hc_steer_reg (registers, n <= 16 * kThreads) or
//                        hc_steer_mem (one block-wide reduction per steer). Grid (M, hc).
//   hc_cast_tgate_add    the fusion: CAST sequence-latched expert steering AND per-token multi-gate
//                        steering in ONE launch over the same stream -- one read and one write of
//                        h per token row for both operations, where unfused they are two launches
//                        and two round trips of the bf16 stream. Grid (M, hc).
//
// Provenance (research/RESEARCH_plugin_abi.md's 3-layer contract: kernel -> launcher -> shim):
//   kernels            r4d_hc_bf16.hip's hc_token_gate_eval_kernel (:24-95),
//                      hc_token_gate_add_kernel (:170-241), hc_cast_tgate_add_kernel (:243-340)
//                      -- copied from the /tmp/hcex/r_hc_kernels.txt slice, r4d_ -> hch_.
//   launchers/shims    r4d_rad_hc_token_gate_eval / _add / r4d_rad_hc_cast_tgate_add
//                      (r4d_hc_bf16.hip, via r_hc_shims.txt:26-57, :98-125, :127-176).
//   device helpers     hc_red1 / hc_red3 / hc_geodesic_coeffs (r_hc_helpers.txt:64-145),
//                      hc_steer_reg / hc_steer_mem (:147-251), hc_common (r_hc_common.txt:20-40)
//                      -- verbatim, r4d_ -> hch_.
//   f2bf / f2bf2 / f2bf4 / bf2f   r4d_gdn_wmma.h:15-30 (the bf16 codec pair this family uses;
//                      r4d_common.h's f32_to_bf16 rounds differently and the steer law's
//                      bit-identity claims are stated against f2bf/bf2f).
//
// What this unit deliberately does NOT port, and why:
//   - hc_token_gate_pid_kernel (__launch_bounds__(1), a rollback-exact rolling-window PID): its
//     operands appear in no in-scope row's shape hook (the pid row r4d_rows.cpp:4344 is out of
//     the slice's nine ops).
//   - mtp_enter, hc_cast_route, hc_cast_add, hc_project: other rows of the same file; the model
//     graph's hot path runs eval/add/cast_tgate (RESEARCH_fusions.md rank #4).
//   - wave_dot_swz + the F8 (E4M3) mix paths + want_wg + kDownTAMax/kUpRows/kUpTB/kFp8Grp/
//     kDotU: they serve mix_down/mix_up's strided-LDS inner loop and the fp8 twins, none of
//     which is in this slice. (wave_dot_swz was the only caller of load_tr_b128; hch_common.h's
//     copy uses the _v8i16 builtin, which does compile on gfx1100.)
//   - The chained-launch (CH) variants: the token-gate kernels are plain one-shot launches in
//     r4d_hc_bf16.hip too -- no chain parameter appears in their signatures.
//
// RDNA3 deltas: none in the math. kWave = 32 (wave32), kThreads = 256, and every instruction
// used (ds_bpermute via the builtins in hch_common.h's wave sum, f2bf/bf2f's bit ops, perm) is
// gfx11-clean; the only gfx12 spelling in the family (global_load_tr_b128) lives in wave_dot_swz,
// which is not ported. hipcc 7.17 --offload-arch=gfx1100 -fsyntax-only: see README.md.

#include "hch.h"
#include "hch_args.h"
#include "hch_common.h"
#include "hch_emit.h"
#include "hch_gdn_args.h"   /* HCH_DT */

#include <cmath>

namespace {

/* ---- r_hc_head.txt:1-71: the constants this unit reads (the family's others belong to the
 * unported down/up mix kernels and are left behind with them) ---- */
constexpr int kWave    = 32;                    /* wave32 on RDNA3 */
constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;      /* 8 */
constexpr int kHcMax   = 8;

/* ---- r4d_gdn_wmma.h:15-30 verbatim: the bf16 codec pair (NOT r4d_common.h's f32_to_bf16 --
 * see the header comment). The v8bf/v8f typedefs, frag/mma/gemm helpers and the _gfx12-suffixed
 * WMMA builtins of that file are not ported: no kernel here touches them. ---- */
__device__ __forceinline__ unsigned short f2bf(float f) {
    return (unsigned short)((__builtin_bit_cast(unsigned, f) + 0x8000u) >> 16);
}
__device__ __forceinline__ unsigned f2bf2(float a, float b) {
    unsigned ua = __builtin_bit_cast(unsigned, a) + 0x8000u;
    unsigned ub = __builtin_bit_cast(unsigned, b) + 0x8000u;
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);   /* {b_hi16, a_hi16} */
}
__device__ __forceinline__ uint2 f2bf4(float a, float b, float c, float d) {
    return make_uint2(f2bf2(a, b), f2bf2(c, d));
}
__device__ __forceinline__ float bf2f(unsigned short h) {
    return __builtin_bit_cast(float, (unsigned)h << 16);
}

/* ---- r_hc_helpers.txt:64-107 verbatim: the block reductions ---- */

__device__ __forceinline__ float hc_red1(float v, float s_buf[kWaves]) {
    const float w = hch_wave_sum(v);
    if ((threadIdx.x % kWave) == 0) s_buf[threadIdx.x / kWave] = w;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < kWaves; ++k) tot += s_buf[k];
        s_buf[0] = tot;
    }
    __syncthreads();
    const float res = s_buf[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void hc_red3(float v0, float v1, float v2, float s_buf[3][kWaves],
                                        float* o0, float* o1, float* o2) {
    const float w0 = hch_wave_sum(v0);
    const float w1 = hch_wave_sum(v1);
    const float w2 = hch_wave_sum(v2);
    if ((threadIdx.x % kWave) == 0) {
        const int wid = threadIdx.x / kWave;
        s_buf[0][wid] = w0;
        s_buf[1][wid] = w1;
        s_buf[2][wid] = w2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
        for (int k = 0; k < kWaves; ++k) {
            t0 += s_buf[0][k];
            t1 += s_buf[1][k];
            t2 += s_buf[2][k];
        }
        s_buf[0][0] = t0;
        s_buf[1][0] = t1;
        s_buf[2][0] = t2;
    }
    __syncthreads();
    *o0 = s_buf[0][0];
    *o1 = s_buf[1][0];
    *o2 = s_buf[2][0];
    __syncthreads();
}

/* ---- r_hc_helpers.txt:109-145 verbatim: the geodesic law ---- */

/* Exact scale-invariant geodesic cosine rotation coefficients in span(h, d):
 *   h' = a * h + b * d, with ||h'|| == ||h|| and cos(h', d_hat) == cos(theta').
 * Uses scale-invariant angular interpolation toward acos(c_star) weighted by t = min(1, ||d||),
 * avoiding 1/||h|| underdosing and FP32 1 - c*c cancellation near +/-1. */
__device__ __forceinline__ bool hc_geodesic_coeffs(float tot_h, float tot_d, float tot_dot,
                                                   float target, int is_cos,
                                                   float* out_a, float* out_b) {
    if (!isfinite(tot_h) || !isfinite(tot_d) || !isfinite(tot_dot) || !isfinite(target))
        return false;
    if (tot_h <= 1e-24f || tot_d <= 1e-24f) return false;
    const float L_h = sqrtf(tot_h);
    const float L_d = sqrtf(tot_d);
    const float denom = L_h * L_d;
    if (!isfinite(L_h) || !isfinite(L_d) || !isfinite(denom) || denom <= 0.0f) return false;
    const float c = fminf(1.0f, fmaxf(-1.0f, tot_dot / denom));
    const float c_raw = (is_cos != 0) ? target : (target / L_h);
    if (!isfinite(c) || !isfinite(c_raw)) return false;
    const float c_star = fminf(0.999999f, fmaxf(-0.999999f, c_raw));
    if (c >= c_star) return false;
    /* Factored (1 - c)*(1 + c) avoids catastrophic FP32 cancellation near c = +/-1. */
    const float sin_theta = sqrtf(fmaxf(0.0f, (1.0f - c) * (1.0f + c)));
    if (sin_theta <= 1e-4f) return false;
    const float theta = atan2f(sin_theta, c);
    const float sin_star = sqrtf(fmaxf(0.0f, (1.0f - c_star) * (1.0f + c_star)));
    const float theta_star = atan2f(sin_star, c_star);
    /* Scale-invariant angular interpolation toward theta_star (independent of ||h||). */
    const float t = fminf(1.0f, L_d);
    const float dtheta = t * (theta - theta_star);
    if (dtheta <= 1e-7f) return false;
    const float theta_p = theta - dtheta;
    const float a = sinf(theta_p) / sin_theta;
    const float b = (L_h / L_d) * (sinf(dtheta) / sin_theta);
    if (!isfinite(a) || !isfinite(b)) return false;
    *out_a = a;
    *out_b = b;
    return true;
}

/* ---- r_hc_helpers.txt:147-251 verbatim: the steering law ----
 *
 * mode 0 is the plain add (hp += eff_scale * v, one rounding); modes 1..3 rescale first: the
 * geodesic (mode 3) or cosine-projection (mode 2) fold of the steer direction onto the span of
 * the streams, the three sums folded block-wide through hc_red3 so every thread applies the same
 * scale. hc_steer_reg keeps the whole direction in registers (n <= kMaxReg * kThreads);
 * hc_steer_mem re-reads v per steer and reduces block-wide. */

template <int kMaxReg>
__device__ __forceinline__ void hc_steer_reg(float hr[kMaxReg], int cnt,
                                             const float* __restrict__ vs, float eff_scale,
                                             int mode, float target, int is_cos,
                                             float s_red[3][kWaves], bool* modified) {
    if (mode == 0) {
        for (int k = 0; k < cnt; ++k)
            hr[k] += eff_scale * vs[(long)k * kThreads + threadIdx.x];
        *modified = true;
        return;
    }
    float dr[kMaxReg];
    float ss_h = 0.0f, ss_d = 0.0f, dot_hd = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        const float hv = hr[k];
        const float dv = eff_scale * vs[(long)k * kThreads + threadIdx.x];
        dr[k] = dv;
        ss_h += hv * hv;
        ss_d += dv * dv;
        dot_hd += hv * dv;
    }
    float tot_h = 0.0f, tot_d = 0.0f, tot_dot = 0.0f;
    hc_red3(ss_h, ss_d, dot_hd, s_red, &tot_h, &tot_d, &tot_dot);
    if (tot_h <= 1e-24f || tot_d <= 1e-24f) return;
    if (mode == 3) {
        float ga = 1.0f, gb = 0.0f;
        if (!hc_geodesic_coeffs(tot_h, tot_d, tot_dot, target, is_cos, &ga, &gb)) return;
        for (int k = 0; k < cnt; ++k) hr[k] = ga * hr[k] + gb * dr[k];
        *modified = true;
        return;
    }
    const float L_h = sqrtf(tot_h);
    float frac = 1.0f;
    if (mode == 2) {
        const float L_d = sqrtf(tot_d);
        const float p = tot_dot / L_d;
        const float t_star = (is_cos != 0) ? (target * L_h) : target;
        frac = fminf(1.0f, fmaxf(0.0f, (t_star - p) / L_d));
        if (frac <= 1e-12f) return;
    }
    float tot_u = tot_h + 2.0f * frac * tot_dot + frac * frac * tot_d;
    if (tot_u <= 1e-4f * fmaxf(tot_h, frac * frac * tot_d)) {
        float ss_u = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            const float u = hr[k] + frac * dr[k];
            ss_u += u * u;
        }
        tot_u = hc_red1(ss_u, s_red[0]);
    }
    if (tot_u <= 1e-24f) return;
    const float g_scale = L_h * rsqrtf(tot_u);
    for (int k = 0; k < cnt; ++k) hr[k] = (hr[k] + frac * dr[k]) * g_scale;
    *modified = true;
}

__device__ __forceinline__ void hc_steer_mem(unsigned short* __restrict__ hp, long n,
                                             const float* __restrict__ vs, float eff_scale,
                                             int mode, float target, int is_cos,
                                             float s_red[3][kWaves]) {
    if (mode == 0) {
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf(bf2f(hp[i]) + eff_scale * vs[i]);
        return;
    }
    float ss_h = 0.0f, ss_d = 0.0f, dot_hd = 0.0f;
    for (long i = threadIdx.x; i < n; i += kThreads) {
        const float hv = bf2f(hp[i]);
        const float dv = eff_scale * vs[i];
        ss_h += hv * hv;
        ss_d += dv * dv;
        dot_hd += hv * dv;
    }
    float tot_h = 0.0f, tot_d = 0.0f, tot_dot = 0.0f;
    hc_red3(ss_h, ss_d, dot_hd, s_red, &tot_h, &tot_d, &tot_dot);
    if (tot_h <= 1e-24f || tot_d <= 1e-24f) return;
    if (mode == 3) {
        float ga = 1.0f, gb = 0.0f;
        if (!hc_geodesic_coeffs(tot_h, tot_d, tot_dot, target, is_cos, &ga, &gb)) return;
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf(ga * bf2f(hp[i]) + gb * eff_scale * vs[i]);
        return;
    }
    const float L_h = sqrtf(tot_h);
    float frac = 1.0f;
    if (mode == 2) {
        const float L_d = sqrtf(tot_d);
        const float p = tot_dot / L_d;
        const float t_star = (is_cos != 0) ? (target * L_h) : target;
        frac = fminf(1.0f, fmaxf(0.0f, (t_star - p) / L_d));
        if (frac <= 1e-12f) return;
    }
    float tot_u = tot_h + 2.0f * frac * tot_dot + frac * frac * tot_d;
    if (tot_u <= 1e-4f * fmaxf(tot_h, frac * frac * tot_d)) {
        float ss_u = 0.0f;
        for (long i = threadIdx.x; i < n; i += kThreads) {
            const float u = bf2f(hp[i]) + frac * eff_scale * vs[i];
            ss_u += u * u;
        }
        tot_u = hc_red1(ss_u, s_red[0]);
    }
    if (tot_u <= 1e-24f) return;
    const float g_scale = L_h * rsqrtf(tot_u);
    for (long i = threadIdx.x; i < n; i += kThreads)
        hp[i] = f2bf((bf2f(hp[i]) + frac * eff_scale * vs[i]) * g_scale);
}

/* ---- r_hc_common.txt:31-40 verbatim: the shared geometry gate ---- */

static int hc_common(const RadArgs* a, const RadTensor* h, long long* rows, long long* n,
                     long long* hc, long long* hrow, long long hc_min = 2) {
    *n  = hch_geti_or(a, "n", 0);
    *hc = hch_geti_or(a, "hc", 0);
    if (*n <= 0 || *hc < hc_min || *hc > kHcMax) return HCH_NO(RAD_E_SHAPE);
    const long long HN = *n * *hc;
    *hrow = hch_rows_pitch(h, HN, rows);
    if (*hrow < 0 || *rows <= 0) return HCH_NO(RAD_E_STRIDE);
    return RAD_OK;
}

/* ---- r_hc_kernels.txt:24-95 verbatim: the evaluator ---- */

/* Per-token multi-gate cosine soft-ramp evaluator. */
__global__ __launch_bounds__(kThreads)
void hc_token_gate_eval_kernel(const unsigned short* __restrict__ h,
                               const float* __restrict__ gtbl,
                               const float* __restrict__ gcfg,
                               const int32_t* __restrict__ on,
                               float* __restrict__ row_gates,
                               long rows, long n, int hc, long hrow,
                               int n_gates, long rgrow,
                               int eval_mask, int raw_mode) {
    const long r = (long)blockIdx.x;
    const int g = (int)blockIdx.y;
    if (g >= n_gates || r >= rows) return;
    if (((eval_mask >> g) & 1) == 0) return;

    const int32_t flag = on[r];
    const int phase = flag & 0xF;
    const float* cfg = gcfg + (long)g * 5;
    const int pmask = (int)cfg[4];
    if (phase < 2 || phase > 4) {
        if (threadIdx.x == 0) row_gates[r * rgrow + g] = 0.0f;
        return;
    }
    if (pmask <= 0 || ((pmask >> (phase - 2)) & 1) == 0) {
        if (threadIdx.x == 0) row_gates[r * rgrow + g] = raw_mode ? -1.0f : 0.0f;
        return;
    }

    const long hn = (long)hc * n;
    const unsigned short* hp = h + r * hrow;
    const float* mu = gtbl + (long)g * hn;
    const float* c  = gtbl + (long)(n_gates + g) * hn;

    float ss = 0.0f, dot = 0.0f;
    for (long j = threadIdx.x; j < hn; j += kThreads) {
        const float d = bf2f(hp[j]) - mu[j];
        ss  += d * d;
        dot += d * c[j];
    }
    __shared__ float s_ss[kWaves];
    __shared__ float s_dot[kWaves];
    const float wss  = hch_wave_sum(ss);
    const float wdot = hch_wave_sum(dot);
    if ((threadIdx.x % kWave) == 0) {
        const int wid = threadIdx.x / kWave;
        s_ss[wid]  = wss;
        s_dot[wid] = wdot;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot_ss = 0.0f, tot_dot = 0.0f;
        for (int k = 0; k < kWaves; ++k) {
            tot_ss  += s_ss[k];
            tot_dot += s_dot[k];
        }
        const float inv_norm = rsqrtf(tot_ss + 1e-12f);
        const float s      = tot_dot * inv_norm;
        const float tau_lo = cfg[0];
        const float tau_hi = cfg[1];
        const float gscale = cfg[2];
        const float gsign  = cfg[3];
        const float v      = gsign * s;
        float e_t;
        if (tau_hi > tau_lo) {
            const float t = (v - tau_lo) / (tau_hi - tau_lo);
            e_t = fminf(fmaxf(t, 0.0f), 1.0f);
        } else {
            e_t = (v >= tau_lo) ? 1.0f : 0.0f;
        }
        row_gates[r * rgrow + g] = raw_mode ? e_t : (e_t * gscale);
    }
}

/* ---- r_hc_kernels.txt:170-241 verbatim: the steering add ---- */

/* Per-token multi-gate steering (register-cached for n <= 4096). */
__global__ __launch_bounds__(kThreads)
void hc_token_gate_add_kernel(unsigned short* __restrict__ h,
                              const float* __restrict__ v,
                              const float* __restrict__ row_gates,
                              const float* __restrict__ gsteer,
                              long rows, long n, int hc, long hrow,
                              int n_gates, long rgrow, float scale, int gate_mask) {
    const long r = (long)blockIdx.x;
    if (r >= rows) return;
    const float* rg = row_gates + r * rgrow;
    float alpha[RAD_CONTROL_VECTOR_MAX_TOKEN_GATES];
    bool any = false, all_mode0 = true;
    #pragma unroll
    for (int g = 0; g < RAD_CONTROL_VECTOR_MAX_TOKEN_GATES; ++g) {
        const bool active = (g < n_gates) && (((gate_mask >> g) & 1) != 0) &&
                            (!gsteer || gsteer[g * 4 + 0] != 0.0f);
        const float ag = active ? rg[g] : 0.0f;
        alpha[g] = ag;
        if (ag != 0.0f) {
            any = true;
            if (gsteer && (int)gsteer[g * 4 + 1] != 0) all_mode0 = false;
        }
    }
    if (!any) return;

    const long s = (long)blockIdx.y;
    unsigned short* hp = h + r * hrow + s * n;
    if (all_mode0) {
        for (long i = threadIdx.x; i < n; i += kThreads) {
            float delta = 0.0f;
            #pragma unroll
            for (int g = 0; g < RAD_CONTROL_VECTOR_MAX_TOKEN_GATES; ++g) {
                if (g < n_gates && alpha[g] != 0.0f)
                    delta += alpha[g] * v[((long)g * hc + s) * n + i];
            }
            hp[i] = f2bf(bf2f(hp[i]) + scale * delta);
        }
        return;
    }

    __shared__ float s_red[3][kWaves];
    constexpr int kMaxReg = 16;
    if (n <= (long)kMaxReg * kThreads) {
        float hr[kMaxReg];
        int cnt = 0;
        for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hr[cnt] = bf2f(hp[i]);
        bool modified = false;
        for (int g = 0; g < n_gates; ++g) {
            if (alpha[g] == 0.0f) continue;
            const int mode     = gsteer ? (int)gsteer[g * 4 + 1] : 0;
            const float target = gsteer ? gsteer[g * 4 + 2] : 0.0f;
            const int is_cos   = gsteer ? (int)gsteer[g * 4 + 3] : 0;
            const float* vg    = v + ((long)g * hc + s) * n;
            hc_steer_reg<kMaxReg>(hr, cnt, vg, scale * alpha[g], mode, target, is_cos, s_red,
                                  &modified);
        }
        if (modified) {
            cnt = 0;
            for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hp[i] = f2bf(hr[cnt]);
        }
    } else {
        for (int g = 0; g < n_gates; ++g) {
            if (alpha[g] == 0.0f) continue;
            const int mode     = gsteer ? (int)gsteer[g * 4 + 1] : 0;
            const float target = gsteer ? gsteer[g * 4 + 2] : 0.0f;
            const int is_cos   = gsteer ? (int)gsteer[g * 4 + 3] : 0;
            const float* vg    = v + ((long)g * hc + s) * n;
            hc_steer_mem(hp, n, vg, scale * alpha[g], mode, target, is_cos, s_red);
        }
    }
}

/* ---- r_hc_kernels.txt:243-340 verbatim: the fusion ---- */

/* Fused CAST sequence-latched and per-token multi-gate steering on shared layers. */
__global__ __launch_bounds__(kThreads)
void hc_cast_tgate_add_kernel(unsigned short* __restrict__ h,
                              const float* __restrict__ v,
                              const int32_t* __restrict__ on,
                              const int32_t* __restrict__ seq_route,
                              const int32_t* __restrict__ rmap,
                              const float* __restrict__ tv,
                              const float* __restrict__ row_gates,
                              const float* __restrict__ ecfg,
                              const float* __restrict__ gsteer,
                              long rows, long n, int hc, long hrow,
                              int n_routes, int n_experts, int max_slots,
                              int n_gates, long rgrow,
                              float scale, float tscale, int gate_mask) {
    const long r = blockIdx.x;
    if (r >= rows) return;

    int expert = -1;
    if (scale != 0.0f) {
        const int32_t flag = on[r];
        const int phase = flag & 0xF;
        const int slot = (flag >> 8) & 0xFFF;
        if (phase >= 2 && phase <= 4 && slot >= 0 && slot < max_slots) {
            const int route = seq_route[slot];
            if (route >= 0 && route < n_routes) {
                const int cand = rmap[route * 3 + (phase - 2)];
                if (cand >= 0 && cand < n_experts && (!ecfg || ecfg[cand * 4 + 3] != 0.0f))
                    expert = cand;
            }
        }
    }

    float alpha[RAD_CONTROL_VECTOR_MAX_TOKEN_GATES];
    bool any_tg = false;
    if (tscale != 0.0f) {
        const float* rg = row_gates + r * rgrow;
        for (int g = 0; g < n_gates; ++g) {
            const bool active = (((gate_mask >> g) & 1) != 0) && (!gsteer || gsteer[g * 4 + 0] != 0.0f);
            const float ag = active ? rg[g] : 0.0f;
            alpha[g] = ag;
            if (ag != 0.0f) any_tg = true;
        }
    }
    if (expert < 0 && !any_tg) return;

    const long s = (long)blockIdx.y;
    unsigned short* hp = h + r * hrow + s * n;
    __shared__ float s_red[3][kWaves];
    constexpr int kMaxReg = 16;

    if (n <= (long)kMaxReg * kThreads) {
        float hr[kMaxReg];
        int cnt = 0;
        for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hr[cnt] = bf2f(hp[i]);
        bool modified = false;
        if (expert >= 0) {
            const int mode     = ecfg ? (int)ecfg[expert * 4 + 0] : 0;
            const float target = ecfg ? ecfg[expert * 4 + 1] : 0.0f;
            const int is_cos   = ecfg ? ecfg[expert * 4 + 2] : 0;
            const float* vs    = v + ((long)expert * hc + s) * n;
            hc_steer_reg<kMaxReg>(hr, cnt, vs, scale, mode, target, is_cos, s_red, &modified);
        }
        if (any_tg) {
            for (int g = 0; g < n_gates; ++g) {
                if (alpha[g] == 0.0f) continue;
                const int mode     = gsteer ? (int)gsteer[g * 4 + 1] : 0;
                const float target = gsteer ? gsteer[g * 4 + 2] : 0.0f;
                const int is_cos   = gsteer ? (int)gsteer[g * 4 + 3] : 0;
                const float* vg    = tv + ((long)g * hc + s) * n;
                hc_steer_reg<kMaxReg>(hr, cnt, vg, tscale * alpha[g], mode, target, is_cos, s_red,
                                      &modified);
            }
        }
        if (modified) {
            cnt = 0;
            for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hp[i] = f2bf(hr[cnt]);
        }
    } else {
        if (expert >= 0) {
            const int mode     = ecfg ? (int)ecfg[expert * 4 + 0] : 0;
            const float target = ecfg ? ecfg[expert * 4 + 1] : 0.0f;
            const int is_cos   = ecfg ? ecfg[expert * 4 + 2] : 0;
            const float* vs    = v + ((long)expert * hc + s) * n;
            hc_steer_mem(hp, n, vs, scale, mode, target, is_cos, s_red);
        }
        if (any_tg) {
            for (int g = 0; g < n_gates; ++g) {
                if (alpha[g] == 0.0f) continue;
                const int mode     = gsteer ? (int)gsteer[g * 4 + 1] : 0;
                const float target = gsteer ? gsteer[g * 4 + 2] : 0.0f;
                const int is_cos   = gsteer ? (int)gsteer[g * 4 + 3] : 0;
                const float* vg    = tv + ((long)g * hc + s) * n;
                hc_steer_mem(hp, n, vg, tscale * alpha[g], mode, target, is_cos, s_red);
            }
        }
    }
}

}  // namespace

/* ============================================================== the shims
 *
 * r_hc_shims.txt:26-57 (eval), :98-125 (add), :127-176 (cast_tgate), verbatim, r4d_ -> hch_.
 * The pid shim (:59-96), the hc_enter/hc_write shims and the hc_cast_route/hc_cast_add shims
 * (:1-24) belong to rows outside the slice and are left behind with their kernels. Each shim
 * validates dtype, geometry and every operand's row pitch before emitting; the launch itself is
 * hch_emit.h's kernelParams path (hch_emit.h:31-45), so no argument can be silently widened. */

extern "C" int hch_rad_hc_token_gate_eval(const RadArgs* a, RadStream stream) {
    const RadTensor* h         = hch_opt(a, 0);
    const RadTensor* gtbl      = hch_opt(a, 1);
    const RadTensor* gcfg      = hch_opt(a, 2);
    const RadTensor* on        = hch_opt(a, 3);
    const RadTensor* row_gates = hch_opt(a, 4);
    if (!h || !gtbl || !gcfg || !on || !row_gates) return HCH_NO(RAD_E_INVAL);
    HCH_DT(h, RAD_BF16); HCH_DT(gtbl, RAD_F32); HCH_DT(gcfg, RAD_F32);
    HCH_DT(on, RAD_I32); HCH_DT(row_gates, RAD_F32);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1);
    if (rc != RAD_OK) return rc;
    const int n_gates   = (int)hch_geti_or(a, "n_gates", 0);
    const int eval_mask = (int)hch_geti_or(a, "eval_mask", -1);
    const int raw_mode  = (int)hch_geti_or(a, "raw_mode", 0);
    if (n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES) return HCH_NO(RAD_E_INVAL);
    long long tblelems = 0, cfgrows = 0, onrows = 0, rgrows = 0;
    if (hch_rows_pitch(gtbl, 1, &tblelems) < 0 || tblelems < 2LL * n_gates * hc * n)
        return HCH_NO(RAD_E_STRIDE);
    if (hch_rows_pitch(gcfg, 5, &cfgrows) < 0 || cfgrows < n_gates)
        return HCH_NO(RAD_E_STRIDE);
    if (hch_rows_pitch(on, 1, &onrows) < 0 || onrows < rows)
        return HCH_NO(RAD_E_STRIDE);
    const long long rgrow = hch_rows_pitch(row_gates, n_gates, &rgrows);
    if (rgrow < 0 || rgrows < rows) return HCH_NO(RAD_E_STRIDE);

    return HCH_EMIT(stream, hc_token_gate_eval_kernel, dim3((unsigned)rows, (unsigned)n_gates),
                    dim3(kThreads), 0, (const unsigned short*)h->data, (const float*)gtbl->data,
                    (const float*)gcfg->data, (const int32_t*)on->data, (float*)row_gates->data,
                    (long)rows, (long)n, (int)hc, (long)hrow, n_gates, (long)rgrow,
                    eval_mask, raw_mode);
}

extern "C" int hch_rad_hc_token_gate_add(const RadArgs* a, RadStream stream) {
    const RadTensor* h         = hch_opt(a, 0);
    const RadTensor* v         = hch_opt(a, 1);
    const RadTensor* row_gates = hch_opt(a, 2);
    const RadTensor* gsteer    = hch_opt(a, 3);
    if (!h || !v || !row_gates) return HCH_NO(RAD_E_INVAL);
    HCH_DT(h, RAD_BF16); HCH_DT(v, RAD_F32); HCH_DT(row_gates, RAD_F32);
    if (gsteer) { HCH_DT(gsteer, RAD_F32); }
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1);
    if (rc != RAD_OK) return rc;
    const int n_gates   = (int)hch_geti_or(a, "n_gates", 0);
    const int gate_mask = (int)hch_geti_or(a, "gate_mask", -1);
    if (n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES) return HCH_NO(RAD_E_INVAL);
    long long vrows = 0, rgrows = 0;
    if (hch_rows_pitch(v, n, &vrows) < 0 || vrows < (long long)n_gates * hc)
        return HCH_NO(RAD_E_STRIDE);
    const long long rgrow = hch_rows_pitch(row_gates, n_gates, &rgrows);
    if (rgrow < 0 || rgrows < rows) return HCH_NO(RAD_E_STRIDE);
    if (gsteer && hch_numel(gsteer) < (long long)n_gates * 4) return HCH_NO(RAD_E_STRIDE);

    return HCH_EMIT(stream, hc_token_gate_add_kernel, dim3((unsigned)rows, (unsigned)hc),
                    dim3(kThreads), 0, (unsigned short*)h->data, (const float*)v->data,
                    (const float*)row_gates->data,
                    gsteer ? (const float*)gsteer->data : nullptr,
                    (long)rows, (long)n, (int)hc, (long)hrow,
                    n_gates, (long)rgrow, (float)hch_getf(a, "scale", 1.0), gate_mask);
}

extern "C" int hch_rad_hc_cast_tgate_add(const RadArgs* a, RadStream stream) {
    const RadTensor* h         = hch_opt(a, 0);
    const RadTensor* v         = hch_opt(a, 1);
    const RadTensor* on        = hch_opt(a, 2);
    const RadTensor* seq_route = hch_opt(a, 3);
    const RadTensor* rmap      = hch_opt(a, 4);
    const RadTensor* tv        = hch_opt(a, 5);
    const RadTensor* row_gates = hch_opt(a, 6);
    const RadTensor* ecfg      = hch_opt(a, 7);
    const RadTensor* gsteer    = hch_opt(a, 8);
    if (!h || !v || !on || !seq_route || !rmap || !tv || !row_gates) return HCH_NO(RAD_E_INVAL);
    HCH_DT(h, RAD_BF16); HCH_DT(v, RAD_F32); HCH_DT(on, RAD_I32);
    HCH_DT(seq_route, RAD_I32); HCH_DT(rmap, RAD_I32);
    HCH_DT(tv, RAD_F32); HCH_DT(row_gates, RAD_F32);
    if (ecfg) { HCH_DT(ecfg, RAD_F32); }
    if (gsteer) { HCH_DT(gsteer, RAD_F32); }
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1);
    if (rc != RAD_OK) return rc;
    const int n_routes  = (int)hch_geti_or(a, "n_routes", 0);
    const int n_experts = (int)hch_geti_or(a, "n_experts", 0);
    const int max_slots = (int)hch_geti_or(a, "max_slots", 0);
    const int n_gates   = (int)hch_geti_or(a, "n_gates", 0);
    const int gate_mask = (int)hch_geti_or(a, "gate_mask", -1);
    if (n_routes < 1 || n_routes > 16 || n_experts < 1 || n_experts > 16 || max_slots < 1 ||
        n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES)
        return HCH_NO(RAD_E_INVAL);
    if (hch_numel(v) < (long long)n_experts * hc * n || hch_numel(on) < rows ||
        hch_numel(seq_route) < max_slots || hch_numel(rmap) < (long long)n_routes * 3)
        return HCH_NO(RAD_E_STRIDE);
    long long tvrows = 0, rgrows = 0;
    if (hch_rows_pitch(tv, n, &tvrows) < 0 || tvrows < (long long)n_gates * hc)
        return HCH_NO(RAD_E_STRIDE);
    const long long rgrow = hch_rows_pitch(row_gates, n_gates, &rgrows);
    if (rgrow < 0 || rgrows < rows) return HCH_NO(RAD_E_STRIDE);
    if (ecfg && hch_numel(ecfg) < (long long)n_experts * 4) return HCH_NO(RAD_E_STRIDE);
    if (gsteer && hch_numel(gsteer) < (long long)n_gates * 4) return HCH_NO(RAD_E_STRIDE);

    return HCH_EMIT(stream, hc_cast_tgate_add_kernel, dim3((unsigned)rows, (unsigned)hc),
                    dim3(kThreads), 0, (unsigned short*)h->data, (const float*)v->data,
                    (const int32_t*)on->data, (const int32_t*)seq_route->data,
                    (const int32_t*)rmap->data, (const float*)tv->data,
                    (const float*)row_gates->data,
                    ecfg ? (const float*)ecfg->data : nullptr,
                    gsteer ? (const float*)gsteer->data : nullptr,
                    (long)rows, (long)n, (int)hc, (long)hrow,
                    n_routes, n_experts, max_slots, n_gates, (long)rgrow,
                    (float)hch_getf(a, "scale", 1.0), (float)hch_getf(a, "tscale", 1.0),
                    gate_mask);
}