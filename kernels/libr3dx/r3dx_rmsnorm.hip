/* r3dx_rmsnorm.hip -- the example unit: the three-layer contract in one translation unit.
 *
 *   Layer 1  rmsnorm_kernel<THR,XDT,WDT>   the device arithmetic, templated on the thread count
 *                                          and on both operand dtypes.
 *   Layer 2  r3dx_rmsnorm_bf16(...)        the C launcher: validate, pick the instantiation,
 *                                          issue ONE launch, return 0/-1/-2/-3/-4.
 *   Layer 3  r3dx_rad_rmsnorm(...)         the shim: RadArgs -> tensors/params -> launcher call,
 *                                          RAD status back. This is what the row names.
 *
 * A sibling copies this file per fusion: rename the three layers, keep the contract. The row
 * table (r3dx_rows.cpp) never sees HIP; the kernel never sees RadArgs.
 *
 * Arithmetic, per libref's rms_rows (libref/ref_elementwise.cpp) -- the recorded answers the
 * fixture carries were produced by exactly this:
 *
 *   ss = sum_i x_i^2          f32, ascending index order within a lane
 *   s  = rsqrtf(ss/n + eps)
 *   y_i = bf16( x_i * s * (w_i + wadd) * mult )     w absent -> (w_i + wadd) = 1
 *
 * f32 accumulation throughout, wadd added in f32 after the gain load (forming 1+w in bf16 loses
 * 0.3% per channel), and only the store narrows. Two passes over the row: n is small enough that
 * the row is in L1 for the second pass, and one pass would need the row resident in registers.
 * The block sum brackets differently from libref's sequential ascending sum (strided per-lane
 * partials, then a wave tree) -- inside kbench's 4e-3 rel-L2 for rmsnorm bf16, not bitwise.
 *
 * Thread policy is libr3d's row_threads (r3d_model_bf16.hip): n <= kNarrowN -> 32 threads (one
 * wave, no LDS round trip), else 256. A short row in a 256-thread block wastes 87% of the wave.
 */

#include "r3dx.h"

#include "r3dx_common.h"
#include "r3dx_codecs.h"
#include "r3dx_launch.h"

/* ================================================================== layer 1: the kernel */

namespace {

/* The two thread shapes, mirroring libr3d's policy constants (r3d_model_bf16.hip). */
constexpr uint32_t kThreads  = 256;
constexpr uint32_t kNarrow   = 32;    /* one wave */
constexpr uint32_t kNarrowN  = 256;   /* at or below this, one wave per row */

/* One x element, widened. XDT is R3DX_DT_BF16 or R3DX_DT_F32 (the launcher's codes, translated
 * from the tensor's RAD dtype by the shim). */
template <int XDT>
__device__ __forceinline__ float ld_x(const void* base, size_t row_off, uint32_t i) {
    if constexpr (XDT == R3DX_DT_BF16)
        return bf16_to_f32(ldg_u16((const uint16_t*)base + row_off + i));
    else
        return ldg_f32((const float*)base + row_off + i);
}

/* The gain factor (w_i + wadd) in f32, or 1 with no gain at all. WDT is R3DX_DT_N / _BF16 /
 * _F32; the shim has already refused wadd != 0 when WDT == R3DX_DT_N, as libref does. */
template <int WDT>
__device__ __forceinline__ float ld_gain(const void* w, uint32_t i, float wadd) {
    if constexpr (WDT == R3DX_DT_N)
        return 1.0f;
    else if constexpr (WDT == R3DX_DT_F32)
        return ldg_f32((const float*)w + i) + wadd;
    else
        return bf16_to_f32(ldg_u16((const uint16_t*)w + i)) + wadd;
}

/* One workgroup per row. `x_ld`/`y_ld` are the row pitches in ELEMENTS of each operand (the
 * launcher's contract: 0 means dense, filled in by the launcher). */
template <int THR, int XDT, int WDT>
__global__ __launch_bounds__(THR)
void rmsnorm_kernel(const void* __restrict__ x, const void* __restrict__ w,
                    uint16_t* __restrict__ y, uint32_t n, float eps, float wadd, float mult,
                    uint32_t x_ld, uint32_t y_ld) {
    __shared__ float lds[THR / kWave];
    const uint32_t m   = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    /* Pass 1: the sum of squares. Strided per-lane partials, then the block tree (block_sum
     * takes the wave sums through LDS and adds them in wave order). */
    float ss = 0.0f;
    for (uint32_t i = tid; i < n; i += THR) {
        const float v = ld_x<XDT>(x, (size_t)m * x_ld, i);
        ss += v * v;
    }
    ss = block_sum<THR>(ss, lds);

    const float s = rsqrtf(ss / (float)n + eps);

    /* Pass 2: scale and store. -ffp-contract=off is on for this TU (CMakeLists): v*s and the
     * gain product must round exactly where libref rounds, element by element. */
    for (uint32_t i = tid; i < n; i += THR) {
        const float v = ld_x<XDT>(x, (size_t)m * x_ld, i);
        const float g = ld_gain<WDT>(w, i, wadd);
        y[(size_t)m * y_ld + i] = f32_to_bf16(v * s * g * mult);
    }
}

}  /* namespace */

/* ================================================================== layer 2: the launcher */

extern "C" int r3dx_rmsnorm_bf16(long x, long w, long y, int M, int n, float eps, float wadd,
                                 float mult, int x_ld, int y_ld, int xdt, int wdt,
                                 long stream) {
    if (!x || !y) return -1;                          /* a null pointer */
    if (wdt != R3DX_DT_N && !w) return -1;            /* a gain code with no gain pointer */
    if (M <= 0 || n <= 0) return -2;                  /* a bad extent */
    if (xdt != R3DX_DT_BF16 && xdt != R3DX_DT_F32) return -2;
    if (wdt != R3DX_DT_N && wdt != R3DX_DT_BF16 && wdt != R3DX_DT_F32) return -2;
    if (!x_ld) x_ld = n;                              /* 0 pitch means dense */
    if (!y_ld) y_ld = n;
    if (x_ld < n || y_ld < n) return -3;              /* a pitch that does not describe the operand */

    const uint32_t thr = (uint32_t)n <= kNarrowN ? kNarrow : kThreads;

#define R3DX_RN(THR, XDT, WDT)                                                        \
    R3DX_KLAUNCH(R3DX_KNAME(rmsnorm_kernel<THR, XDT, WDT>),                           \
                 dim3((uint32_t)M), dim3((uint32_t)(THR)), stream,                    \
                 (const void*)x, (const void*)w, (uint16_t*)y, (uint32_t)n,           \
                 eps, wadd, mult, (uint32_t)x_ld, (uint32_t)y_ld)

#define R3DX_RN_W(XDT)                                          \
    do {                                                        \
        if (thr == kNarrow) {                                   \
            if      (wdt == R3DX_DT_N)    R3DX_RN(kNarrow, XDT, R3DX_DT_N);   \
            else if (wdt == R3DX_DT_BF16) R3DX_RN(kNarrow, XDT, R3DX_DT_BF16);\
            else                          R3DX_RN(kNarrow, XDT, R3DX_DT_F32); \
        } else {                                                \
            if      (wdt == R3DX_DT_N)    R3DX_RN(kThreads, XDT, R3DX_DT_N);  \
            else if (wdt == R3DX_DT_BF16) R3DX_RN(kThreads, XDT, R3DX_DT_BF16);\
            else                          R3DX_RN(kThreads, XDT, R3DX_DT_F32);\
        }                                                       \
    } while (0)

    if (xdt == R3DX_DT_BF16) R3DX_RN_W(R3DX_DT_BF16);
    else                     R3DX_RN_W(R3DX_DT_F32);

#undef R3DX_RN
#undef R3DX_RN_W

    return hipGetLastError() == hipSuccess ? 0 : -4;   /* the launch failed */
}

/* ================================================================== layer 3: the shim */

extern "C" int r3dx_rad_rmsnorm(const RadArgs* a, RadStream stream) {
    const RadTensor* x = r3dx_opt(a, 0);
    const RadTensor* w = r3dx_opt(a, 1);   /* absent optional -> null (rad_arg_in) */
    const RadTensor* y = r3dx_opt(a, 2);
    r3dx_trace_desc("rmsnorm.x", x);
    r3dx_trace_desc("rmsnorm.w", w);
    r3dx_trace_desc("rmsnorm.y", y);
    if (!x || !y) return R3DX_NO(RAD_E_INVAL);        /* required operands: an issue bug */

    /* The dtype comes from the TENSORS, never from the `dtype` parameter (a band predicate). */
    int xdt;
    if      (r3dx_is_bf16(x)) xdt = R3DX_DT_BF16;
    else if (r3dx_is_f32(x))  xdt = R3DX_DT_F32;
    else                      return R3DX_NO(RAD_E_DTYPE);
    if (!r3dx_is_bf16(y)) return R3DX_NO(RAD_E_DTYPE);   /* y is bf16 in either case, as libref's is */

    int wdt = R3DX_DT_N;
    if (w) {
        if      (r3dx_is_bf16(w)) wdt = R3DX_DT_BF16;
        else if (r3dx_is_f32(w))  wdt = R3DX_DT_F32;
        else                      return R3DX_NO(RAD_E_DTYPE);
        if (!r3dx_contig(w)) return R3DX_NO(RAD_E_STRIDE);  /* the kernel reads w flat: w[i] */
    }

    const double eps  = r3dx_getf(a, "eps",  1e-6);
    const double wadd = r3dx_getf(a, "wadd", 0.0);
    const double mult = r3dx_getf(a, "mult", 1.0);
    if (!w && wadd != 0.0) return R3DX_NO(RAD_E_INVAL);    /* libref: wadd needs a gain */

    /* `n` defaults to the gain's last axis, exactly as libref's ref_rmsnorm does. M comes from
     * the OPERANDS, not the `M` parameter (which is the band's upper bound, per r3dx.h). */
    const long long nn = r3dx_geti_or(a, "n", w ? r3dx_dim(w, (int)w->rank - 1) : 0);
    if (nn <= 0) return R3DX_NO(RAD_E_SHAPE);
    if (w && r3dx_numel(w) < nn) return R3DX_NO(RAD_E_SHAPE);

    long long M = 0, My = 0;
    const long long x_ld = r3dx_rows_pitch(x, nn, &M);
    const long long y_ld = r3dx_rows_pitch(y, nn, &My);
    if (x_ld < 0 || y_ld < 0) return R3DX_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M || M > 2147483647ll || nn > 2147483647ll)
        return R3DX_NO(RAD_E_SHAPE);

    const int rc = r3dx_rmsnorm_bf16(r3dx_addr(x), r3dx_addr(w), r3dx_addr(y),
                                     (int)M, (int)nn, (float)eps, (float)wadd, (float)mult,
                                     (int)x_ld, (int)y_ld, xdt, wdt, (long)(uintptr_t)stream);
    if (rc != 0) return R3DX_NO(RAD_E_DEVICE);
    return RAD_OK;
}

/* ================================================================== the row's shape hook */

/* Pure host, no side effects, called before anything is allocated: how a cold caller (rad-kbench
 * --record, r3dx_selftest, rad-schemas) sizes and fills each operand. Operands follow the schema:
 * IN("x") [M,n], WGTO("w") [n], OUT("y") [M,n]. */
extern "C" int r3dx_shape_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const char* dt = r3dx_pgets(p, n_p, "dtype");
    if (!dt || !dt[0]) return RAD_E_UNSUPPORTED;
    const uint32_t code = rad_dtype_parse(dt);
    if (code == RAD_DT_INVALID) return RAD_E_UNSUPPORTED;
    const long long M = r3dx_pgeti_or(p, n_p, "M", 0);
    const long long n = r3dx_pgeti_or(p, n_p, "n", 0);
    if (M <= 0 || n <= 0 || operand < 0 || operand > 2) return RAD_E_UNSUPPORTED;

    out->dtype      = code;
    out->rank       = 2;
    out->shape[0]   = M;
    out->shape[1]   = n;
    out->fill       = RAD_FILL_NORMAL;
    out->fill_chunk = 0;
    out->idx_max    = 0;
    out->idx_const  = -1;
    out->flags      = 0;
    if (operand == 1) {                 /* the gain: [n], shared by every row */
        out->rank     = 1;
        out->shape[0] = n;
    }
    return RAD_OK;
}