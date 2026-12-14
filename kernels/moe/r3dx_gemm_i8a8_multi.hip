/* r3dx_gemm_i8a8_multi.hip -- gemm_nt_q_multi: up to five int8 linears at one M (<= 16) and K
 * in ONE launch, the slice table's blocks partitioned per slice.
 *
 *   y_i[M,N_i] = a[src_i][M,K] @ dequant(b_i)[N_i,K]^T, i = 0..n-1, one launch.
 *
 * Ported from libr4d's gemm_i8_kpar_multi_kernel (source/libr4d/r4d_gemm_i8a8.hip) onto libr3d's
 * own gemm_i8a8_wmma_kernel<false, 1, 128> (source/libr3d/r3d_gemm_i8a8.hip): the group law, the
 * LDS staging, the asm fold and the store are that kernel's body verbatim; the only changes are
 *   - a block finds its slice -- s = the first index with b < S.end[s] -- and reads every
 *     per-slice pointer and pitch from S instead of the kernel arguments, and
 *   - the grid is 1-D: block b covers the 128-column tile (b - end[s-1]) * 128 of slice s.
 * The geometry is fixed by the row's constraints (M <= 16, group 128, no tunables): MT = 1 (one
 * 16-row tile; the band needs no second), SB = kGroup = 128, NT = false (the dot2 path; the WMMA
 * arm buys nothing over paired dot2 on gfx11, r3d_common.h).
 *
 * Where r4d's multi gives a block 16 columns and spreads waves across K (gemm_i8_kpar_body),
 * r3d's kernel gives a wave 16 columns and loops the whole K (N-split across the eight waves);
 * the multi form keeps r3d's split and adds only the slice table. The saving is the launch (five
 * linears, one dispatch) and the activation read: every block of every slice stages its 16 x 128
 * tile from the same M x K plane, which the first block's wavefronts leave in L2 for the rest.
 *
 * The slice table mirrors r4d's: QM_A 0, QM_B 6, QM_Y 16, QM_NIN 3; slice i reads operands
 * {2*src, 2*src+1, 6+2i, 7+2i, 16+i} -- activation, its f32 scale, i8 weight, bf16 scale,
 * output -- and writes y i. The slices present are 0..n-1 (N_i <= 0 ends the list).
 *
 * The group law is the reference's, bit for bit: the product (sub * a_scale) * b_scale is
 * rounded to f32 and added, never fused, in ascending group order (the asm block's comment in
 * the kernel body carries the full account).
 */

#include <hip/hip_runtime.h>

#include "r3dx.h"
#include "r3d_common.h"
#include "r3d_codecs.h"
#include "r3d_launch.h"

#include <cstring>

namespace {

constexpr int kWaves        = 8;
constexpr int kBlockThreads = kWaves * kWave;
constexpr int kGroup        = 128;   /* the scale group: one k tile, eight wmma steps */
constexpr int kMultiMax     = 5;     /* gemm_nt_q_multi's operand table holds five slices */
constexpr int kMT           = 1;     /* M <= 16: one 16-row tile, the row's band */

/* The slice table, passed by value: five slices of five pointers and five pitches, ~400 bytes
 * of kernel argument buffer. end[] is the cumulative 128-column block count through each slice;
 * n[i] the slice's N; ns the slices present. */
struct I8MSlices {
    const int8_t*   a[kMultiMax];    int a_ld[kMultiMax];    /* activation, row pitch in i8 */
    const float*    sa[kMultiMax];   int sa_rb[kMultiMax];   /* activation scale, row stride */
    const uint8_t*  b[kMultiMax];    int b_rb[kMultiMax];    /* i8 weight, row stride */
    const uint16_t* sb[kMultiMax];   int sb_rb[kMultiMax];   /* bf16 weight scale, row stride */
    uint16_t*       y[kMultiMax];    int y_ld[kMultiMax];    /* output, row pitch */
    int n[kMultiMax];                                          /* N per slice */
    int end[kMultiMax + 1];                                    /* cumulative block counts */
    int ns;
};

/* Signed i8 in, signed i32 out: the builtin's sign selectors take the operands' signedness as
 * compile-time constants, both signed for this grid. */
template <bool NT>
__device__ __forceinline__ r3d_u32x4 ldw(const uint8_t* p)
{
    if constexpr (NT) return *(const __attribute__((address_space(1))) r3d_u32x4*)p;
    else return __builtin_bit_cast(r3d_u32x4, *(const uint4*)p);
}

/* The body of r3d_gemm_i8a8.hip's gemm_i8a8_wmma_kernel<false, 1, 128>, verbatim but for the
 * slice indirection: the per-slice pointers and pitches arrive through S, the block's slice is
 * the first index with blockIdx.x < S.end[s], and the block's tile within that slice is
 * (blockIdx.x - end[s-1]). y[M,N] = a[M,K] @ b[N,K]^T per slice, MT 16-row tiles a wave, one
 * 16-column tile a wave, one scale group a k tile. The dot2 arm's contract: K a multiple of the
 * group, the group term the reference's, in ascending group order. */
template <bool NT, int MT, int SB>
__global__ __launch_bounds__(kBlockThreads) R3D_WAVES(8) void gemm_i8a8_multi_kernel(
    const I8MSlices S, int M, int K)
{
    __shared__ __align__(16) uint32_t s_a[MT * 16 * (SB / 4 + 1)];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wave = tid / kWave;
    const uint32_t r = lane & 15;                   // the replicated row/column index

    /* The block's slice: end[] is strictly increasing (N_i >= 1 gives every slice a block) and
     * end[ns-1] is the total, so b < end[ns-1] always stops the scan inside the table. */
    uint32_t b = blockIdx.x;
    uint32_t s = 0;
    while (b >= (uint32_t)S.end[s]) ++s;
    const uint32_t bx = b - (s ? (uint32_t)S.end[s - 1] : 0u);

    const int N = S.n[s];
    const uint32_t n0 = bx * kWaves * 16 + wave * 16 + r;
    const int n_real = (int)(n0 < (uint32_t)N ? n0 : (uint32_t)(N - 1));
    const int mbase = (int)blockIdx.y * MT * 16;    // this block's first row; 1-D grid => 0

    const int8_t*   a    = S.a[s];
    const int      a_ld = S.a_ld[s];
    const float*   sa   = S.sa[s];
    const int      sa_rb = S.sa_rb[s];
    const uint8_t* B    = S.b[s];
    const int      b_rb = S.b_rb[s];
    const uint16_t* sb  = S.sb[s];
    const int      sb_rb = S.sb_rb[s];
    uint16_t*      Y    = S.y[s];
    const int      y_ld = S.y_ld[s];

    const uint8_t* w = B + (size_t)n_real * b_rb;   // the row base: NO group offset
    v8float acc[MT];
    #pragma unroll
    for (int i = 0; i < MT; ++i) acc[i] = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

    for (int g = 0; g < K / SB; ++g) {
        const int kt = g * SB;

        /* Stage MT*16 rows x 128 i8, row-major as the quantiser stored them. A row past M
         * re-reads the last real row, whose products the store drops. */
        for (int i = (int)tid; i < MT * 16 * (SB / 4); i += kBlockThreads) {
            const int row = i / (SB / 4), d = i % (SB / 4);
            const int rr = mbase + row;
            const uint32_t src =
                *(const uint32_t*)(a + (size_t)(rr < M ? rr : M - 1) * a_ld + kt + 4 * d);
            s_a[(size_t)row * (SB / 4 + 1) + d] = src;
        }
        group_barrier();

        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            const uint32_t* ap = s_a + (size_t)(i * 16 + r) * (SB / 4 + 1);
            v8int sub = v8int{ 0, 0, 0, 0, 0, 0, 0, 0 };
            for (int k = 0; k < SB; k += 16) {
                const r3d_u32x4 aq = *(const r3d_u32x4*)(ap + k / 4);
                // The group's k-base enters once (kt); the row base carries none.
                const r3d_u32x4 bq = ldw<NT>(w + kt + k);
                sub = wmma_i8(v4int{ (int)aq.x, (int)aq.y, (int)aq.z, (int)aq.w },
                              v4int{ (int)bq.x, (int)bq.y, (int)bq.z, (int)bq.w }, sub);
            }
            /* The group term, the reference's parentheses and the reference's roundings: the
             * product (sub * a_scale) * b_scale is rounded to f32 and then added, a v_mul and a
             * v_add, never a v_fmac. A fused multiply-add keeps the product unrounded, which
             * lands about half the launches of a model one bf16 step from quant_dot at their
             * worst element; libref and every unit here are built -ffp-contract=off, and an asm
             * fmac is outside that flag's reach. The b_scale load, its drain, its convert and
             * the eight terms run as one asm block: the load goes straight from global, the
             * drain is a vmcnt this asm owns, and the scale's register is written only by this
             * block's global_load, so no fragment load can clobber it mid-group. v20 (the scale)
             * and v21 (the rounded product) are named in the clobber because this LLVM aliases a
             * constrained asm output with a dead input register; the clobber keeps every
             * t/acc/sub register out of both across the block. The weight's scale is bf16: its
             * f32 is the word shifted up 16. The activation's scale is this group's, one per
             * (row, group). */
            float t[8];
            #pragma unroll
            for (int g2 = 0; g2 < 8; ++g2) {
                const int m = mbase + i * 16 + g2 * 2 + (int)(lane >> 4);
                t[g2] = (float)sub[g2] * sa[(size_t)(m < M ? m : M - 1) * sa_rb + g];
            }
            {
                const uint64_t ga = (uint64_t)(sb + (size_t)n_real * sb_rb + g);
                asm volatile(
                    "global_load_u16 v20, %[ga], off\n\t"
                    "s_waitcnt vmcnt(0)\n\t"
                    "v_lshlrev_b32_e32 v20, 16, v20\n\t"
                    "v_mul_f32_e32 v21, %[t0], v20\n\t"
                    "v_add_f32_e32 %[a0], %[a0], v21\n\t"
                    "v_mul_f32_e32 v21, %[t1], v20\n\t"
                    "v_add_f32_e32 %[a1], %[a1], v21\n\t"
                    "v_mul_f32_e32 v21, %[t2], v20\n\t"
                    "v_add_f32_e32 %[a2], %[a2], v21\n\t"
                    "v_mul_f32_e32 v21, %[t3], v20\n\t"
                    "v_add_f32_e32 %[a3], %[a3], v21\n\t"
                    "v_mul_f32_e32 v21, %[t4], v20\n\t"
                    "v_add_f32_e32 %[a4], %[a4], v21\n\t"
                    "v_mul_f32_e32 v21, %[t5], v20\n\t"
                    "v_add_f32_e32 %[a5], %[a5], v21\n\t"
                    "v_mul_f32_e32 v21, %[t6], v20\n\t"
                    "v_add_f32_e32 %[a6], %[a6], v21\n\t"
                    "v_mul_f32_e32 v21, %[t7], v20\n\t"
                    "v_add_f32_e32 %[a7], %[a7], v21"
                    : [a0] "+v"(acc[i][0]), [a1] "+v"(acc[i][1]), [a2] "+v"(acc[i][2]),
                      [a3] "+v"(acc[i][3]), [a4] "+v"(acc[i][4]), [a5] "+v"(acc[i][5]),
                      [a6] "+v"(acc[i][6]), [a7] "+v"(acc[i][7])
                    : [ga] "v"(ga),
                      [t0] "v"(t[0]), [t1] "v"(t[1]), [t2] "v"(t[2]), [t3] "v"(t[3]),
                      [t4] "v"(t[4]), [t5] "v"(t[5]), [t6] "v"(t[6]), [t7] "v"(t[7])
                    : "v20", "v21");
            }
        }
        group_barrier();                      // the next tile's stage must not race this one's reads
    }

    const bool keep = (n0 < (uint32_t)N);
    if (!keep) return;
    #pragma unroll
    for (int i = 0; i < MT; ++i)
    #pragma unroll
        for (int g2 = 0; g2 < 8; ++g2) {
            const int m = mbase + i * 16 + g2 * 2 + (int)(lane >> 4);
            if (m < M) Y[(size_t)m * y_ld + n0] = f32_to_bf16(acc[i][g2]);
        }
}

/* The launcher layer: pointers and geometry in, RAD status out. The grid is 1-D -- one
 * 128-column tile per block, the blocks of every slice concatenated -- and the slice table
 * carries every per-slice pointer and pitch. */
int gemm_i8a8_multi_launch(const I8MSlices& S, int M, int K, int blocks, RadStream s)
{
    const dim3 grid((unsigned)blocks), block((unsigned)kBlockThreads);
    /* The geometry is the row's constants: NT false (the dot2 path), MT 1 (the M <= 16 band),
     * SB kGroup (the staged scale group). The parentheses keep the template commas out of the
     * launch macro's argument split, as r4d's R4D_EMIT does. */
    R3D_KLAUNCH((gemm_i8a8_multi_kernel<false, kMT, kGroup>), grid, block, (hipStream_t)s, S, M, K);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

}  // namespace

/* The shim: operand-level validation per slice (the single-op row's checks, r3d_rad_gemm_nt_q_
 * i8a8, slice by slice) plus the table's own invariants -- one M and K across slices, cumulative
 * end[], the slices present 0..n-1 -- then the one launch. */
extern "C" int r3dx_rad_gemm_i8a8_multi(const RadArgs* a, RadStream s)
{
    static const char* const kN[kMultiMax]   = { "N0", "N1", "N2", "N3", "N4" };
    static const char* const kSrc[kMultiMax] = { "src0", "src1", "src2", "src3", "src4" };
    if (!a || !a->t) return R3D_NO(RAD_E_INVAL);
    const char* dt = r3d_gets(a, "dtype");
    if (!dt || (std::strcmp(dt, "i8a8") != 0 && std::strcmp(dt, "i8a8h") != 0))
        return R3D_NO(RAD_E_DTYPE);
    /* The multi kernel stages one 128 group; the single-op row's 256 arm (i8a8h only) has no
     * slice-table form here, and the row's constraint already says group 128. */
    const long long grp = r3d_geti_or(a, "group", kGroup);
    if (grp != kGroup) return R3D_NO(RAD_E_SHAPE);
    const long long K = r3d_geti_or(a, "K", 0);
    if (K < 1 || K % grp) return R3D_NO(RAD_E_SHAPE);
    const long long G = K / grp;

    I8MSlices S{};
    long long M = -1;
    int blocks = 0;
    for (int i = 0; i < kMultiMax; ++i) {
        const long long Ni = r3d_geti_or(a, kN[i], 0);
        if (Ni <= 0) break;                                  /* the slices present are 0..n-1 */
        const long long src = r3d_geti_or(a, kSrc[i], 0);
        if (src < 0 || src >= 3) return R3D_NO(RAD_E_SHAPE);
        const int at[5] = { 2 * (int)src, 2 * (int)src + 1, 6 + 2 * i, 7 + 2 * i, 16 + i };
        const RadTensor* A  = r3d_opt(a, at[0]);
        const RadTensor* AS = r3d_opt(a, at[1]);
        const RadTensor* B  = r3d_opt(a, at[2]);
        const RadTensor* BS = r3d_opt(a, at[3]);
        const RadTensor* Y  = r3d_opt(a, at[4]);
        if (!A || !AS || !B || !BS || !Y) return R3D_NO(RAD_E_INVAL);
        if (!r3d_is_i8(A) || !r3d_is_f32(AS) || B->dtype != RAD_I8 ||
            BS->dtype != RAD_BF16 || !r3d_is_bf16(Y)) return R3D_NO(RAD_E_DTYPE);
        if (Ni % 16) return R3D_NO(RAD_E_SHAPE);
        const long long ynel = r3d_numel(Y);
        if (ynel % Ni) return R3D_NO(RAD_E_SHAPE);
        const long long Mi = ynel / Ni;
        if (Mi < 1 || Mi > 16) return R3D_NO(RAD_E_SHAPE);   /* the row's band, at runtime */
        if (M >= 0 && Mi != M) return R3D_NO(RAD_E_SHAPE);   /* one M across the slices */
        if (r3d_numel(A) < Mi * K || r3d_numel(AS) < Mi * G ||
            r3d_numel(B) < Ni * K || r3d_numel(BS) < Ni * G) return R3D_NO(RAD_E_SHAPE);
        const long long ap = r3d_row_pitch(A);
        if (ap < K || ap % 4) return R3D_NO(RAD_E_STRIDE);
        const long long asp = Mi > 1 ? r3d_row_pitch(AS) : G;
        if (asp < G) return R3D_NO(RAD_E_STRIDE);
        if (!r3d_contig(B)) return R3D_NO(RAD_E_STRIDE);
        const long long bp = r3d_row_pitch(B), bsp = r3d_row_pitch(BS);
        if (bp < K || (bp & 15) || bsp < G) return R3D_NO(RAD_E_STRIDE);
        long long yrows = 0;
        const long long yp = r3d_rows_pitch(Y, Ni, &yrows);
        if (yp < Ni) return R3D_NO(RAD_E_STRIDE);
        if (!r3d_aligned(r3d_p(A), 4) || !r3d_aligned(r3d_p(B), 16) ||
            !r3d_aligned(r3d_p(Y), 16)) return R3D_NO(RAD_E_ALIGN);
        S.a[i]   = (const int8_t*)r3d_p(A);   S.a_ld[i]  = (int)ap;
        S.sa[i]  = (const float*)r3d_p(AS);   S.sa_rb[i] = (int)asp;
        S.b[i]   = (const uint8_t*)r3d_p(B);  S.b_rb[i]  = (int)bp;
        S.sb[i]  = (const uint16_t*)r3d_p(BS); S.sb_rb[i] = (int)bsp;
        S.y[i]   = (uint16_t*)r3d_wp(Y);      S.y_ld[i]  = (int)yp;
        S.n[i]   = (int)Ni;
        blocks += (int)((Ni + kWaves * 16 - 1) / (kWaves * 16));
        S.end[i] = blocks;
        S.ns = i + 1;
        M = Mi;
    }
    if (S.ns == 0) return R3D_NO(RAD_E_SHAPE);
    const int e = gemm_i8a8_multi_launch(S, (int)M, (int)K, blocks, s);
    if (e == 0) return RAD_OK;
    return R3D_NO(e == -4 ? RAD_E_DEVICE : RAD_E_INVAL);
}
