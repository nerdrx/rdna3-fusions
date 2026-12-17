/* rdh_gemv_w2a8.hip -- the w2a8 vocabulary head as a GEMV: the M <= 9 band of gemm_nt_q that
 * libhalo's WMMA tile row (r3dh_rad_gemm_w2a8, the head's winner in the live graph) serves
 * today, rewritten so that one wave owns one 16-row weight tile and every lane streams its own
 * 16 bytes of 2-bit codes straight to registers -- no LDS staging of the weight, no WMMA, no
 * a_sum plane. The weight bytes are identical between the two arms by construction: this
 * slice's layout hooks (r3dh_layout.cpp) are rad_gpu_layout.h's w2a8 block instantiated under
 * this prefix, so the stored codes (r4d.w2a8.frag.g128) and the scale/zero dwords
 * (r4d.w2a8.sz.g128) are the same bytes libhalo's row reads.
 *
 * The lane map is w2_slot's (rad_gpu_layout.h). The word
 *
 *     ((t*kpb + kb)*32 + lh*16 + r)*4 + d      t = output tile, r = lane&15, lh = lane>>4,
 *                                              kb = k-block, d = dword within the block,
 *
 * holds the 16 codes of output row r, half lh, k-block kb, dword d. A lane's uint4 at that
 * word is its 16 bytes = 64 codes, and the four dwords are contiguous (d is the word's last
 * index), so ONE aligned uint4 load serves the lane; across the warp the 32 lanes cover 512
 * contiguous bytes per (tile, group) -- the coalesced read this arm exists for.
 *
 * Byte b of the lane's uint4 (q = b&3, d = b>>2) holds fields f = 4q..4q+3 of word d, and
 * w2_slot's field formula f = 4*(b1b0) + b3 + 2*h decomposes to
 *
 *     kin = 32*d + 16*h + 8*b3 + 4*lh + (b1b0),  h = (f&3)>>1, b3 = f&1, b1b0 = f>>2,
 *
 * so the byte's four codes j = 0..3 sit at k offsets base + {0, 8, 16, 24} with
 * base = kb*128 + 32*d + 4*lh + q. The activation staging below stores exactly that pairing:
 * sAp[(i*NG + gk)*32 + b*2 + lh] = (pack(A[base], A[base+8]), pack(A[base+16], A[base+24])).
 *
 * The 2-bit decode is the m16 row's (r3d_gemm_nt_q_w2a8.hip): the f16 bits of (128 + c) are
 * 0x5800 + 8c for 0 <= c < 4, so a code becomes an f16 with a mask, two shifts and an add
 * (rdh_u2x4_biased), and the dot runs on v_dot2acc_f32_f16 in pairs (dot4_f16x4, whose
 * summand order is the reference's). The group's f16 scale and integer zero are applied once
 * per 128 K, in registers: the half-lane pair (lh, r) and (lh^1, r) folds the group with one
 * shuffle; is = (f0+f1) - (128 + zero)*sum(A) is an exact integer below 2^24 (every term
 * exact, |is| <= 128*127*131); and acc = fmaf(is, sc, acc) in ascending group order is the
 * WMMA row's own f32 chain, so the bf16 outputs agree bit for bit -- rdh_head_smoke checks it.
 *
 * The dispatch: M <= 8 runs as ONE launch (MT rows per wave, guarded stores); M = 9, the head
 * band's declared worst case (range_hi = 9 in the live graph), runs as TWO -- rows 0..7 at
 * MT=8, then row 8 at MT=1 -- because a wave's tile is 16 rows wide and MT=8 keeps the
 * accumulators plus two dot chains inside the register budget at 256 threads.
 */

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include "r3d_args.h"     /* rad_abi.h + rad_plugin.h + r3d_opt/r3d_has/r3d_geti_or/R3D_NO */
#include "r3d_codecs.h"   /* f16x2_pack, dot2_f16x2, dot4_f16x4 */

#include <cstdint>

namespace {

constexpr int RDH_WAVE  = 32;                  /* wave32, gfx11 */
constexpr int RDH_NTILE = 16;                  /* output rows per weight tile (w2_slot's r) */
constexpr int RDH_GROUP = 128;                 /* one (scale, zero) pair per 128 K */
constexpr int RDH_BLOCK = 256;                 /* 8 waves = 8 tiles per block */
constexpr int RDH_WPB   = RDH_BLOCK / RDH_WAVE;

constexpr uint32_t RDH_DT_W2 = RAD_DT_PLUGIN_BASE + 4;  /* r4d.w2a8.frag.g128 codes */
constexpr uint32_t RDH_DT_SZ = RAD_DT_PLUGIN_BASE + 1;  /* (f16 scale, f16 zero) dwords */

/* Byte b of the lane's uint4: dword b>>2, byte b&3 within it. (The first cut selected the
 * dword by the nested (b&4)/(b&2) test, which mis-mapped b=4..7 to w.z and b=8..11 to w.x --
 * the hot-activation probe's four corners (bytes 0 and 15) were both in the correct ranges,
 * so only the full random-A runs exposed it: half of every group's bytes paired with the
 * wrong k.) */
__device__ __forceinline__ uint32_t rdh_wbyte(const uint4& w, int b) {
    const uint32_t d  = (uint32_t)(b >> 2);
    const uint32_t dw = (d == 0) ? w.x : (d == 1) ? w.y : (d == 2) ? w.z : w.w;
    return (dw >> (8 * (b & 3))) & 0xffu;
}

/* Four 2-bit codes of one weight byte (bits 0-1 lowest) as two biased f16x2 pairs:
 * lo = (c0, c1), hi = (c2, c3), each code widened to f16 as (128 + c). The f16 bits of
 * 128 + c are 0x5800 + 8c for 0 <= c < 4 (exponent field 22 = 7+15, mantissa 8c, no carry),
 * so the pair is 0x58005800 plus two shifts and two adds -- the m16 row's trick, which keeps
 * every product exact in f16 and the dot exact on v_fdot2_f32_f16's guard bits. */
__device__ __forceinline__ void rdh_u2x4_biased(uint32_t w, uint32_t& lo, uint32_t& hi) {
    lo = 0x58005800u + ((w & 3u) << 3) + (((w >> 2) & 3u) << 19);
    hi = 0x58005800u + (((w >> 4) & 3u) << 3) + (((w >> 6) & 3u) << 19);
}

template <int MT>
__global__ void __launch_bounds__(RDH_BLOCK)
rdh_gemv_w2a8_kernel(const int8_t* __restrict__ A, int64_t a_pitch, const float* __restrict__ As,
                     const uint32_t* __restrict__ Wq, const uint32_t* __restrict__ Ws,
                     __hip_bfloat16* __restrict__ C, int64_t y_pitch,
                     int row0, int Mrows, int N, int NG) {
    extern __shared__ unsigned char smem_raw[];
    uint2* sAp  = reinterpret_cast<uint2*>(smem_raw);
    float* sSum = reinterpret_cast<float*>(smem_raw + (size_t)MT * NG * 32 * sizeof(uint2));
    float* sSa  = sSum + MT * NG;

    const int tid    = (int)threadIdx.x;
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int ntiles = N / RDH_NTILE;
    const int g      = (int)blockIdx.x * RDH_WPB + wave;

    /* ---- stage the activations, once per block -------------------------------------------
     * sAp pairs every weight byte's four codes with the four activation values they multiply
     * (base = gk*128 + 32*(b>>2) + 4*lh + (b&3), offsets +{0,8,16,24}). Rows past Mrows clamp
     * to the last; their accumulators are guarded at the store, so a clamped row only costs
     * duplicate loads. sSum[i*NG + gk] is the row's group sum (the zero's correction term),
     * sSa[i] the row's activation scale. */
    const int nq = MT * NG * 32;
    for (int q = tid; q < nq; q += RDH_BLOCK) {
        const int lh = q & 1;
        const int b  = (q >> 1) & 15;
        const int gk = (q >> 5) % NG;
        int i = q / (32 * NG);
        if (i >= Mrows) i = Mrows - 1;
        const int base = gk * RDH_GROUP + 32 * (b >> 2) + 4 * lh + (b & 3);
        const int8_t* Ap = A + (int64_t)(row0 + i) * a_pitch;
        sAp[q] = make_uint2(f16x2_pack((float)Ap[base], (float)Ap[base + 8]),
                            f16x2_pack((float)Ap[base + 16], (float)Ap[base + 24]));
    }
    for (int q = tid; q < MT * NG; q += RDH_BLOCK) {
        const int gk = q % NG;
        int i = q / NG;
        if (i >= Mrows) i = Mrows - 1;
        const int8_t* Ap = A + (int64_t)(row0 + i) * a_pitch + gk * RDH_GROUP;
        int s = 0;
#pragma unroll
        for (int k = 0; k < RDH_GROUP; ++k) s += Ap[k];
        sSum[q] = (float)s;
    }
    if (tid < MT) {
        int i = tid;
        if (i >= Mrows) i = Mrows - 1;
        sSa[tid] = As[row0 + i];
    }
    __syncthreads();

    if (g >= ntiles) return;

    const int lh = lane >> 4;
    const int r  = lane & 15;
    float acc[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i) acc[i] = 0.f;

    for (int gk = 0; gk < NG; ++gk) {
        /* The lane's 16 bytes: the four words ((g*NG + gk)*32 + lh*16 + r)*4 + {0..3} are
         * contiguous, one uint4 load; the warp's 32 lanes cover 512 contiguous bytes. */
        const uint4 W = *reinterpret_cast<const uint4*>(
            Wq + ((size_t)(g * NG + gk) * RDH_WAVE + lh * 16 + r) * 4);
        const uint32_t szd  = Ws[(size_t)(g * NG + gk) * RDH_NTILE + r];
        const float sc     = f16_to_f32((uint16_t)(szd & 0xffffu));
        const float zero   = -f16_to_f32((uint16_t)(szd >> 16)) - 1024.0f;
        const float bias   = (float)RDH_GROUP + zero;   /* 128 + zero, an exact integer <= 259 */
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            float p0 = 0.f, p1 = 0.f;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                uint32_t lo, hi;
                rdh_u2x4_biased(rdh_wbyte(W, b), lo, hi);
                const uint2 aq = sAp[((size_t)(i * NG + gk) * 32) + b * 2 + lh];
                p0 = dot4_f16x4(aq.x, aq.y, lo, hi, p0);
            }
#pragma unroll
            for (int b = 8; b < 16; ++b) {
                uint32_t lo, hi;
                rdh_u2x4_biased(rdh_wbyte(W, b), lo, hi);
                const uint2 aq = sAp[((size_t)(i * NG + gk) * 32) + b * 2 + lh];
                p1 = dot4_f16x4(aq.x, aq.y, lo, hi, p1);
            }
            /* Fold the two half-lanes of one output row: lanes (lh, r) and (lh^1, r) differ
             * only in bit 4, so one xor shuffle folds the group. p0/p1 each carry 8 bytes x
             * 4 codes x 127 x 131 < 2^21; their sums stay exact in f32. */
            const float f0 = p0 + __shfl_xor_sync(~0ull, p0, 16);
            const float f1 = p1 + __shfl_xor_sync(~0ull, p1, 16);
            if (lh == 0)
                acc[i] = fmaf((f0 + f1) - bias * sSum[i * NG + gk], sc, acc[i]);
        }
    }

#pragma unroll
    for (int i = 0; i < MT; ++i) {
        if (lh == 0 && i < Mrows) {
            const int n = g * RDH_NTILE + r;
            C[(int64_t)(row0 + i) * y_pitch + n] = (__hip_bfloat16)(acc[i] * sSa[i]);
        }
    }
}

}  /* namespace */

/* The row's launch shim: geometry off the bound tensors (the engine binds the step's shape,
 * not the band's), refusals mirroring the tile arm's gemm_ops so the two arms accept exactly
 * the same calls, and the M dispatch -- one launch for M <= 8, two for the declared worst case
 * M = 9. */
extern "C" int rdh_rad_gemv_w2a8(const RadArgs* a, RadStream s) {
    const RadTensor *A = r3d_opt(a, 0), *As = r3d_opt(a, 1), *B = r3d_opt(a, 2),
                   *Bs = r3d_opt(a, 3), *Y = r3d_opt(a, 4);
    if (!r3d_has(A) || !r3d_has(As) || !r3d_has(B) || !r3d_has(Bs) || !r3d_has(Y))
        return R3D_NO(RAD_E_INVAL);
    if (A->rank != 2 || Y->rank != 2 || B->rank != 2 || Bs->rank != 2 || As->rank != 1)
        return R3D_NO(RAD_E_SHAPE);
    if (A->dtype != RAD_I8 || As->dtype != RAD_F32 || Y->dtype != RAD_BF16)
        return R3D_NO(RAD_E_DTYPE);
    if (B->dtype != RDH_DT_W2 || Bs->dtype != RDH_DT_SZ)
        return R3D_NO(RAD_E_DTYPE);
    const long long M = A->shape[0], K = A->shape[1], N = Y->shape[1];
    if (Y->shape[0] != M || As->shape[0] != M) return R3D_NO(RAD_E_SHAPE);
    if (B->shape[0] != N || B->shape[1] != K) return R3D_NO(RAD_E_SHAPE);
    if (M < 1 || M > 9 || N % RDH_NTILE || K % RDH_GROUP) return R3D_NO(RAD_E_SHAPE);
    if (Bs->shape[0] * Bs->shape[1] != N * (K / RDH_GROUP)) return R3D_NO(RAD_E_SHAPE);
    if (r3d_geti_or(a, "group", RDH_GROUP) != RDH_GROUP) return R3D_NO(RAD_E_DTYPE);
    const long long a_pitch = r3d_row_pitch(A), y_pitch = r3d_row_pitch(Y);
    if (a_pitch < 0 || y_pitch < 0) return R3D_NO(RAD_E_STRIDE);
    if (!r3d_aligned(B->data, 16)) return R3D_NO(RAD_E_ALIGN);

    const int NG     = (int)(K / RDH_GROUP);
    const int ntiles = (int)(N / RDH_NTILE);
    const int grid   = (ntiles + RDH_WPB - 1) / RDH_WPB;
    hipStream_t st   = (hipStream_t)s;
    const int8_t*  A8  = (const int8_t*)A->data;
    const float*   Asf = (const float*)As->data;
    const uint32_t* Wq = (const uint32_t*)B->data;
    const uint32_t* Ws = (const uint32_t*)Bs->data;
    __hip_bfloat16* Yb = (__hip_bfloat16*)Y->data;

#define RDH_SMEM(MT) ((size_t)(MT) * NG * 32 * sizeof(uint2) + (size_t)(MT) * NG * sizeof(float) \
                      + (size_t)(MT) * sizeof(float))
    switch (M) {
    case 1:
        rdh_gemv_w2a8_kernel<1><<<grid, RDH_BLOCK, RDH_SMEM(1), st>>>(
            A8, a_pitch, Asf, Wq, Ws, Yb, y_pitch, 0, 1, N, NG);
        break;
    case 2:
        rdh_gemv_w2a8_kernel<2><<<grid, RDH_BLOCK, RDH_SMEM(2), st>>>(
            A8, a_pitch, Asf, Wq, Ws, Yb, y_pitch, 0, 2, N, NG);
        break;
    case 3: case 4:
        rdh_gemv_w2a8_kernel<4><<<grid, RDH_BLOCK, RDH_SMEM(4), st>>>(
            A8, a_pitch, Asf, Wq, Ws, Yb, y_pitch, 0, (int)M, N, NG);
        break;
    case 5: case 6: case 7: case 8:
        rdh_gemv_w2a8_kernel<8><<<grid, RDH_BLOCK, RDH_SMEM(8), st>>>(
            A8, a_pitch, Asf, Wq, Ws, Yb, y_pitch, 0, (int)M, N, NG);
        break;
    case 9:
        rdh_gemv_w2a8_kernel<8><<<grid, RDH_BLOCK, RDH_SMEM(8), st>>>(
            A8, a_pitch, Asf, Wq, Ws, Yb, y_pitch, 0, 8, N, NG);
        rdh_gemv_w2a8_kernel<1><<<grid, RDH_BLOCK, RDH_SMEM(1), st>>>(
            A8, a_pitch, Asf, Wq, Ws, Yb, y_pitch, 8, 1, N, NG);
        break;
    default:
        return R3D_NO(RAD_E_SHAPE);
    }
#undef RDH_SMEM
    return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}
