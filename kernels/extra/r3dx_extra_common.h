/* r3dx_extra_common.h -- the shared device helpers of kernels/extra/'s fused units.
 *
 * Everything here is a port of the libr4d equivalent (source/libr4d/r4d_common.h, r4d_fwht.h,
 * r4d_q8.h, r4d_dflash_conv_fused.hip, r4d_fused_quant.hip) onto libr3dx's own primitives:
 * r3dx_common.h's wave_sum / wave_max / block_sum / r3dx_xor_lane and r3dx_codecs.h's codecs.
 * Two units include it (r3dx_dflash_conv.hip, r3dx_gate_quant.hip), so every symbol lives in an
 * anonymous namespace: internal linkage per translation unit, no ODR contact, no new exports.
 *
 * Device-only: the launchers and shims that use these live in .hip units; nothing here is called
 * from pure host code (the selftest's host references re-derive the arithmetic instead).
 */
#ifndef R3DX_EXTRA_COMMON_H
#define R3DX_EXTRA_COMMON_H

#if !defined(__HIPCC__)
#error "r3dx_extra_common.h is device-only (the __device__ helpers below need HIP)"
#endif

#include "r3dx_common.h"   /* kWave, r3dx_xor_lane, wave_sum, wave_max, block_sum<NTHREADS> */
#include "r3dx_codecs.h"   /* bf16_to_f32, f32_to_bf16, f32_to_e4m3 (R3DX_HD: host mirrors too) */

#include <cmath>
#include <cstdint>

namespace {

/* ================================================================== constants
 *
 * Same names and values as the libr4d originals (r4d_fused_quant.hip's kWave/kGroup,
 * r4d_dflash_conv_fused.hip's kQThr/kQWaves/kHadGrp, r4d_common.h's kR4dSumLanes /
 * kR4dCliffWaves / kR4dCliffWindow). */

/* The activation quantiser's group: the width a scale covers along n. r3dx_args.h's
 * R3DX_ACT_GROUP is the row-table's name for it; the kernels use this. */
constexpr uint32_t kGroup     = 128;
/* IQ8R's group: one scale per 256 columns, the rotation itself still 128 wide. */
constexpr uint32_t kGroupWide = 256;

/* The partition a row's sum of squares is folded over, whatever the workgroup width: lane
 * v < kSumLanes adds columns v, v + kSumLanes, ... in order, the lanes past it add nothing, and
 * block_sum adds the wave sums from the first. Folding over the width instead would round a row's
 * norm by how many rows its launch carries (act_threads widens the workgroup at small M). */
constexpr uint32_t kSumLanes = 256;

/* The full-card cliff of the R9700 (64 CUs x 2 SIMDs x 16 = 2048 wave slots): a launch whose
 * wavefront count falls in the last kCliffWindow before a multiple of kCliffWaves runs about five
 * times slower than the same work one workgroup wider. r3dx_cliff_rows() steps past it. Both
 * numbers are that card's and apply on every target; on a smaller part a padded launch costs one
 * idle row and gives the same bytes. */
constexpr uint32_t kCliffWaves  = 2048;
constexpr uint32_t kCliffWindow = 32;

/* The quantising kernels: one workgroup of kQThr threads (kQWaves waves), one wave per 128-column
 * scale group, each lane owning four consecutive columns. */
constexpr uint32_t kQThr   = 256;
constexpr uint32_t kQWaves = kQThr / kWave;
/* The Hadamard rotation's width: wave-local, 128 columns, VPL = 4 values a lane. */
constexpr uint32_t kHadGrp = 128;

/* ================================================================== bf16 short names
 *
 * r4d_fused_quant.hip's bf2f / f2bf, on r3dx_codecs.h's verified mirrors of rad_plugin.h. */

__device__ __forceinline__ float bf2f(uint16_t h) { return bf16_to_f32(h); }

/* Round-to-nearest-even, as every bf16 store in this library rounds. */
__device__ __forceinline__ uint16_t f2bf(float f) { return f32_to_bf16(f); }

/* ================================================================== launch geometry
 *
 * r4d_common.h's r4d_act_threads / r4d_cliff_rows, verbatim arithmetic. */

/* Workgroup width for the activation-path kernels: one workgroup per row, so at decode batch
 * sizes the grid is a few tens of workgroups on a 64-CU part and latency bound; widening the
 * workgroup is the only knob that adds parallelism. It reverses once the grid alone fills the
 * machine (the 1024-thread residency cliff just past M=32; the 512-vs-256 crossover depends on K
 * because the K floats of LDS a row needs cap how many workgroups a CU holds). */
__host__ __device__ __forceinline__ int r3dx_act_threads(int M, int K) {
    if (M <= 32) return 1024;
    const int lim = K >= 8192 ? (1 << 24) : (K >= 4096 ? 120 : 72);
    return M <= lim ? 512 : 256;
}

/* The row count to launch for a grid of `rows` x `per_row` workgroups of `waves` wavefronts each:
 * `rows` where that is clear of the cliff window, else the first count past it. The kernel returns
 * at once in a row at or past `rows`, so the result is unchanged. */
__host__ __device__ __forceinline__ uint32_t r3dx_cliff_rows(uint32_t rows, uint32_t per_row,
                                                             uint32_t waves) {
    if ((uint64_t)per_row * waves % kCliffWaves == 0) return rows;
    uint32_t r = rows;
    for (int i = 0; i < 64; ++i, ++r) {
        const uint64_t w = (uint64_t)r * per_row * waves % kCliffWaves;
        if (w != 0 && w <= kCliffWaves - kCliffWindow) return r;
    }
    return rows;
}

/* A row's sum of squares in kSumLanes' partition (r4d_lanes_sumsq over a bf16 row): lane
 * v < kSumLanes adds f(row[v])^2, f(row[v+256])^2, ... in column order; the lanes past it return 0.
 * The reads go out eight at a time before their adds (one at a time, a row the block has just
 * written and now reads back costs a memory latency); the adds keep their order, so the bits are
 * the one-at-a-time loop's. */
__device__ __forceinline__ float r3dx_lanes_sumsq_bf16(const uint16_t* row, uint32_t n) {
    float ss = 0.0f;
    if (threadIdx.x >= kSumLanes) return ss;
    uint32_t i = threadIdx.x;
    for (; i + 7 * kSumLanes < n; i += 8 * kSumLanes) {
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = bf2f(row[i + k * kSumLanes]);
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
    }
    for (; i < n; i += kSumLanes) { const float v = bf2f(row[i]); ss += v * v; }
    return ss;
}

/* ================================================================== the 128-wide rotation
 *
 * r4d_fwht.h's wave-local FWHT: one wave holds a 128-wide block, VPL = 4 contiguous values per
 * lane, in-lane stages then five DPP/permlanex16 cross-lane stages -- no LDS, no barrier.
 * Unnormalised: the caller folds 1/sqrt(HAD) into whatever scale it already applies (the
 * quantiser's amax scale, here). */

/* `hi ? (o - v) : (v + o)` written as `o + (hi ? -v : v)`, the sign flip one XOR against a
 * stage-uniform mask, so there is no per-element select. Bit-identical: negation is exact. */
template <int VPL, int MASK>
__device__ __forceinline__ void r3dx_fwht_xstage(float* v, int lane) {
    const unsigned int sm = (lane & MASK) ? 0x80000000u : 0u;
#pragma unroll
    for (int j = 0; j < VPL; j++) {
        const float o = r3dx_xor_lane<MASK>(v[j]);
        v[j] = __int_as_float(__float_as_int(v[j]) ^ sm) + o;
    }
}

/* In-register FWHT of a HAD-wide block held VPL = HAD/32 values per lane, lane-major. */
template <int HAD>
__device__ __forceinline__ void r3dx_fwht_wave(float* v, int lane) {
    constexpr int VPL = HAD / 32;
    /* in-lane stages: stride 1 .. VPL/2, entirely within this lane's registers */
#pragma unroll
    for (int h = 1; h < VPL; h <<= 1) {
#pragma unroll
        for (int j = 0; j < VPL; j++) {
            if ((j & h) == 0) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    /* cross-lane stages: stride VPL*mask for mask = 1, 2, 4, 8, 16 */
    r3dx_fwht_xstage<VPL, 1>(v, lane);
    r3dx_fwht_xstage<VPL, 2>(v, lane);
    r3dx_fwht_xstage<VPL, 4>(v, lane);
    r3dx_fwht_xstage<VPL, 8>(v, lane);
    r3dx_fwht_xstage<VPL, 16>(v, lane);
}

/* ================================================================== the 8-bit codes
 *
 * r4d_q8.h's q8_top / q8_pack4. One scale per (row, 128 columns); only the largest code and the
 * conversion differ between E4M3 and int8.
 *
 * The E4M3 path goes through r3dx_codecs.h's SCALAR encoder (f32_to_e4m3), which the codec phase
 * of the selftest proves bit-identical to rad_plugin's rad_f32_to_fp8e4m3 over every encoder value
 * -- NOT through __builtin_amdgcn_cvt_pk_fp8_f32, which libr3d's notes flag as absent-or-software
 * on gfx11. The clamp is required either way: an out-of-range input must saturate, and
 * `amax * (1/scale)` can land an ulp above the top code. */

template <bool I8>
__device__ __forceinline__ constexpr float q8_top() {
    return I8 ? 127.0f : 448.0f;
}

/* Four values times `inv` (the reciprocal of the scale), as four codes in one dword, value 0 in
 * the low byte. Int8 rounds to nearest even into -127..127; E4M3 converts each saturated value. */
template <bool I8>
__device__ __forceinline__ uint32_t q8_pack4(float a, float b, float c, float d, float inv) {
    if constexpr (I8) {
        const int ia = (int)rintf(fminf(fmaxf(a * inv, -127.0f), 127.0f));
        const int ib = (int)rintf(fminf(fmaxf(b * inv, -127.0f), 127.0f));
        const int ic = (int)rintf(fminf(fmaxf(c * inv, -127.0f), 127.0f));
        const int id = (int)rintf(fminf(fmaxf(d * inv, -127.0f), 127.0f));
        return ((uint32_t)ia & 0xFFu) | (((uint32_t)ib & 0xFFu) << 8) |
               (((uint32_t)ic & 0xFFu) << 16) | (((uint32_t)id & 0xFFu) << 24);
    } else {
        const uint32_t ea = f32_to_e4m3(fminf(fmaxf(a * inv, -448.0f), 448.0f));
        const uint32_t eb = f32_to_e4m3(fminf(fmaxf(b * inv, -448.0f), 448.0f));
        const uint32_t ec = f32_to_e4m3(fminf(fmaxf(c * inv, -448.0f), 448.0f));
        const uint32_t ed = f32_to_e4m3(fminf(fmaxf(d * inv, -448.0f), 448.0f));
        return ea | (eb << 8) | (ec << 16) | (ed << 24);
    }
}

/* Quantise one 128-column group from the four values a lane owns (r4d_fused_quant.hip's
 * quant_group). A ragged last group is written zero-padded, as in r4d_quant_act_fp8; the caller
 * owns `n` rounded up to 4 bytes of `q`. */
template <bool I8 = false>
__device__ __forceinline__ void quant_group(const float v[4], float* __restrict__ s,
                                            uint8_t* __restrict__ q, size_t s_at, uint32_t c0,
                                            uint32_t n, uint32_t lane) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    if (lane == 0) s[s_at] = sc;
    const float inv = 1.0f / sc;
    const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
    if (c0 < n) *(uint32_t*)(q + c0) = pk;
}

/* One scale group of SUB 128-column blocks (SUB 2: IQ8R's 256-wide group, int8 only): `v[h]` are
 * the lane's four values of block h, already rotated where the form rotates (the rotation stays 128
 * wide). One amax over the whole group, one scale, then each block's codes at its own `c0[h]`. */
template <bool I8, uint32_t SUB>
__device__ __forceinline__ void quant_groups(const float (&v)[SUB][4], float* __restrict__ s,
                                             uint8_t* __restrict__ q, size_t s_at,
                                             const uint32_t (&c0)[SUB], uint32_t n, uint32_t lane) {
    static_assert(SUB == 1 || (SUB == 2 && I8), "a 256 group is the int8 quantiser's");
    if constexpr (SUB == 1) {
        quant_group<I8>(v[0], s, q, s_at, c0[0], n, lane);
    } else {
        float m = 0.0f;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h)
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v[h][0]), fabsf(v[h][1])),
                               fmaxf(fabsf(v[h][2]), fabsf(v[h][3]))));
        m = wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
        if (lane == 0) s[s_at] = sc;
        const float inv = 1.0f / sc;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h) {
            const uint32_t pk = q8_pack4<I8>(v[h][0], v[h][1], v[h][2], v[h][3], inv);
            if (c0[h] < n) *(uint32_t*)(q + c0[h]) = pk;
        }
    }
}

/* ================================================================== dflash helpers */

/* Load 4 contiguous bf16 elements from an 8-byte aligned pointer into four floats (one uint2). */
__device__ __forceinline__ void load4_bf16(const uint16_t* p, float (&dst)[4]) {
    const uint2 v = *(const uint2*)p;
    dst[0] = __uint_as_float((v.x & 0xFFFFu) << 16);
    dst[1] = __uint_as_float(v.x & 0xFFFF0000u);
    dst[2] = __uint_as_float((v.y & 0xFFFFu) << 16);
    dst[3] = __uint_as_float(v.y & 0xFFFF0000u);
}

}  /* namespace */

#endif  /* R3DX_EXTRA_COMMON_H */
