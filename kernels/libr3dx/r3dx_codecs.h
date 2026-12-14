/* r3dx_codecs.h -- the numeric codecs, vendored from libr3d's r3d_codecs.h (bit-identical restatements
 * of rad_plugin.h's host functions so a __global__ can call them; r3dx_selftest.cpp proves the match).
 *
 * The contract, from ref_common.h and rad_plugin.h: f32 accumulation, IEEE round-to-nearest-ties-to-
 * even narrowing, no fused multiply-add, no reassociation, subnormals kept. Widening is exact.
 * `-ffp-contract=off` is a correctness flag; rad_hipify puts it on every HIP source.
 */
#ifndef R3DX_CODECS_H
#define R3DX_CODECS_H

#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define R3DX_HD __device__ __host__ __forceinline__
#else
#define R3DX_HD inline
#endif

R3DX_HD uint32_t bits_of(float f) {
#if defined(__HIPCC__)
    return __builtin_bit_cast(uint32_t, f);
#else
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return u;
#endif
}

R3DX_HD float float_of(uint32_t u) {
#if defined(__HIPCC__)
    return __builtin_bit_cast(float, u);
#else
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
#endif
}

/* ================================================================== bf16 */

R3DX_HD float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    return float_of(u);
}

R3DX_HD uint16_t f32_to_bf16(float f) {
    const uint32_t u = bits_of(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

R3DX_HD uint32_t bf16_hi_rne(float f) {
    const uint32_t u = bits_of(f);
    return u + 0x7fffu + ((u >> 16) & 1u);
}

R3DX_HD uint32_t bf16_pack_hi(uint32_t lo, uint32_t hi) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(hi, lo, 0x07060302u);
#else
    return ((lo >> 16) & 0xffffu) | (hi & 0xffff0000u);
#endif
}

R3DX_HD uint32_t bf16x2_rne(float lo, float hi) {
    return bf16_pack_hi(bf16_hi_rne(lo), bf16_hi_rne(hi));
}

R3DX_HD float bf16w_lo(uint32_t w) { return float_of(w << 16); }
R3DX_HD float bf16w_hi(uint32_t w) { return float_of(w & 0xffff0000u); }

/* ================================================================== f16 */

R3DX_HD float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31;
    const uint32_t e = (uint32_t)(h >> 10) & 0x1fu;
    uint32_t m = (uint32_t)h & 0x3ffu;
    uint32_t u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 0x400u)) { m <<= 1; ++sh; }
            m &= 0x3ffu;
            u = s | ((uint32_t)(127 - 15 - sh + 1) << 23) | (m << 13);
        }
    } else if (e == 0x1fu) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e - 15u + 127u) << 23) | (m << 13);
    }
    return float_of(u);
}

R3DX_HD uint16_t f32_to_f16(float f) {
    const uint32_t u = bits_of(f);
    const uint32_t s = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7fffffffu;
    if (a >= 0x7f800000u)
        return (uint16_t)(s | 0x7c00u | (a > 0x7f800000u ? ((a >> 13) & 0x3ffu) | 0x200u : 0u));
    if (a >= 0x47800000u) return (uint16_t)(s | 0x7c00u);
    if (a <  0x33000000u) return (uint16_t)s;
    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -14) {
        const int sh = -14 - e + 13;
        m |= 0x800000u;
        const uint32_t lo = m & ((1u << sh) - 1u);
        uint32_t q = m >> sh;
        const uint32_t half = 1u << (sh - 1);
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return (uint16_t)(s | q);
    }
    uint32_t q = m >> 13;
    const uint32_t lo = m & 0x1fffu;
    uint32_t he = (uint32_t)(e + 15);
    if (lo > 0x1000u || (lo == 0x1000u && (q & 1u))) ++q;
    if (q == 0x400u) { q = 0; ++he; }
    if (he >= 0x1fu) return (uint16_t)(s | 0x7c00u);
    return (uint16_t)(s | (he << 10) | q);
}

R3DX_HD uint32_t f16x2_pack(float lo, float hi) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(lo, hi));
#else
    return (uint32_t)f32_to_f16(lo) | ((uint32_t)f32_to_f16(hi) << 16);
#endif
}

R3DX_HD uint32_t bf16x2_to_f16x2(uint32_t w) {
    return f16x2_pack(bf16w_lo(w), bf16w_hi(w));
}

/* ================================================================== fp8 e4m3 ("e4m3fn") */

R3DX_HD float e4m3_to_f32(uint8_t b) {
    const uint32_t s = (uint32_t)(b & 0x80u) << 24;
    const uint32_t mag = (uint32_t)b & 0x7fu;
    const uint32_t un = s | ((mag << 20) + (120u << 23));
    const uint32_t us = s | __builtin_bit_cast(uint32_t, (float)mag * 0x1p-9f);
    const uint32_t u = mag < 8u ? us : (mag == 0x7fu ? (s | 0x7fc00000u) : un);
    return float_of(u);
}

R3DX_HD uint8_t f32_to_e4m3(float f) {
    const uint32_t u = bits_of(f);
    const uint8_t s = (uint8_t)((u >> 24) & 0x80u);
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return (uint8_t)(s | 0x7fu);
    if (a >= 0x43e00000u) return (uint8_t)(s | 0x7eu);
    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -10) return s;
    if (e < -6) {
        const int sh = -6 - e + 20;
        m |= 0x800000u;
        const uint32_t lo = m & ((1u << sh) - 1u);
        uint32_t q = m >> sh;
        const uint32_t half = 1u << (sh - 1);
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return (uint8_t)(s | q);
    }
    uint32_t q = m >> 20;
    const uint32_t lo = m & 0xfffffu;
    int ee = e + 7;
    if (lo > 0x80000u || (lo == 0x80000u && (q & 1u))) ++q;
    if (q == 0x8u) { q = 0; ++ee; }
    if (ee > 15 || (ee == 15 && q >= 7u)) return (uint8_t)(s | 0x7eu);
    return (uint8_t)(s | ((uint32_t)ee << 3) | q);
}

R3DX_HD uint32_t e4m3x2_pack(float lo, float hi) {
    return (uint32_t)f32_to_e4m3(lo) | ((uint32_t)f32_to_e4m3(hi) << 8);
}

R3DX_HD uint32_t e4m3x2_to_f16x2(uint32_t w) {
    return f16x2_pack(e4m3_to_f32((uint8_t)(w & 0xffu)), e4m3_to_f32((uint8_t)(w >> 8)));
}

/* ================================================================== int8 */

R3DX_HD int8_t f32_to_i8_rtne(float f) {
    if (!(f == f)) return 0;
    /* Saturate BEFORE the integer cast: |f| beyond ~127.5 clamps anyway, and a float cast to
     * int32 is UB once |f| >= 2^31 (rad_round_even_sat guards the same way at 2^23, and the
     * pre-clamps below reproduce its result exactly across the whole band, ties included:
     * 127.5 -> 127 by the tie rule then the clamp; -128.5 -> -128 likewise). */
    if (f >= 127.5f)  return 127;
    if (f <= -128.5f) return -128;
    const float fl = __builtin_floorf(f);
    const float frac = f - fl;
    int32_t q = (int32_t)fl;
    if (frac > 0.5f) ++q;
    else if (frac == 0.5f && (q & 1)) ++q;
    if (q > 127) q = 127;
    if (q < -128) q = -128;
    return (int8_t)q;
}

R3DX_HD uint32_t i8x2_pack(float lo, float hi) {
    return (uint32_t)(uint8_t)f32_to_i8_rtne(lo) | ((uint32_t)(uint8_t)f32_to_i8_rtne(hi) << 8);
}

R3DX_HD uint32_t i8x2_to_f16x2(uint32_t w) {
    return f16x2_pack((float)(int8_t)(uint8_t)(w & 0xffu), (float)(int8_t)(uint8_t)(w >> 8));
}

/* ================================================================== the dot product
 *
 * v_dot2acc_f32_f16 via __builtin_amdgcn_fdot2. Last argument always false (no bf16 dot2 on gfx11;
 * bf16 is widened with bf16x2_to_f16x2). The two products go into `acc` in the order written, so a
 * kernel walking k ascending follows libref's summand order.
 */
R3DX_HD float dot2_f16x2(uint32_t a, uint32_t b, float acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    typedef __fp16 v2h __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(v2h, a), __builtin_bit_cast(v2h, b), acc,
                                  false);
#else
    const uint32_t alo = a & 0xffffu, ahi = a >> 16;
    const uint32_t blo = b & 0xffffu, bhi = b >> 16;
    return acc + f16_to_f32((uint16_t)alo) * f16_to_f32((uint16_t)blo)
               + f16_to_f32((uint16_t)ahi) * f16_to_f32((uint16_t)bhi);
#endif
}

R3DX_HD float dot4_f16x4(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, float acc) {
    return dot2_f16x2(a1, b1, dot2_f16x2(a0, b0, acc));
}

#endif  /* R3DX_CODECS_H */
