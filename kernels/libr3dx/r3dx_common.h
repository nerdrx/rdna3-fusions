/* r3dx_common.h -- RDNA3 device primitives for libr3dx, vendored from libr3d's r3d_common.h and
 * r3d_codecs.h (the gfx11-neutral pieces only: kWave, the lane maths, block_sum, the codecs).
 *
 * Copy of the pieces a sibling's fused kernel needs, renamed r3dx_* where the name is private to
 * libr3d. Instruction availability on gfx11 (verified in libr3d's header comments):
 *
 *   v_dot2acc_f32_f16  yes (via __builtin_amdgcn_fdot2), the matrix work. No bf16 dot2: bf16 is
 *                      widened exactly with bf16x2_to_f16x2.
 *   v_wmma 16x16x16    yes (wrappers below), same rate as paired dot2.
 *   v_cvt_pkrtz_f16_f32, DPP16, v_permlanex16   yes.
 *   fp8 convert        no (software codecs); v_cvt_pk_bf16_f32 no (bf16 packs are software).
 *   global_load_tr_b128  NO -- RDNA4 only.
 *
 * Wave32 only: the guard below rejects a wave64 build, which would compute garbage.
 *
 * The codecs must match rad_plugin.h's bit for bit (libref is built from those), so r3dx_selftest
 * compares them over the whole fp8/bf16 code spaces and 2^20 random f32s.
 */
#ifndef R3DX_COMMON_H
#define R3DX_COMMON_H

#include "r3dx_codecs.h"

#include <hip/hip_runtime.h>
#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
#if __AMDGCN_WAVEFRONT_SIZE != 32
#error "libr3dx kernels are written for wave32, gfx11's default; a wave64 build computes garbage"
#endif
#endif

enum : int { kWave = 32 };

/* The occupancy a kernel is built for (libr3d's R3D_WAVES; gfx11 budget is 1024 VGPRs a SIMD). */
#define R3DX_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

__device__ __forceinline__ float ex2(float x) { return __builtin_amdgcn_exp2f(x); }
__device__ __forceinline__ float rcp(float x) { return __builtin_amdgcn_rcpf(x); }

/* ================================================================== one element, one register
 *
 * A 16-bit element of global memory, zero-extended into a whole register (global_load_u16). The
 * pointer must address global memory. gfx11 has no true 16-bit registers, so bf16 stays in whole
 * registers from load to store.
 */
typedef const uint16_t __attribute__((address_space(1))) *r3dx_gu16;
__device__ __forceinline__ uint32_t ldg_u16(const uint16_t* p) { return *(r3dx_gu16)p; }
__device__ __forceinline__ uint32_t ldg_u32(const uint32_t* p) {
    return *(const __attribute__((address_space(1))) uint32_t*)p;
}
__device__ __forceinline__ float ldg_f32(const float* p) {
    return *(const __attribute__((address_space(1))) float*)p;
}

/* ================================================================== lane maths
 *
 * DPP16's ROW_XMASK (control 0x160 | N) makes the partner read a modifier on the consuming VALU
 * op, and N = 16 crosses the two rows with v_permlanex16. Bit-identical to a __shfl_xor loop,
 * which is what libref's reductions run.
 */
template <int N>
__device__ __forceinline__ uint32_t r3dx_xor_lane_u32(uint32_t v) {
    static_assert(N >= 1 && N <= 16 && (N & (N - 1)) == 0, "a lane xor within the wave");
    if constexpr (N < 16)
        return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x160 | N, 0xf, 0xf, true);
    else
        return (uint32_t)__builtin_amdgcn_permlanex16((int)v, (int)v, 0x76543210u, 0xFEDCBA98u,
                                                      false, false);
}

template <int N>
__device__ __forceinline__ float r3dx_xor_lane(float v) {
    return __uint_as_float(r3dx_xor_lane_u32<N>(__float_as_uint(v)));
}

__device__ __forceinline__ float swap16(float x) { return r3dx_xor_lane<16>(x); }

template <int CTRL>
__device__ __forceinline__ float r3dx_dpp_xor_add(float v) {
    return v + __uint_as_float(__builtin_amdgcn_update_dpp(0, __float_as_uint(v), CTRL, 0xF, 0xF,
                                                           true));
}

__device__ __forceinline__ float wave_sum(float v) {
    v += swap16(v);                    /* xor 16 */
    v = r3dx_dpp_xor_add<0x168>(v);    /* xor  8 */
    v = r3dx_dpp_xor_add<0x164>(v);    /* xor  4 */
    v = r3dx_dpp_xor_add<0x162>(v);    /* xor  2 */
    v = r3dx_dpp_xor_add<0x161>(v);    /* xor  1 */
    return v;
}

__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, r3dx_xor_lane<16>(v));
    v = fmaxf(v, r3dx_xor_lane<8>(v));
    v = fmaxf(v, r3dx_xor_lane<4>(v));
    v = fmaxf(v, r3dx_xor_lane<2>(v));
    v = fmaxf(v, r3dx_xor_lane<1>(v));
    return v;
}

/* ================================================================== a block's sum
 *
 * Wave sum, one LDS round trip, then every thread adds the wave partials in wave order -- the
 * order part of the contract (waves cover consecutive elements, so wave order gives the same
 * bracketing at any thread count, bit-identical to libref's ascending-index sums). `lds` holds
 * NTHREADS/kWave floats.
 */
template <int NTHREADS>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    constexpr int NWAVES = NTHREADS / kWave;
    const uint32_t lane = threadIdx.x & (kWave - 1);
    const uint32_t w = threadIdx.x / kWave;
    v = wave_sum(v);
    if (lane == 0) lds[w] = v;
    __syncthreads();
    if constexpr (NWAVES == 1) return lds[0];
    float t = lds[0];
#pragma unroll
    for (int i = 1; i < NWAVES; ++i) t += lds[i];
    return t;
}

/* ================================================================== scheduling
 */
__device__ __forceinline__ void sched_barrier() { __builtin_amdgcn_sched_barrier(0); }
__device__ __forceinline__ void group_barrier() { __syncthreads(); }

/* ================================================================== WMMA wrappers
 *
 * gfx11's 16x16x16 wave-matrix builtins; w32 is the only width gfx11 exposes. Same rate as paired
 * dot2, so use them only where a fragment layout is already paid for.
 */
using v16half  = _Float16 [[clang::ext_vector_type(16)]];
using v16short = short    [[clang::ext_vector_type(16)]];
using v8float  = float    [[clang::ext_vector_type(8)]];
using v4int    = int      [[clang::ext_vector_type(4)]];
using v8int    = int      [[clang::ext_vector_type(8)]];

__device__ __forceinline__ v8float wmma_f16(const v16half& a, const v16half& b, const v8float& c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
__device__ __forceinline__ v8float wmma_bf16(const v16short& a, const v16short& b,
                                             const v8float& c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
__device__ __forceinline__ v8int wmma_i8(const v4int& a, const v4int& b, const v8int& c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, 0);
}

/* A gfx11 GPU's wave slots: 64 a CU (hipGetDevice reports CUs on gfx11). A one-wave row-per-block
 * kernel's row count past this is a performance cliff. Host only. */
static inline int wave_slot_count() {
    int dev = 0, cu = 0;
    (void)hipGetDevice(&dev);
    (void)hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, dev);
    return 64 * cu;
}

/* A workgroup gets 64 KiB of LDS, as on RDNA4; no opt-in needed for the full amount. */
enum : int { kLdsCap = 64 * 1024 };

#endif  /* R3DX_COMMON_H */
