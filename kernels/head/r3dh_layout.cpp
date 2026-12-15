/* r3dh_layout.cpp -- the head slice's weight layout / relayout / unrelayout hooks.
 *
 * The shared host implementation lives in source/kernelcommon/rad_gpu_layout.h; this TU is that
 * header instantiated with this slice's prefix, exactly as source/libhalo/halo_layout.cpp
 * instantiates it for libhalo. The prefix is what makes the two instantiations agree on the
 * STORED BYTES: same tags (r4d.w2a8.frag.g128, r4d.w2a8.sz.g128), same plugin-private dtypes,
 * same element order -- so this slice's GEMV row and libhalo's WMMA tile row read identical
 * weight bytes out of one materialisation, which is the controlled comparison the README
 * reports. (The tags carry the r4d. spelling because rad_gpu_layout.h hardcodes the tag
 * strings; only the C symbol names take this prefix.)
 *
 * The constants below are the layout's compile-time names, restated because this is host code
 * built without ROCm and cannot include the slice's plugin header for them. They mirror
 * source/libhalo/halo_args.h's block value for value. The bare kW4x and kW5x tables are
 * referenced UNPREFIXED by rad_gpu_layout.h's MoE paths and must exist under those names even
 * though this slice never serves them; the SYMed ones expand to RDH_* via RAD_LAYOUT_SYM.
 */
#include "r3dh_plugin.h"
#include "rad_gpu_enc.h"

/* The encoding-check namespace the header's RAD_LAYOUT_FN(enc)::affine / ::selects reach
 * through: rad_gpu_enc's free functions, visible as rdh_enc::*. */
namespace rdh_enc { using namespace rad_gpu_enc; }

/* rad_gpu_layout.h reads its parameters through <pfx>_pgeti_or / <pfx>_pgets; the vendored
 * r3d_args.h defines the same two under the r3d_ prefix (rad_param_geti/gets with a default),
 * so alias them instead of restating bodies. */
static inline long long rdh_pgeti_or(const RadParam* p, int n_p, const char* k, long long dflt) {
    return r3d_pgeti_or(p, n_p, k, dflt);
}
static inline const char* rdh_pgets(const RadParam* p, int n_p, const char* k) {
    return r3d_pgets(p, n_p, k);
}

/* The shared header's moe_fp8/moe_i8 wrappers delegate to the FP8/I8 row-major layouts, which
 * live in kernelcommon/rad_gpu_fp8_layout.h -- a second instantiation libhalo builds in its own
 * TU (halo_fp8_layout.cpp) together with libhalo's frag/lm/hc headers. This slice serves w2a8
 * only: no row hands those wrappers a call, but the wrappers are extern "C" and emitted, so the
 * two symbols must exist. Refusals, not restatements -- if a row here ever needs the fp8 or
 * i8 row-major layout, instantiate rad_gpu_fp8_layout.h with this prefix instead. */
extern "C" int rdh_rad_layout_fp8_rowmajor(const RadParam*, int, int, const RadEncoding*,
                                           const int*, const RadTensor*, int, RadLayout*) {
    return RAD_E_UNSUPPORTED;
}
extern "C" int rdh_rad_layout_i8_rowmajor(const RadParam*, int, int, const RadEncoding*,
                                          const int*, const RadTensor*, int, RadLayout*) {
    return RAD_E_UNSUPPORTED;
}

#define RAD_LAYOUT_PFX    rdh
#define RAD_LAYOUT_UPFX   RDH
#define RAD_LAYOUT_IS_R4D 0

enum {
    RDH_W4_GROUP = 128,   /* K per (scale, zero) dword                            */
    RDH_W4_KPB   = 64,    /* K per packed 4-bit block: 4 k steps, 16 B per lane   */
    RDH_W8_GROUP = 128,   /* the w8a8 group                                       */
    RDH_W8_KPB   = 32,    /* K per packed 8-bit block: 2 k steps, 16 B per lane   */
    RDH_W2_GROUP = 128,   /* the w2a8 head's group: one scale+zero pair per 128 K */
    RDH_MXFP4_GROUP = 32, /* K per E8M0 exponent, fixed by the OCP MX format      */
    RDH_WAVE     = 32,    /* wave32, gfx11                                        */
    RDH_NTILE    = 16     /* output rows per packed fragment tile                 */
};

/* Plugin-private dtypes -- the same ladder libhalo's row uses. The core never interprets these:
 * rad_types.h reserves everything at or above RAD_DT_PLUGIN_BASE, and the layout hook sizes
 * them. The row table and the launch shim compare operand dtypes against RDH_DT_W2_FRAG /
 * RDH_DT_W4_SZ. */
enum {
    RDH_DT_W4_FRAG    = RAD_DT_PLUGIN_BASE + 0,  /* 4-bit codes in fragment order           */
    RDH_DT_W4_SZ      = RAD_DT_PLUGIN_BASE + 1,  /* (f16 scale, f16 -(1024+zero)) dwords    */
    RDH_DT_W8_FRAG    = RAD_DT_PLUGIN_BASE + 2,
    RDH_DT_W8_S       = RAD_DT_PLUGIN_BASE + 3,
    RDH_DT_W2_FRAG    = RAD_DT_PLUGIN_BASE + 4,  /* the head's 2-bit codes, fragment order  */
    RDH_DT_MXFP4_FRAG = RAD_DT_PLUGIN_BASE + 5,
    RDH_DT_E8M0       = RAD_DT_PLUGIN_BASE + 6,
    RDH_DT_MOEW4      = RAD_DT_PLUGIN_BASE + 7,
    RDH_DT_MOEW5      = RAD_DT_PLUGIN_BASE + 8
};

/* The grouped MoE GEMM's code tables, referenced unprefixed by rad_gpu_layout.h. */
static constexpr uint32_t kW4IntPerm[4] = { 0x44403800u, 0x4E4C4A48u, 0xCACCCED0u, 0xB8C0C4C8u };
static constexpr uint32_t kW4nlPerm[4]  = { 0x504B4539u, 0x5B595653u, 0xD0CBC5B9u, 0xDBD9D6D3u };
static constexpr float kW4nlTable[16] = { 1.125f, 3.25f, 5.5f, 8.0f, 11.0f, 14.0f, 18.0f, 22.0f,
                                          -1.125f, -3.25f, -5.5f, -8.0f, -11.0f, -14.0f, -18.0f,
                                          -22.0f };
static constexpr uint32_t kW5nlMagPerm[4] = { 0x4B484235u, 0x5453514Fu, 0x5A595856u, 0x5F5D5C5Bu };
static constexpr float kW5nlTable[32] = {
    0.8125f, 2.5f, 4.0f, 5.5f, 7.5f, 9.0f, 11.0f, 12.0f,
    14.0f, 16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 30.0f,
    -0.8125f, -2.5f, -4.0f, -5.5f, -7.5f, -9.0f, -11.0f, -12.0f,
    -14.0f, -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -30.0f };
static constexpr float kW4G64Scale = 0x1p-13f;

#include "rad_gpu_layout.h"
