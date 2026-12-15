/* r3dh_plugin.h -- the head slice's plugin contract: one shared priority and the row table's
 * export set, in the shape of kernels/moe/r3dx_plugin.h. Pure host C++: rad_abi.h, rad_types.h
 * and rad_plugin.h arrive through r3d_args.h, and nothing here needs HIP.
 *
 * The slice's subject is the MTP draft head's vocabulary projection -- gemm_nt_q with a w2a8
 * weight (N = 248320, K = 2048, one launch per decode step, ~143 MB of weight bytes per
 * launch). The live graph serves it with libhalo's WMMA tile row (gemm_nt_q_w2a8_halo,
 * priority 75); this slice adds the lane-parallel GEMV arm the family never had, and the
 * priority below is what lets the resolver pick it for that band.
 */
#ifndef R3DH_PLUGIN_H
#define R3DH_PLUGIN_H

#include "r3d_args.h"        /* rad_abi.h + rad_plugin.h + the r3d_* helpers, R3D_NO */
#include "rad_row_macros.h"  /* ROW_DEV / ROW_DEV_NOTUNE / C_* / NELEM */

/* One priority for the slice: rows rank within this plugin only. select.cpp's law is absolute
 * hierarchy first -- "stop at the first plugin with a match, before a lower plugin can outbid
 * it" -- then "highest declared priority wins; a tie goes to the row declared first". The
 * loader sorts a directory's .so files by filename, and "libr3ahead.so" sorts before
 * "libr3d.so", so this plugin is asked before libr3d ever is; 90, above libr3d's halo WMMA row
 * (75), is the within-plugin statement of the same intent -- and keeps this row above any
 * future libr3d row should the two ever share a plugin. */
#define RDH_PRIO_GEMV 90

/* The plugin's build target, as the loader's rad_plugin_info().build_target reports it. CMake
 * defines it from RAD_GPU_TARGETS; a bare syntax check does not, so fall back to the one card
 * this slice is written for rather than forcing every check to pass the define. */
#ifndef R3DH_BUILD_TARGET
#define R3DH_BUILD_TARGET "gfx1100"
#endif

extern "C" {
int      rad_kernel_schema_count(void);
const RadOpSchema* rad_kernel_schema_at(int i);
int      rad_kernel_count(void);
const RadKernelInfo* rad_kernel_at(int i);
int      rad_kernel_concurrent(int i);
int      rad_kernel_collective(int i);
int      rad_kernel_chain(int i);
const RadPluginInfo* rad_plugin_info(void);
int      rad_plugin_uses_generic(void);
int      rad_plugin_open(void);
}

#endif /* R3DH_PLUGIN_H */
