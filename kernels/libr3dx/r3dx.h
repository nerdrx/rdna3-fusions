/* r3dx.h -- libr3dx's entry points: the launcher prototypes behind the row table.
 *
 * The same two-layer contract as libr3d (source/libr3d/r3d.h):
 *
 *   The LAUNCHER (r3dx_<op>(...), declared here) takes pointers as longs, geometry as ints and a
 *   stream as a long. It checks what a `__global__` cannot (nulls, non-positive extents, a pitch
 *   that does not describe the operand), computes the grid and issues one kernel on the given
 *   stream. Returns 0 or a negative code: -1 a null pointer, -2 a bad extent, -3 a bad pitch,
 *   -4 the HIP launch failed. It allocates nothing and synchronises on nothing.
 *
 *   The SHIM (r3dx_rad_<op>(const RadArgs*, RadStream), defined in the .hip unit beside its
 *   launcher) is the RadLaunchFn the row table names. It reads operands with r3dx_args.h, takes
 *   the dtype from the TENSOR (not the `dtype` parameter) and the row count from the OPERAND
 *   (not `M`, which is the band's upper bound), checks strides, and returns a RAD status.
 *
 * One translation unit per fused kernel holds all three layers (kernel -> launcher -> shim),
 * per the ABI brief section 3.
 *
 * This header is included by r3dx_rows.cpp too (the row table needs the shim prototypes), so it
 * must stay includable from pure host C++: only r3dx_common.h and r3dx_launch.h pull in HIP, and
 * they guard on __HIPCC__.
 */
#ifndef R3DX_H
#define R3DX_H

#include "r3dx_args.h"

extern "C" {

/* ================================================================== r3dx_rmsnorm.hip
 *
 * y = x * rsqrt(mean(x^2) + eps) * (w + wadd) * mult over M rows of n, one workgroup per row.
 * The example unit of the skeleton: the plain rmsnorm every fused norm in this library ends with,
 * and the shape every sibling's per-row kernel follows. `xdt` is R3DX_DT_BF16 or R3DX_DT_F32,
 * the x TENSOR's dtype; `wdt` is R3DX_DT_BF16 or R3DX_DT_F32 for a gain, R3DX_DT_N for none
 * (gain 1; the shim then refuses wadd, as libref does).
 *
 * The stub rows below (r3dx_rows.cpp) slot their shims in beside this one: same header, same
 * pattern, one .hip per fusion.
 */
int r3dx_rmsnorm_bf16(long x, long w, long y, int M, int n, float eps, float wadd, float mult,
                      int x_ld, int y_ld, int xdt, int wdt, long stream);

/* The row's operand-shape hook (RadKernelInfo::opd_shape): sizes and fills each operand for a
 * cold caller. Operands follow the schema: IN("x") [M,n], WGTO("w") [n], OUT("y") [M,n]. */
int r3dx_shape_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* The shims: the RadLaunchFn values the row table names, one per unit, defined in the .hip
 * beside the launcher they front. */
int r3dx_rad_rmsnorm(const RadArgs* a, RadStream stream);

}  /* extern "C" */

#endif  /* R3DX_H */
