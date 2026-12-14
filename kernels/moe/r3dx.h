/* r3dx.h -- the umbrella header of libr3dx, the RDNA3 MoE / multi-GEMM slice.
 *
 * The units of this plugin include this in place of r3d.h: the slice is a drop-in library beside
 * libr3d, not a fork of it, so it names only its own rows plus the vendored r3d_* helpers
 * (r3d_args.h, r3d_common.h, r3d_codecs.h, r3d_launch.h, copied verbatim from source/libr3d).
 * Nothing here includes HIP; the .hip units pull in what they need themselves.
 */
#ifndef RAD_R3DX_H
#define RAD_R3DX_H

#include "r3dx_plugin.h"

#endif  /* RAD_R3DX_H */
