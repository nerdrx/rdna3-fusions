/* r3dx_plugin.h -- libr3dx's entry points and the priority ladder they carry.
 *
 * Same shape as source/libr3d/r3d_plugin.h: the row table (r3dx_rows.cpp) and every shim below
 * see these declarations, and the header includes no HIP so the host translation unit compiles
 * without ROCm. Values are spaced by ten exactly as r3d_plugin.h's are, so a later row can rank
 * against them without renumbering. Every row in this plugin is the only declarer of its op in
 * this plugin, so they all carry R3DX_PRIO_ONLY; priority is consulted within a plugin only --
 * across plugins the hierarchy order wins (rad-kbench / the loader's kernel search path).
 */
#ifndef RAD_R3DX_PLUGIN_H
#define RAD_R3DX_PLUGIN_H

#include "r3d_args.h"

enum {
    /* the only row of its op in this plugin: nothing here ranks against anything here */
    R3DX_PRIO_ONLY = 50,
};

extern "C" {

/* -- kernels/moe/r3dx_moe_scatter.hip ----------------------------------------
 * moe_scatter_inv: the stable counting sort of r3d_rad_moe_scatter, also writing every slot's
 * row in the sort (operand 4, `inverse`). Returns a RAD status; -1..-3 are the vendored
 * launcher's refusals, translated here. */
int r3dx_rad_moe_scatter_inv(const RadArgs* a, RadStream s);
/* the three-pass form's scratch (n_tile * n_expert * sizeof(int32_t)); 0 at M*top_k <= 1024.
 * libr3d's own hook -- the sort body is the same code, so the arena is the same arena. */
int64_t r3d_rad_moe_scatter_scratch(const RadArgs* a);

/* -- kernels/moe/r3dx_moe_gather.hip -----------------------------------------
 * moe_gather_inv: the gather of r3d_rad_moe_gather over the inverse table operand 2 points to
 * (the GIVEN arm of the gather kernel), instead of over sorted_tok (the self-scan arm). */
int r3dx_rad_moe_gather_inv(const RadArgs* a, RadStream s);

/* -- kernels/moe/r3dx_gemm_i8a8_multi.hip ------------------------------------
 * gemm_nt_q_multi: up to five int8 linears at one M (<= 16) and K in ONE launch, one 128-column
 * tile of one slice's weight per block. */
int r3dx_rad_gemm_i8a8_multi(const RadArgs* a, RadStream s);

/* -- kernels/moe/r3dx_gemm_nt_bf16_multi.hip ---------------------------------
 * gemm_nt_multi: up to three bf16 gemm_nt at one M and K in one engine call; each slice runs
 * the row a single gemm_nt would select for its N at this M (the vendored m16 kernel at
 * rows <= 16, libr3d's tiled/m64 rows above that, through weak symbols). */
int r3dx_rad_gemm_nt_multi(const RadArgs* a, RadStream s);
/* the split-K partial arena the vendored m16 kernel needs per slice: the widest point the
 * ladder and the row's bands can reach, as gemm_scratch does in r3d_rows.cpp. */
int64_t r3dx_rad_gemm_nt_multi_scratch(const RadArgs* a);

}  /* extern "C" */

#endif  /* RAD_R3DX_PLUGIN_H */
