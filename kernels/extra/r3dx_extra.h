/* r3dx_extra.h -- kernels/extra/'s entry points: the launcher + shim + shape-hook prototypes of
 * the second-tier fused units, in the same two-layer contract as r3dx.h.
 *
 * The units live in kernels/extra/ (a sibling directory of kernels/libr3dx/) but compile INTO
 * libr3dx.so: CMakeLists.txt's R3DX_HIP_SOURCES lists them and its rad_add_plugin INCLUDES gets
 * this directory, so `#include "r3dx_extra.h"` resolves from r3dx_rows.cpp like any other header.
 * They are separate from r3dx.h on purpose: r3dx.h stays the skeleton's own contract (one example
 * unit), while everything a sibling lands goes here -- one section per unit, so the diff a reviewer
 * reads is the section.
 *
 * Pure host C++: only declarations, includable from r3dx_rows.cpp without ROCm.
 */
#ifndef R3DX_EXTRA_H
#define R3DX_EXTRA_H

#include "r3dx_args.h"

extern "C" {

/* ================================================================== kernels/extra/r3dx_dflash_conv.hip
 *
 * The MTP drafter's two fused conv junctions (DFlash2 grouped dynamic depthwise causal conv).
 *
 * dflash_conv_had_quant_i8g -- out[t][h] = sum over taps j (j == 0 or t % block_size >= j) of
 * (base[j][h] + delta[t][j*NG + h/group_size]) * x[t-j][h], rounded to bf16, then a 128-wide
 * wave-local Walsh-Hadamard rotation and symmetric int8 quantisation: one f32 scale per
 * (row, group), group 128 or 256 (256 = IQ8R's: one scale over two 128-wide rotations).
 * Operands (kRadSo_297): IN("x") [T,H] bf16, IN("delta") [T,taps*NG] bf16, WGT("base") [taps,H]
 * bf16, OUT("q") [T,H] int8, OUT("scale") [T,H/group] f32. x/q/scale must be disjoint (tap > 0
 * reads x[t-j] across concurrent blocks).
 *
 * dflash_conv_add_rmsnorm -- the same conv, then x = bf16(x + h2) IN PLACE and
 * y = bf16(x * rsqrt(mean(x^2) + eps) * (w + wadd) * mult), matching add_rmsnorm's kSumLanes
 * (256) reduction partition. Operands (kRadSo_298): IN("src") [T,H], IN("delta") [T,taps*NG],
 * WGT("base") [taps,H], IO("x") [T,H], WGT("w") [H] f32-or-bf16, OUT("y") [T,H]. src/x/y
 * disjoint. wadd/mult are f32 parameters (default 0 / 1), eps f32 (default 1e-6).
 */
int r3dx_dflash_conv_had_quant_i8g(long x, long delta, long base, long q, long s, int T, int H,
                                   int taps, int NG, int gshift, int blockmask, int qgrp,
                                   int x_ld, int dpitch, int q_ld, int s_ld, long stream);
int r3dx_dflash_conv_add_rmsnorm(long src, long delta, long base, long x, long w, long y,
                                 int T, int H, int taps, int cgrp, int NG, int bsz, float eps,
                                 float wadd, float mult, int wf32, int spitch, int dpitch,
                                 int x_ld,
                                 int y_ld, long stream);

int r3dx_rad_dflash_conv_had_quant_i8g(const RadArgs* a, RadStream stream);
int r3dx_rad_dflash_conv_add_rmsnorm(const RadArgs* a, RadStream stream);

int r3dx_shape_dflash_conv_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r3dx_shape_dflash_conv_add_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* ================================================================== kernels/extra/r3dx_gate_quant.hip
 *
 * The gate family: act(gate) * x, bf16-rounded, then quantised -- gate and x in SEPARATE buffers
 * (a column view of the [q|gate] projection and the attention output), the two-source twin of
 * libr4d's gated_quant_fp8. One kernel body serves the whole family through
 * <ACT, I8, ROT, SUB>:
 *   ACT  0 silu, 1 sigmoid (the default here: gated attention), 2 none;
 *   I8   int8 codes (had_quant_act_i8g's) instead of E4M3;
 *   ROT  the 128-wide wave-local Hadamard before the absmax (requires n % 128 == 0);
 *   SUB  2 = IQ8R's 256-wide scale group, one scale over two 128-wide rotations (int8 only).
 * The activation is rounded to bf16 BEFORE the multiply (the unfused reference is `sigmoid` then
 * `mul` with a bf16 buffer between them; skipping the round trip changes the output).
 * Operands (kRadSo_79): IN("gate"), IN("x"), OUT("q") [M,n] e4m3-or-i8, OUT("scale")
 * [M,ceil(n/group)] f32, OUTO("out_bf16") [M,n] the UNROTATED bf16 product, optional.
 * A row is a (token, head) pair: M = numel(x)/n, the `M` parameter being the band's upper bound.
 *
 * Rows: gate_quant_fp8 (ACT mode, E4M3), gate_had_quant_i8g (ROT, group 128), and
 * gate_had_quant_iq8r (ROT, group 256 -- the same op as i8g at IQ8R's group).
 */
int r3dx_gate_quant_fp8(long g, long x, long y, long q, long s, int M, int n, int mode, int i8,
                        int rot, int wide, int g_ld, int x_ld, int y_ld, int q_ld, int s_ld,
                        int x_grp_cols, long x_grp_stride, long stream);

int r3dx_rad_gate_quant_fp8(const RadArgs* a, RadStream stream);
int r3dx_rad_gate_had_quant_i8g(const RadArgs* a, RadStream stream);

int r3dx_shape_gate_quant_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int r3dx_shape_gate_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

}  /* extern "C" */

#endif  /* R3DX_EXTRA_H */
