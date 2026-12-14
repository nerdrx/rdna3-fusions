/* hch.h -- the hc slice's own header.
 *
 * Plays what source/libr4d/r4d.h and kernels/libr3dx/r3dx.h play for their slices: the ABI
 * types, every extern "C" symbol the row table in hch_rows.cpp references (the shims in the
 * three .hip units, the shape hooks, the two fuse hooks), and the dispatch-log externs
 * hch_emit.h feeds. The vendored hch_*.h files are sed-renamed copies of the r4d_ originals
 * (README.md, "Provenance"); nothing here is generated at build time.
 *
 * Three-layer contract per research/RESEARCH_plugin_abi.md: each .hip unit is
 *   kernel  (__global__, __launch_bounds__, device-only helpers in one anonymous namespace)
 *   launcher(host-side body/launch functions validating operands, then HCH_EMIT)
 *   shim    (extern "C" int hch_rad_<op>(const RadArgs*, RadStream) -- the RadLaunchFn)
 */
#pragma once

#include "rad_abi.h"
#include "rad_plugin.h"

extern "C" {

/* ---- hch_mhc.hip: the multi-hyper-connection fused chain (slice item 1) ---- */
int hch_rad_mhc_collapse_rmsnorm(const RadArgs* a, RadStream stream);
int hch_rad_mhc_post_collapse_rmsnorm(const RadArgs* a, RadStream stream);

/* ---- hch_ihc_bf16.hip: the iHC junction and its three constituent rows (item 2) ---- */
int hch_rad_ihc_pre(const RadArgs* a, RadStream stream);
int hch_rad_ihc_post(const RadArgs* a, RadStream stream);
int hch_rad_rmsnorm_ihc_junction(const RadArgs* a, RadStream stream);
int hch_rad_gate_mul(const RadArgs* a, RadStream stream);

/* ---- hch_stretch.hip: token-gate steering + fused cast/tgate add (item 3) ---- */
int hch_rad_hc_token_gate_eval(const RadArgs* a, RadStream stream);
int hch_rad_hc_token_gate_add(const RadArgs* a, RadStream stream);
int hch_rad_hc_cast_tgate_add(const RadArgs* a, RadStream stream);

/* ---- shape hooks (RadShapeFn, rad_abi.h:347): one per row, host-side, pure ---- */
int hch_shape_mhc_collapse_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int hch_shape_mhc_post_collapse_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int hch_shape_ihc_pre(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int hch_shape_ihc_post(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int hch_shape_rmsnorm_ihc_junction(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int hch_shape_gate_mul(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int hch_shape_hc_token_gate_eval(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int hch_shape_hc_token_gate_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int hch_shape_hc_cast_tgate_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out);

/* ---- hch_fuse.cpp: the two mHC rows' `replaces` payloads (RadFuseFn, rad_abi.h:555) ---- */
int hch_fuse_mhc_collapse_rmsnorm(const RadParam* p, int n_p, uint64_t present, int step,
                                  RadFuseStep* out);
int hch_fuse_mhc_post_collapse_rmsnorm(const RadParam* p, int n_p, uint64_t present, int step,
                                       RadFuseStep* out);
}

/* hch_emit.h's dispatch log (upstream r4d.h's r4d_dispatch_log); defined in hch_rows.cpp. */
extern const void** hch_dispatch_log;
extern int          hch_dispatch_cap;
extern int          hch_dispatch_n;

/* r4d.h:703-707's r4d_record_dispatches, renamed: records the function each launch dispatches
 * into `fns[0..cap)`, in order, until the next call, and returns how many launches the previous
 * recording saw (which may exceed its cap). Null `fns` stops recording. A test hook: it shows a
 * pinned form dispatches a kernel of its own, so a pin that is ignored cannot pass by comparing
 * a form with itself. */
extern "C" int hch_record_dispatches(const void** fns, int cap);

/* r4d_plugin.h:115's R4D_PRIO_ONLY = 50: a slice row outranks nothing it does not serve; the
 * loader's hierarchy and kbench's rank decide, not this number. */
#define HCH_PRIO_ONLY 50

/* r4d_rows.cpp:2696 / r4d_shapes.cpp:182's R4D_FP8_BLOCK: the junction row's fp8 codes path
 * fires on `group == 128`. The slice ports the bf16 path; the hook keeps the test only so the
 * codes operand is described exactly as upstream describes it. */
#define HCH_FP8_BLOCK 128
