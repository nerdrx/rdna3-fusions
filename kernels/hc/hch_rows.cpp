/* hch_rows.cpp -- the hc slice's row table, shape hooks and the plugin's ABI exports.
 *
 * The structure mirrors kernels/libr3dx/r3dx_rows.cpp exactly: constraint tables -> the shape
 * hooks -> kKernels[] -> plugin_schemas() -> the extern "C" exports -> kInfo -> rad_plugin_open's
 * KFD test. Pure host C++ (no HIP, no device code), so the table compiles and can be inspected
 * without ROCm; the .hip units supply the launch shims it references.
 *
 * Provenance (README.md, "Provenance"):
 *   constraint tables   source/libr4d/r4d_ds41_elem.inc:214-231 (cDs41*), source/libr4d/
 *                       r4d_rows.cpp:135-166 (cHcCastRoute/Add/TokenGate/CastTgateAdd -- only the
 *                       three the slice serves are kept), r4d_rows.cpp:5440-5450 (cIhcPre,
 *                       cMhcPlain, cIhcJunction, cGateMul) -- field-for-field, so a later merge
 *                       into libr3d cannot conflict on a constraint.
 *   shape hooks         source/libr4d/r4d_ds41_elem_shapes.inc:172-201 (the two mHC hooks),
 *                       r4d_shapes.cpp:345-378 (gate_mul, ihc_post, ihc_pre), :541-560 (junction),
 *                       :596-606 / :638-651 / :653-675 (token-gate eval/add, cast_tgate_add) --
 *                       verbatim, r4d_ -> hch_, R4D_PICK -> HCH_PICK, R4D_FP8_BLOCK ->
 *                       HCH_FP8_BLOCK.
 *   rows                source/libr4d/r4d_ds41_elem.inc:233-245 (the mHC pair),
 *                       r4d_rows.cpp:5452-5478 (ihc_pre, ihc_post, rmsnorm_ihc_junction,
 *                       gate_mul), r4d_rows.cpp:4326-4360 (the three stretch rows) -- prose
 *                       verbatim except "rmsnorm_bf16's workgroup a row (r4d_act_threads)"
 *                       reads hch_act_threads, the slice's own policy function; all rows keep
 *                       r4d's family ("norm"/"elem"), NOT the sibling stubs' "hc" placeholder
 *                       (README.md, "Integration").
 *   exports + kInfo     kernels/libr3dx/r3dx_rows.cpp:192-253, the same six exports, the same
 *                       KFD scan; rad_plugin_uses_generic answers 1 as libr3d does (r3d_rows.cpp
 *                       :3544) and as libr4d does (r4d_rows.cpp:5692): this slice serves nine ops
 *                       of the graph's ~70, so libgeneric must stay in the load set and rank
 *                       right after this library (core/plugin/loader.cpp:224-225, :927-940).
 *   dispatch log        source/libr4d/r4d_rows.cpp:5675-5682 (hch_emit.h feeds it; the record
 *                       hook is r4d.h:703-707's r4d_record_dispatches, renamed).
 */

#include "hch.h"
#include "hch_shapes.h"
#include "hch_args.h"

#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "rad_row_macros.h"

#include <dirent.h>
#include <cstdio>
#include <cstring>
#include <string>

/* The build's real target list, injected by CMakeLists.txt as a compile definition (the sibling
 * slices' R3DX_BUILD_TARGET / R3D_BUILD_TARGET, same idiom). rad_plugin_info's build_target must
 * name the devices this build's code objects run on: the loader warns once when a plugin claims a
 * card the list does not cover (core/plugin/loader.cpp, target_covers). The fallback is the whole
 * family, so a hand hipcc build still claims something honest. */
#ifndef HCH_BUILD_TARGET
#define HCH_BUILD_TARGET "gfx11"
#endif

/* ================================================================================== dispatch log */

const void** hch_dispatch_log = nullptr;
int          hch_dispatch_cap = 0;
int          hch_dispatch_n   = 0;

extern "C" int hch_record_dispatches(const void** fns, int cap) {
    const int n = hch_dispatch_n;
    hch_dispatch_log = fns;
    hch_dispatch_cap = fns ? cap : 0;
    hch_dispatch_n   = 0;
    return n;
}

namespace {

/* ================================================================== constraint tables
 *
 * Copied field-for-field from libr4d so the schema matches and a later merge into libr3d cannot
 * conflict on a constraint (r4d_ds41_elem.inc:214-231, r4d_rows.cpp:135-166, :5440-5450). A
 * constraint is a necessary condition, not a promise about the tensors -- each shim checks every
 * operand's dtype and geometry and refuses what it does not serve (RAD_E_DTYPE / RAD_E_SHAPE /
 * RAD_E_STRIDE). Note the token-gate family admits hc == 1 (C_GE("hc", 1)) while the mHC and iHC
 * rows need hc >= 2: upstream's split, kept.
 */

/* ---- the mHC pair (r4d_ds41_elem.inc) ---- */
const RadConstraint cDs41CollapseNorm[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 2), C_LE("hc", 8),
    C_IN("dtype", "bf16"),
};
const RadConstraint cDs41PostCollapseNorm[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("n", 1), C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8),
    C_IN("dtype", "bf16"),
};

/* ---- the iHC junction family (r4d_rows.cpp:5440-5450) ---- */
const RadConstraint cIhcPre[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("n", 1), C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8), C_GE("rows", 2), C_LE("rows", 16),
    C_IN("dtype", "bf16"),
};
const RadConstraint cMhcPlain[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("n", 1), C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8),
    C_IN("dtype", "bf16"),
};
const RadConstraint cIhcJunction[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("n", 8), C_LE("n", 16384), C_DIV("n", 8),
    C_GE("hc", 2), C_LE("hc", 8), C_GE("rows", 2), C_LE("rows", 16),
    C_IN("dtype", "bf16"),
};
const RadConstraint cGateMul[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("n", 1),
    C_IN("dtype", "bf16"),
};

/* ---- the token-gate steering trio (r4d_rows.cpp:145, :154) ---- */
const RadConstraint cHcTokenGate[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 1), C_LE("hc", 8),
    C_GE("n_gates", 1), C_LE("n_gates", RAD_CONTROL_VECTOR_MAX_TOKEN_GATES),
    C_IN("dtype", "bf16"),
};
const RadConstraint cHcCastTgateAdd[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("hc", 1), C_LE("hc", 8),
    C_GE("n_routes", 1), C_LE("n_routes", 16), C_GE("n_experts", 1), C_LE("n_experts", 16),
    C_GE("max_slots", 1),
    C_GE("n_gates", 1), C_LE("n_gates", RAD_CONTROL_VECTOR_MAX_TOKEN_GATES),
    C_IN("dtype", "bf16"),
};

/* ================================================================== the shape hooks
 *
 * RadShapeFn (rad_abi.h:347): how to size and fill each operand of this row's op, for a tool
 * that calls the kernel cold. One per row, host-side, pure; the operand lists are the schema's
 * own, so a hook that drifts from the vocabulary is a diagnosable error (rad_builder.cpp).
 * Verbatim from the sources named in the file header, with r4d_ -> hch_ and
 * R4D_PICK/R4D_FP8_BLOCK -> HCH_PICK/HCH_FP8_BLOCK.
 */

/* ---- the mHC pair (r4d_ds41_elem_shapes.inc:172-201) ---- */

extern "C" int hch_shape_mhc_collapse_rmsnorm(const RadParam* p, int n_p, int operand,
                                              RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    if (M <= 0 || n <= 0 || hc < 2 || hc > 8) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, hc * n),                 /* h */
        opd((uint32_t)RAD_F32, M, hc),     /* pre */
        opd(D, M, n),                      /* x */
        opd((uint32_t)RAD_F32, n),         /* w */
        opd(D, M, n),                      /* y */
    };
    HCH_PICK(l);
}

extern "C" int hch_shape_mhc_post_collapse_rmsnorm(const RadParam* p, int n_p, int operand,
                                                   RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    if (M <= 0 || n <= 0 || hc < 2 || hc > 8) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, n),                      /* x */
        opd(D, M, hc * n),                 /* h */
        opd((uint32_t)RAD_F32, M, hc),     /* post */
        opd((uint32_t)RAD_F32, M, hc * hc), /* comb */
        opd(D, M, hc * n),                 /* out */
        opd((uint32_t)RAD_F32, M, hc),     /* pre */
        opd(D, M, n),                      /* xc */
        opd((uint32_t)RAD_F32, n),         /* w */
        opd(D, M, n),                      /* y */
    };
    HCH_PICK(l);
}

/* ---- the iHC junction family (r4d_shapes.cpp:345-378, :541-560) ---- */

extern "C" int hch_shape_gate_mul(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd(D, M, n) };
    HCH_PICK(l);
}

extern "C" int hch_shape_ihc_post(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    long long hcn = 0;
    if (!hch_mul_ok(hc, n, &hcn)) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd((uint32_t)RAD_F32, M, hc), opd(D, M, hcn) };
    HCH_PICK(l);
}

extern "C" int hch_shape_ihc_pre(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc"),
                  rows = pi(p, n_p, "rows");
    long long hcn = 0, hc2 = 0;
    if (hc < 1 || !hch_mul_ok(2LL, hc, &hc2) || (rows != hc && rows != hc2) ||
        !hch_mul_ok(hc, n, &hcn))
        return RAD_E_UNSUPPORTED;
    const bool post = rows == hc2;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, hcn), opd((uint32_t)RAD_F32, rows, hcn),
        opd((uint32_t)RAD_F32, post ? 2 : 1), opd((uint32_t)RAD_F32, rows), opd(D, M, n),
        post ? opd((uint32_t)RAD_F32, M, hc) : opd_none() };
    HCH_PICK(l);
}

extern "C" int hch_shape_rmsnorm_ihc_junction(const RadParam* p, int n_p, int operand,
                                              RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc"),
                  rows = pi(p, n_p, "rows"), tail = pi(p, n_p, "tail", 1);
    long long hcn = 0, hc2 = 0;
    if (hc < 1 || !hch_mul_ok(2LL, hc, &hc2) || (tail && rows != hc && rows != hc2) ||
        !hch_mul_ok(hc, n, &hcn))
        return RAD_E_UNSUPPORTED;
    const bool post = rows == hc2;
    const bool codes = pi(p, n_p, "group", 0) == HCH_FP8_BLOCK;
    const uint32_t D = dt_act(p, n_p, "dtype"), F = (uint32_t)RAD_F32;
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd(F, n), opd(F, M, hc), opd(D, M, hcn),
        tail ? opd(F, rows, hcn) : opd_none(), tail ? opd(F, post ? 2 : 1) : opd_none(),
        tail ? opd(F, rows) : opd_none(), tail ? opd(F, n) : opd_none(),
        tail ? opd(D, M, n) : opd_none(), opd(D, M, n), tail ? opd(D, M, n) : opd_none(),
        tail && codes ? opd((uint32_t)RAD_I8, M, n) : opd_none(),
        tail && codes ? opd((uint32_t)RAD_F32, M, n / HCH_FP8_BLOCK) : opd_none() };
    HCH_PICK(l);
}

/* ---- the token-gate steering trio (r4d_shapes.cpp:596-606, :638-651, :653-675) ---- */

extern "C" int hch_shape_hc_token_gate_eval(const RadParam* p, int n_p, int operand,
                                            RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    const int64_t ng = pi(p, n_p, "n_gates");
    if (M <= 0 || n <= 0 || hc < 1 || ng <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, hc * n),
        opd((uint32_t)RAD_F32, 2 * ng * hc * n),
        opd((uint32_t)RAD_F32, ng, 5),
        opd_idx(M, 1, 1, 0),
        opd((uint32_t)RAD_F32, M, ng),
    };
    HCH_PICK(l);
}

extern "C" int hch_shape_hc_token_gate_add(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    const int64_t ng = pi(p, n_p, "n_gates");
    if (M <= 0 || n <= 0 || hc < 1 || ng <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, hc * n),
        opd((uint32_t)RAD_F32, ng * hc, n),
        opd((uint32_t)RAD_F32, M, ng),
        opd_none(),
    };
    HCH_PICK(l);
}

extern "C" int hch_shape_hc_cast_tgate_add(const RadParam* p, int n_p, int operand,
                                           RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    const int64_t nr = pi(p, n_p, "n_routes"), ne = pi(p, n_p, "n_experts");
    const int64_t ms = pi(p, n_p, "max_slots"), ng = pi(p, n_p, "n_gates");
    if (M <= 0 || n <= 0 || hc < 1 || nr <= 0 || ne <= 0 || ms <= 0 || ng <= 0)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, hc * n),
        opd((uint32_t)RAD_F32, ne * hc, n),
        opd_idx(M, 1, 1, 0),
        opd_idx(ms, 1, nr, 0),
        opd_idx(nr * 3, 1, ne, 0),
        opd((uint32_t)RAD_F32, ng * hc, n),
        opd((uint32_t)RAD_F32, M, ng),
        opd_none(),
        opd_none(),
    };
    HCH_PICK(l);
}

/* ================================================================== the rows
 *
 * Prose verbatim from the sources named in the file header (the mHC rows' shape strings read
 * hch_act_threads for r4d_act_threads -- the slice's own workgroup-policy function, hch_common.h).
 * `replaces` is non-null only on the two mHC rows: their fuse chains are exact (the rad_abi.h
 * rule -- a kernel merely close to a sequence publishes no hook), so rad-kbench's fusion-claim
 * column counts them; the junction row's exactness is documented in its prose but its `replaces`
 * is null upstream too (r4d_rows.cpp:5473), kept.
 * Field order per RadKernelInfo (rad_abi.h:518-556): name, op, family, computes, shape, dtypes,
 * domain, priority, constraints + n_constraints, tunables + n_tunables + tune_valid, init, fini,
 * launch, scratch, layout, relayout, opd_shape, unrelayout, replaces, capabilities. capabilities
 * is zero for all nine rows: every one is stateless and re-entrant.
 */

const RadKernelInfo kKernels[] = {

    /* == slice item 1: the mHC pair -- the model's defining gated-residual feature, the
     * hottest family on the hc path (~243 launches a forward; RESEARCH_fusions.md rank #1) == */

    ROW_DEV_NOTUNE("mhc_collapse_rmsnorm_bf16", "mhc_collapse_rmsnorm", "norm",
        "x = sum over streams of pre[j] h[j], then y = rmsnorm(x), in one pass",
        "any M and n, hc 2..8; rmsnorm_bf16's workgroup a row (hch_act_threads)",
        "bf16 h, x and y, f32 pre, f32 or bf16 w",
        HCH_PRIO_ONLY, cDs41CollapseNorm,
        hch_rad_mhc_collapse_rmsnorm,      /* launch      */
        nullptr,                           /* scratch     */
        nullptr,                           /* layout      */
        nullptr,                           /* relayout    */
        hch_shape_mhc_collapse_rmsnorm,    /* opd_shape   */
        nullptr,                           /* unrelayout  */
        hch_fuse_mhc_collapse_rmsnorm),    /* replaces    */

    ROW_DEV_NOTUNE("mhc_post_collapse_rmsnorm_bf16", "mhc_post_collapse_rmsnorm", "norm",
        "out = post[k] x + sum_j comb[j,k] h[j], xc = sum_k pre[k] out[k], y = rmsnorm(xc), in one pass",
        "M 1..65535, n 1..16384, hc 2..8; rmsnorm_bf16's workgroup a row (hch_act_threads)",
        "bf16 x, h, out, xc and y, f32 post, comb and pre, f32 or bf16 w",
        HCH_PRIO_ONLY, cDs41PostCollapseNorm,
        hch_rad_mhc_post_collapse_rmsnorm,      /* launch      */
        nullptr,                                /* scratch     */
        nullptr,                                /* layout      */
        nullptr,                                /* relayout    */
        hch_shape_mhc_post_collapse_rmsnorm,    /* opd_shape   */
        nullptr,                                /* unrelayout  */
        hch_fuse_mhc_post_collapse_rmsnorm),    /* replaces    */

    /* == slice item 2: the iHC junction and its three constituent rows == */

    ROW_DEV_NOTUNE("ihc_pre_bf16", "ihc_pre", "norm",
        "independent hyper-connection read, one workgroup a token row",
        "M 1..65535, n 1..16384, hc 2..8, rows hc (the head) or 2 hc (with post)",
        "bf16 activation, f32 weights and coefficients",
        HCH_PRIO_ONLY, cIhcPre,
        hch_rad_ihc_pre, nullptr, nullptr, nullptr, hch_shape_ihc_pre),

    ROW_DEV_NOTUNE("ihc_post_bf16", "ihc_post", "norm",
        "write of a block's output into the hc streams, in place",
        "M 1..65535, n 1..16384, hc 2..8",
        "bf16 activation, f32 post",
        HCH_PRIO_ONLY, cMhcPlain,
        hch_rad_ihc_post, nullptr, nullptr, nullptr, hch_shape_ihc_post),

    ROW_DEV_NOTUNE("rmsnorm_ihc_junction_bf16", "rmsnorm_ihc_junction", "norm",
        "the iHC junction in one launch, a 512-thread workgroup a token row: [add,] the block's "
        "sandwich norm, ihc_post into the streams, the next connection's ihc_pre from the same "
        "registers and the next block's input norm, with every intermediate the chain stores "
        "rounded as it stores it",
        "M 1..65535, n a multiple of 8 up to 16384 (n bf16 in LDS), hc 2..8, rows hc (the head) "
        "or 2 hc; rows of whole 16-byte words, gains and fn 16-byte aligned; tail 0 stops behind "
        "ihc_post",
        "bf16 activations, f32 gains, tables and coefficients; byte-identical to add_bf16, "
        "rmsnorm_bf16, ihc_post_bf16, ihc_pre_bf16 and rmsnorm_bf16 in sequence",
        HCH_PRIO_ONLY, cIhcJunction,
        hch_rad_rmsnorm_ihc_junction, nullptr, nullptr, nullptr,
        hch_shape_rmsnorm_ihc_junction),

    ROW_DEV_NOTUNE("gate_mul_bf16", "gate_mul", "elem",
        "a * sigmoid(g) with one rounding, eight entries a thread",
        "M 1..65535, any n",
        "bf16",
        HCH_PRIO_ONLY, cGateMul,
        hch_rad_gate_mul, nullptr, nullptr, nullptr, hch_shape_gate_mul),

    /* == slice item 3: the token-gate steering trio (RESEARCH_fusions.md rank #4) == */

    ROW_DEV_NOTUNE("hc_token_gate_eval_bf16", "hc_token_gate_eval", "norm",
        "per-token multi-gate cosine soft-ramp evaluator",
        "any M, any n, hc 1..8, n_gates 1..8",
        "bf16 stream, f32 gate table/cfg/out, i32 switch",
        HCH_PRIO_ONLY, cHcTokenGate,
        hch_rad_hc_token_gate_eval, nullptr, nullptr, nullptr, hch_shape_hc_token_gate_eval),

    ROW_DEV_NOTUNE("hc_token_gate_add_bf16", "hc_token_gate_add", "norm",
        "per-token multi-gate steering",
        "any M, any n, hc 1..8, n_gates 1..8",
        "bf16 stream, f32 directions/gates/gsteer",
        HCH_PRIO_ONLY, cHcTokenGate,
        hch_rad_hc_token_gate_add, nullptr, nullptr, nullptr, hch_shape_hc_token_gate_add),

    ROW_DEV_NOTUNE("hc_cast_tgate_add_bf16", "hc_cast_tgate_add", "norm",
        "fused CAST sequence-latched and per-token multi-gate steering",
        "any M, any n, hc 1..8, n_routes 1..16, n_experts 1..16, n_gates 1..8",
        "bf16 stream, f32 directions/gates/cfgs, i32 metadata",
        HCH_PRIO_ONLY, cHcCastTgateAdd,
        hch_rad_hc_cast_tgate_add, nullptr, nullptr, nullptr, hch_shape_hc_cast_tgate_add),
};

/* ================================================================== the schema subset */

/* Every row's op is looked up in the canonical table (rad_op_schemas.h) and the subset is
 * re-emitted in canonical order: the plugin declares the nine schemas it serves, and the first
 * plugin in hierarchy order to declare an op locks its schema. All nine come from the same table
 * the engine uses, so a duplicate declaration across plugins is the SAME schema and never a
 * conflict (loader.cpp: same-shape re-declaration is expected) -- which is also why the sibling
 * libr3dx's four stub rows for mhc_post_collapse_rmsnorm / rmsnorm_ihc_junction / ihc_pre /
 * ihc_post do not clash with these: same op, same schema, and the hierarchy decides whose ROW
 * wins (README.md, "Integration"). */

static const RadKernelSchemaSubset& plugin_schemas(void) {
    static const RadKernelSchemaSubset sub =
        rad_build_kernel_schema_subset(kKernels, NELEM(kKernels));
    return sub;
}

}  /* namespace */

/* ================================================================== the exports */

extern "C" int rad_kernel_schema_count(void) { return plugin_schemas().count; }

extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const RadKernelSchemaSubset& s = plugin_schemas();
    return (i >= 0 && i < s.count) ? s.items[i] : nullptr;
}

extern "C" int rad_kernel_count(void) { return NELEM(kKernels); }

extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return (i >= 0 && i < NELEM(kKernels)) ? &kKernels[i] : nullptr;
}

/* Every row here is stateless -- no init/fini, no per-instance state -- so every row is
 * concurrent (the sibling slices answer the same; libr3d answers 0 for its stateful rows
 * through a kStateful[] list). */
extern "C" int rad_kernel_concurrent(int i) { return rad_kernel_at(i) ? 1 : 0; }

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "librhc",
    "0.1.0",
    "the RDNA3 (gfx1100) hyper-connection fusion slice: the mHC collapse+RMSNorm pair (the "
    "model's defining gated-residual feature, ~243 hc-path launches a forward on qwen4-35b-a3b), "
    "the iHC junction and its ihc_pre/ihc_post/gate_mul rows, and the token-gate steering trio "
    "-- nine rows ported from libr4d's rdna3-clean subset with their shape hooks and, for the "
    "mHC pair, their fuse chains; every other op of the graph still falls back to libgeneric",
    HCH_BUILD_TARGET,
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }

/* This slice serves nine ops of the graph's ~70, so libgeneric stays in the load set and ranks
 * right after this one (core/plugin/loader.cpp:224-225, :927-940: auto_generic =
 * any_uses_generic && !any_generic_named). Both sibling slices answer 0; libr3d (r3d_rows.cpp
 * :3544) and libr4d (r4d_rows.cpp:5692) answer 1, and this slice is the closer analogue: a
 * partial library, not a whole card's kernel set. */
extern "C" int rad_plugin_uses_generic(void) { return 1; }

/* rad_plugin_open: the KFD test, copied from the sibling slices (kernels/libr3dx/
 * r3dx_rows.cpp:227-253, itself from libr3d). open must not initialise a runtime, so the test
 * reads the KFD topology rather than asking one: /sys/class/kfd/kfd/topology/nodes, each node's
 * properties, accept when any node reports gfx_target_version in [110000, 120000) -- the gfx11
 * family. KFD lists only the cards the process may open, so a container without /dev/kfd sees
 * the CPU node alone; with no topology at all there is no card and the library declines. */
extern "C" int rad_plugin_open(void) {
    const char* root = "/sys/class/kfd/kfd/topology/nodes";
    DIR* d = opendir(root);
    if (!d) return RAD_E_UNSUPPORTED;
    bool gfx11 = false;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        const std::string path = std::string(root) + "/" + e->d_name + "/properties";
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        char key[64];
        unsigned long long v = 0;
        while (std::fscanf(f, "%63s %llu", key, &v) == 2)
            if (!std::strcmp(key, "gfx_target_version") && v >= 110000ull && v < 120000ull)
                gfx11 = true;
        std::fclose(f);
    }
    closedir(d);
    return gfx11 ? RAD_OK : RAD_E_UNSUPPORTED;
}