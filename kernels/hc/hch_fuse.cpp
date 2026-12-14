/* hch_fuse.cpp -- the hc slice's RadFuseFn hooks: the two mHC rows' `replaces` payloads.
 *
 * Port of source/libr4d/r4d_fuse.cpp (11 lines) + source/kernelcommon/rad_gpu_fuse.h (1155),
 * reduced to what this slice serves. r4d_fuse.cpp's form is a prefix-knob block over the shared
 * implementation (RAD_FUSE_PFX r4d / RAD_FUSE_UPFX R4D / RAD_FUSE_IS_R4D 1 / RAD_FUSE_AR_ONLY 0,
 * then #include "rad_gpu_fuse.h"); here the knobs are applied by the rename instead of macros,
 * because only the two mHC hooks and the Step DSL they need are carried over:
 *   pi              rad_gpu_fuse.h:27-42   verbatim (RAD_P_RANGE reads as its high bound, as in
 *                                          the operand descriptions the buffers were sized from)
 *   struct Step     rad_gpu_fuse.h:58-127  verbatim (mirror / mirror_opt / pint / pf64 / pstr /
 *                                          wire); opt_opd (:45-47) is unused by these hooks
 *   mirror_norm     rad_gpu_fuse.h:1055-1058  verbatim
 *   fuse_mhc_collapse_rmsnorm       rad_gpu_fuse.h:1087-1101  (x_fuse_mhc.txt:48-61)
 *   fuse_mhc_post_collapse_rmsnorm  rad_gpu_fuse.h:1103-1120  (x_fuse_mhc.txt:63-81)
 *
 * The other ~25 hooks in rad_gpu_fuse.h serve ops outside this slice (rmsnorm_quant_fp8, the
 * router/ERNIE topk hooks, the gemm hooks, the attn hooks, the ar_ variants, the rope
 * roundtrips) and reference r4d-only helpers; vendoring the whole header would drag them in for
 * no row here. fuse_ar_mhc_post_collapse_rmsnorm is deliberately NOT ported: RAD_FUSE_AR_ONLY 0
 * is a single-card slice (the ar_ row's world_size in {3,4} / M <= 32 guards never fire here).
 *
 * RDNA3 deltas: none -- this is host-side C++ over rad_abi.h's RadFuseStep; no device code.
 */
#include "hch.h"

#include <cstring>
#include <initializer_list>

namespace {

/* ---- rad_gpu_fuse.h:27-42 verbatim ---- */

/* Not r4d_pgeti_or(): that reads RAD_P_INT only, which suits a launch (every range has collapsed
 * to the band's value), but this hook, like `opd_shape`, can see ranges still open. A RAD_P_RANGE
 * reads as its high bound, as in the operand descriptions the caller's buffers were sized from. */
int64_t pi(const RadParam* p, int n_p, const char* k, int64_t dflt = 0) {
    if (!p || !k) return dflt;
    for (int i = 0; i < n_p; ++i) {
        if (!p[i].key || std::strcmp(p[i].key, k) != 0) continue;
        if (p[i].kind == RAD_P_INT)   return (int64_t)p[i].ival;
        if (p[i].kind == RAD_P_RANGE) return (int64_t)p[i].ihi;
        return dflt;
    }
    return dflt;
}

/* ---- rad_gpu_fuse.h:58-127 verbatim ---- */

/* Building one step: a step names its op, then its parameters in the step op's spelling, then its
 * operand wiring in the step op's schema order, so the operand count can be checked by eye
 * against the row table (the ABI checks it too). `ok` records a required parameter the fused
 * geometry lacks, and wire() refuses the step: a step resolved at the wrong geometry would
 * produce a difference that reads as a kernel fault. */
struct Step {
    RadFuseStep* s;
    bool         ok = true;

    Step(RadFuseStep* out, const char* op) : s(out) {
        *s = RadFuseStep{};
        s->op = op;
    }

    /* Copies a fused-op parameter verbatim, kind included. `M` is ranged on every op here, and
     * collapsing it would select a different band, which for a banded family like the fp8 GEMMs
     * is a different kernel and summation order. `eps` and `wadd` are RAD_P_F64. */
    Step& mirror(const RadParam* p, int n_p, const char* key) {
        const RadParam* f = rad_param_find(p, n_p, key);
        if (!f || s->n_p >= RAD_MAX_FUSE_PARAMS) { ok = false; return *this; }
        s->p[s->n_p++] = *f;
        return *this;
    }

    /* As mirror(), for a parameter optional in both ops: absent stays absent. A constraint whose
     * key the geometry lacks does not hold, so inventing `wadd = 0` could route the step to a
     * different row. */
    Step& mirror_opt(const RadParam* p, int n_p, const char* key) {
        const RadParam* f = rad_param_find(p, n_p, key);
        if (!f) return *this;
        return mirror(p, n_p, key);
    }

    /* Built field by field: rad_types.h's RAD_INT / RAD_STR are C compound literals, only a GNU
     * extension in C++. */
    Step& pint(const char* key, long long v) {
        if (s->n_p >= RAD_MAX_FUSE_PARAMS) { ok = false; return *this; }
        RadParam q{};
        q.key  = key;
        q.kind = RAD_P_INT;
        q.ival = v;
        s->p[s->n_p++] = q;
        return *this;
    }

    Step& pf64(const char* key, double v) {
        if (s->n_p >= RAD_MAX_FUSE_PARAMS) { ok = false; return *this; }
        RadParam q{};
        q.key  = key;
        q.kind = RAD_P_F64;
        q.dval = v;
        s->p[s->n_p++] = q;
        return *this;
    }

    Step& pstr(const char* key, const char* v) {
        if (!v || s->n_p >= RAD_MAX_FUSE_PARAMS) { ok = false; return *this; }
        RadParam q{};
        q.key  = key;
        q.kind = RAD_P_STR;
        q.sval = v;
        s->p[s->n_p++] = q;
        return *this;
    }

    /* One entry per operand of the step's op, in schema order: a fused-kernel operand index,
     * RAD_FUSE_TMP(t) for a temporary between steps, or RAD_FUSE_NONE for an optional operand the
     * step does not pass. */
    int wire(std::initializer_list<int> from) {
        if (!ok) return RAD_E_UNSUPPORTED;
        if (from.size() > RAD_MAX_FUSE_OPD) return RAD_E_INVAL;
        for (int v : from) s->from[s->n_from++] = (int16_t)v;
        return RAD_OK;
    }
};

/* ---- rad_gpu_fuse.h:1055-1058 verbatim ---- */

void mirror_norm(Step& s, const RadParam* p, int n_p) {
    s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "eps").mirror(p, n_p, "dtype")
     .mirror_opt(p, n_p, "wadd").mirror_opt(p, n_p, "mult");
}

}  /* namespace */

/* ---- rad_gpu_fuse.h:1087-1101 verbatim: x = sum_j pre[j] h[j]; y = rmsnorm(x) in two steps. ---- */

extern "C" int hch_fuse_mhc_collapse_rmsnorm(const RadParam* p, int n_p, uint64_t present,
                                             int step, RadFuseStep* out) {
    if (!out) return RAD_E_INVAL;
    if (pi(p, n_p, "M") <= 0 || pi(p, n_p, "n") <= 0) return RAD_E_UNSUPPORTED;
    switch (step) {
    case 0: {
        Step s(out, "mhc_collapse");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "hc").mirror(p, n_p, "dtype");
        return s.wire({ 0, 1, 2 });                 /* h, pre, x */
    }
    case 1: { Step s(out, "rmsnorm"); mirror_norm(s, p, n_p); return s.wire({ 2, 3, 4 }); }
    default: return RAD_E_NOTFOUND;
    }
}

/* ---- rad_gpu_fuse.h:1103-1120 verbatim: post-mix, collapse, norm in three steps. ---- */

extern "C" int hch_fuse_mhc_post_collapse_rmsnorm(const RadParam* p, int n_p, uint64_t present,
                                                  int step, RadFuseStep* out) {
    if (!out) return RAD_E_INVAL;
    if (pi(p, n_p, "M") <= 0 || pi(p, n_p, "n") <= 0) return RAD_E_UNSUPPORTED;
    switch (step) {
    case 0: {
        Step s(out, "mhc_post");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "hc").mirror(p, n_p, "dtype");
        return s.wire({ 0, 1, 2, 3, 4 });           /* x, h, post, comb, out */
    }
    case 1: {
        Step s(out, "mhc_collapse");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "hc").mirror(p, n_p, "dtype");
        return s.wire({ 4, 5, 6 });                 /* out, pre, xc */
    }
    case 2: { Step s(out, "rmsnorm"); mirror_norm(s, p, n_p); return s.wire({ 6, 7, 8 }); }
    default: return RAD_E_NOTFOUND;
    }
}