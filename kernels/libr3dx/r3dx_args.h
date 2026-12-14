/* r3dx_args.h -- how a libr3dx entry point reads its arguments.
 *
 * Vendored subset of libr3d's r3d_args.h (the operand/parameter helpers + refusal tracing). An
 * entry point takes `(const RadArgs*, RadStream)` and returns a status, the RadLaunchFn contract;
 * there is no adapter layer.
 *
 * Nothing here includes r3dx_common.h or HIP, so host translation units (the row table, the shape
 * hooks) can include it and compile without ROCm.
 */
#ifndef R3DX_ARGS_H
#define R3DX_ARGS_H

#include "rad_abi.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

/* ================================================================== parameter access
 *
 * Forwards to rad_abi.h's static inline helpers under libr3dx's names. */
static inline int r3dx_geti(const RadArgs* a, const char* k, long long* out) {
    return rad_args_geti(a, k, out);
}

static inline long long r3dx_geti_or(const RadArgs* a, const char* k, long long dflt) {
    return rad_args_geti_or(a, k, dflt);
}

static inline const char* r3dx_gets(const RadArgs* a, const char* k) {
    return rad_args_gets(a, k);
}

/* A float parameter is RAD_P_F64, so the step path reads `dval` without strtod. Deliberately laxer
 * than rad_args_getf_or: string and integer forms are accepted because a tool or selftest may call
 * a launch directly, with no declare to enforce the type. */
static inline double r3dx_getf(const RadArgs* a, const char* k, double dflt) {
    if (!a || !k) return dflt;
    for (int i = 0; i < a->n_p; ++i) {
        if (!a->p[i].key || std::strcmp(a->p[i].key, k) != 0) continue;
        if (a->p[i].kind == RAD_P_F64) return a->p[i].dval;
        if (a->p[i].kind == RAD_P_INT) return (double)a->p[i].ival;
        if (a->p[i].kind == RAD_P_STR && a->p[i].sval && a->p[i].sval[0]) {
            char* end = nullptr;
            const double v = std::strtod(a->p[i].sval, &end);
            return (end && end != a->p[i].sval) ? v : dflt;
        }
        return dflt;
    }
    return dflt;
}

/* Same, off a bare RadParam list (init() and the layout hooks). */
static inline long long r3dx_pgeti_or(const RadParam* p, int n_p, const char* k, long long dflt) {
    return rad_param_geti(p, n_p, k, dflt);
}

static inline const char* r3dx_pgets(const RadParam* p, int n_p, const char* k) {
    return rad_param_gets(p, n_p, k, nullptr);
}

/* ================================================================== operand access
 *
 * An absent optional operand has a null RadTensor.data (rad_abi.h). For a required operand the
 * caller turns null into RAD_E_INVAL: it is an issue bug, not a shape the kernel declines. */
static inline const RadTensor* r3dx_opt(const RadArgs* a, int i) { return rad_arg_in(a, i); }

/* Whether an optional operand is present. The engine passes an unbound optional operand as a
 * descriptor with null `data`, so a bare `if (t)` is wrong. Every test of an optional operand
 * goes through here. */
static inline bool r3dx_has(const RadTensor* t) { return t && t->data; }

static inline const void* r3dx_p(const RadTensor* t) { return t ? t->data : nullptr; }
static inline void* r3dx_wp(const RadTensor* t) { return t ? t->data : nullptr; }
static inline long r3dx_addr(const RadTensor* t) { return t ? (long)(uintptr_t)t->data : 0L; }

static inline long long r3dx_dim(const RadTensor* t, int i) {
    if (!t || i < 0 || (uint32_t)i >= t->rank) return 0;
    return t->shape[i];
}

static inline long long r3dx_numel(const RadTensor* t) { return rad_tensor_numel(t); }

/* [rows..., K] flattened to (M, K). Every per-row kernel owns whole rows (one workgroup per row),
 * so the leading axes are only a row count. */
static inline int r3dx_rows_of(const RadTensor* t, long long* M, long long* K) {
    if (!t || t->rank < 1) return RAD_E_SHAPE;
    *K = t->shape[t->rank - 1];
    *M = 1;
    for (uint32_t i = 0; i + 1 < t->rank; ++i) *M *= t->shape[i];
    return (*M >= 1 && *K >= 1) ? RAD_OK : RAD_E_SHAPE;
}

/* Dense row-major over the whole tensor. Entry points take at most one pitch, so everything else
 * must be tight, and the shim checks it. */
static inline int r3dx_contig(const RadTensor* t) { return rad_tensor_is_contiguous(t); }

/* Contiguous in every axis but the leading one, whose stride is the row pitch the launcher takes
 * as an explicit argument. Returns the pitch in elements, or -1. */
static inline long long r3dx_row_pitch(const RadTensor* t) {
    if (!t || t->rank == 0) return -1;
    if (t->rank == 1) return 1;
    long long acc = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != acc) return -1;
        acc *= t->shape[i];
    }
    return t->stride[0];
}

/* [rows..., n] read as (rows, n): the leading axes are a row count and only the last is
 * structural. Returns the pitch in elements, or -1. A column slice is refused: the trailing axes
 * must cover the whole row. */
static inline long long r3dx_rows_pitch(const RadTensor* t, long long n, long long* rows) {
    if (!t || t->rank < 1 || n <= 0) return -1;
    const long long nel = rad_tensor_numel(t);
    if (nel % n) return -1;
    *rows = nel / n;
    if (t->rank == 1) return n;
    if (t->shape[t->rank - 1] == n) {
        if (t->stride[t->rank - 1] != 1) return -1;
        return t->rank >= 2 ? t->stride[t->rank - 2] : n;
    }
    if (rad_tensor_is_contiguous(t)) return n;
    long long trail = 1;
    for (int i = 1; i < (int)t->rank; ++i) trail *= t->shape[i];
    return trail == n ? r3dx_row_pitch(t) : -1;
}

/* 16-byte alignment, needed by every kernel that loads a dword pair per lane. The kernels do not
 * check it, so the shim does. */
static inline int r3dx_aligned(const void* p, unsigned bytes) {
    return p ? (((uintptr_t)p & (uintptr_t)(bytes - 1)) == 0) : 1;
}

/* ================================================================== which check refused
 *
 * A shim refuses in many places with the same few codes. R3DX_NO() wraps a refusal and, when
 * RAD_R3DX_TRACE is set to a value other than "0", prints "[r3dx] file:line refused -> code" to
 * stderr. The variable is read once and cached. */
static inline int r3dx_trace_on(void) {
    static int on = -1;
    if (on < 0) { const char* e = std::getenv("RAD_R3DX_TRACE"); on = (e && *e && *e != '0'); }
    return on;
}
static inline int r3dx_refused(int code, const char* file, int line) {
    if (r3dx_trace_on()) std::fprintf(stderr, "[r3dx] %s:%d refused -> %d\n", file, line, code);
    return code;
}
#define R3DX_NO(code) r3dx_refused((code), __FILE__, __LINE__)

/* Under RAD_R3DX_TRACE, prints a refused descriptor's dtype, rank, shape, strides and data pointer. */
static inline void r3dx_trace_desc(const char* what, const RadTensor* t) {
    if (!r3dx_trace_on()) return;
    if (!t) { std::fprintf(stderr, "[r3dx] %s: (absent)\n", what); return; }
    std::fprintf(stderr, "[r3dx] %s: dtype %u rank %u shape [", what, t->dtype, t->rank);
    for (int i = 0; i < (int)t->rank; ++i) std::fprintf(stderr, "%s%lld", i ? "," : "", (long long)t->shape[i]);
    std::fprintf(stderr, "] stride [");
    for (int i = 0; i < (int)t->rank; ++i) std::fprintf(stderr, "%s%lld", i ? "," : "", (long long)t->stride[i]);
    std::fprintf(stderr, "] data %p\n", t->data);
}

/* ================================================================== dtype helpers
 *
 * A row's `dtype` constraint is a necessary condition, not a promise about the tensors, so the
 * shim tests each operand's dtype with these. */
static inline int r3dx_is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }
static inline int r3dx_is_f16(const RadTensor* t) { return t && t->dtype == RAD_F16; }
static inline int r3dx_is_f32(const RadTensor* t) { return t && t->dtype == RAD_F32; }
static inline int r3dx_is_i32(const RadTensor* t) { return t && t->dtype == RAD_I32; }
static inline int r3dx_is_i64(const RadTensor* t) { return t && t->dtype == RAD_I64; }
static inline int r3dx_is_fp8(const RadTensor* t) {
    return t && (t->dtype == RAD_F8E4M3 || t->dtype == RAD_F8E5M2);
}
static inline int r3dx_is_e4m3(const RadTensor* t) { return t && t->dtype == RAD_F8E4M3; }
static inline int r3dx_is_i8(const RadTensor* t) { return t && t->dtype == RAD_I8; }
static inline int r3dx_is_u8(const RadTensor* t) { return t && t->dtype == RAD_U8; }

/* The dtype name a row's constraint table carries, for a shim that must match a string parameter
 * against an operand. */
static inline int r3dx_dt_named(uint32_t dt, const char* name) {
    if (!name) return 0;
    if (!std::strcmp(name, "bf16")) return dt == RAD_BF16;
    if (!std::strcmp(name, "f16") || !std::strcmp(name, "fp16")) return dt == RAD_F16;
    if (!std::strcmp(name, "f32") || !std::strcmp(name, "fp32")) return dt == RAD_F32;
    if (!std::strcmp(name, "fp8_e4m3") || !std::strcmp(name, "e4m3")) return dt == RAD_F8E4M3;
    if (!std::strcmp(name, "fp8_e5m2") || !std::strcmp(name, "e5m2")) return dt == RAD_F8E5M2;
    if (!std::strcmp(name, "i8") || !std::strcmp(name, "int8")) return dt == RAD_I8;
    return 0;
}

/* ================================================================== libr3dx's constants */
enum {
    R3DX_WAVE = 32,
    /* The activation quantiser's group: the width a scale covers along n. */
    R3DX_ACT_GROUP = 128,
    /* Block-scaled fp8, on both axes: the checkpoint's weight_block_size. */
    R3DX_FP8_BLOCK = 128,
};

/* The dtype codes a C launcher takes: a runtime value for the ops that are one kernel over several
 * dtypes (cast, fill, dequant) and a template argument everywhere else. libr3d's own codes, not
 * rad_types.h's RAD_DT_*; every shim translates. */
enum {
    R3DX_DT_BF16 = 0,
    R3DX_DT_F16  = 1,
    R3DX_DT_F32  = 2,
    R3DX_DT_N    = 3,    /* no operand: gain 1, etc. */
};

#endif  /* R3DX_ARGS_H */
