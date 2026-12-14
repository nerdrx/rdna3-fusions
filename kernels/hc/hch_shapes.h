/* hch_shapes.h -- the slice's RadShapeFn builder helpers.
 *
 * Ported from source/kernelcommon/rad_gpu_shapes.h's two branches: `opd`/`opd_idx`/`opd_none`/
 * `pick` and `RAD_SHAPE_PICK` from the no-prefix branch (:24-70), and `pi`/`dt_of`/`dt_par`/
 * `dt_act` from the RAD_SHAPES_PFX branch (:158-178). Single-card slice: one namespace, no
 * prefix macros -- `RAD_SHAPES_FN(pgets)` becomes hch_pgets (hch_args.h) directly, and the
 * `rad_kv_i4r.h` include the upstream needs for its i4r KV operands is dropped (no row here
 * takes one).
 *
 * Pure host C++ (zero GPU device code), internal linkage per TU: hch_rows.cpp is the only
 * consumer today; a .hip unit may include it if its shims grow geometry checks.
 */
#pragma once

#include "hch.h"
#include "hch_args.h"

#include <cstdint>
#include <cstring>

namespace hch_shapes {

/* A plain operand of up to four extents. A trailing 0 ends the shape; zero is never a legal
 * extent (`pick` refuses one), so it cannot be mistaken for a real one. */
static inline RadOpdDesc opd(uint32_t dt, int64_t d0, int64_t d1 = 0, int64_t d2 = 0,
                             int64_t d3 = 0) {
    RadOpdDesc d{};
    d.dtype     = dt;
    d.fill      = RAD_FILL_NORMAL;
    /* -1 is "draw"; set explicitly though the caller pre-initialises it. */
    d.idx_const = -1;
    const int64_t e[4] = { d0, d1, d2, d3 };
    for (int i = 0; i < 4 && e[i] != 0; ++i) d.shape[d.rank++] = e[i];
    return d;
}

/* An index operand. `idx_max` is the exclusive upper bound of the draw; 0 means the previous
 * operand's leading extent (the ABI default, right for a gather from the operand before it).
 * `konst >= 0` fills every element with that value. Always i32: every index the slice reads is
 * signed 32-bit, and the sampler's u32 spellings are the same bytes. */
static inline RadOpdDesc opd_idx(int64_t d0, int64_t d1, int64_t idx_max, int64_t konst = -1,
                                 uint32_t flags = 0) {
    RadOpdDesc d = opd((uint32_t)RAD_I32, d0, d1);
    d.fill      = RAD_FILL_INDEX;
    d.idx_max   = idx_max;
    d.idx_const = konst;
    d.flags     = flags;
    return d;
}

/* An optional operand this description does not pass. One entry per schema operand is still
 * emitted, so absence needs a spelling; to the ABI it means a null RadTensor. */
static inline RadOpdDesc opd_none() {
    RadOpdDesc d{};
    d.idx_const = -1;
    d.flags     = RAD_OPD_F_ABSENT;
    return d;
}

/* Hands out operand `operand` of a list after checking the whole list, so a geometry missing a
 * parameter declines every operand rather than describing a few and declining the rest. A
 * non-positive extent means a needed parameter was absent or zero: RAD_E_UNSUPPORTED, not
 * RAD_E_SHAPE, which would read as a tool bug. An index outside the list is a bug here or in the
 * schema, reported as RAD_E_SHAPE. */
static inline int pick(RadOpdDesc* out, int operand, const RadOpdDesc* list, int n) {
    if (!out || !list || n <= 0) return RAD_E_INVAL;
    for (int i = 0; i < n; ++i) {
        if (list[i].flags & RAD_OPD_F_ABSENT) continue;
        if (list[i].rank == 0 || list[i].rank > RAD_MAX_RANK) return RAD_E_UNSUPPORTED;
        for (uint32_t d = 0; d < list[i].rank; ++d)
            if (list[i].shape[d] <= 0) return RAD_E_UNSUPPORTED;
    }
    if (operand < 0 || operand >= n) return RAD_E_SHAPE;
    *out = list[operand];
    return RAD_OK;
}

/* `M` and other ranged parameters read as the band's bound, not any one step's row count:
 * rad_param_getdim reads a RAD_P_RANGE as its high bound. Unlike a RAD_P_INT-only reader it
 * accepts ranges and rejects a string spelling of an integer, because the shims read RAD_P_INT
 * only and describing a geometry the launch refuses would turn a skip into a failure. */
static inline int64_t pi(const RadParam* p, int n_p, const char* k, int64_t dflt = 0) {
    return (int64_t)rad_param_getdim(p, n_p, k, (long long)dflt);
}

/* The ABI's parser (static inline in rad_types.h), so the accepted spellings match libref's; a
 * local subset would refuse what libref accepts and show up as a slice gap. */
static inline uint32_t dt_of(const char* s) { return rad_dtype_parse(s); }

static inline uint32_t dt_par(const RadParam* p, int n_p, const char* key) {
    return dt_of(hch_pgets(p, n_p, key));
}

/* The activation element type. An unknown `dtype` is usually a quantisation scheme ("fp8a8",
 * "w4a8") rather than an element width, and activations are bf16 unless stated, so that is the
 * fallback; an invalid dtype would size a zero-byte buffer. */
static inline uint32_t dt_act(const RadParam* p, int n_p, const char* key) {
    const uint32_t dt = dt_par(p, n_p, key);
    return dt == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : dt;
}

}  /* namespace hch_shapes */

/* The hooks spell these bare, exactly as rad_gpu_shapes.h's consumers do. */
using hch_shapes::dt_act;
using hch_shapes::dt_of;
using hch_shapes::dt_par;
using hch_shapes::opd;
using hch_shapes::opd_idx;
using hch_shapes::opd_none;
using hch_shapes::pi;

/* rad_gpu_shapes.h:145's RAD_SHAPE_PICK, renamed. */
#define HCH_PICK(list) \
    return hch_shapes::pick(out, operand, (list), (int)(sizeof(list) / sizeof((list)[0])))
