/* r3dx_rows.cpp -- libr3dmoe's row table and exports: the MoE inverted-index pair and the two
 * multi-GEMM rows. Pure host C++ (no ROCm), in the shape of source/libr3d/r3d_rows.cpp's tail:
 * the row table, the schema subset built from it, the query exports and the identity exports.
 *
 * Four rows, four ops, all declared only here (R3DX_PRIO_ONLY): the engine resolves each op
 * against this plugin's rows or falls through to libref; nothing here shadows a libr3d row, so
 * the hierarchy order between libr3d and libr3dmoe is free.
 *
 * The four ops are already in the canonical 446-op schema table (installed rad_op_schemas.h), so
 * the schema subset is built from it -- the plugin declares no schemas of its own. */

#include "r3dx_plugin.h"

#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "rad_row_macros.h"

#include <dirent.h>
#include <cstdio>
#include <cstring>
#include <string>

/* CMake defines this to the build's gfx11 targets (kernels/moe/CMakeLists.txt); the fallback is
 * for a bare syntax check, where the family spelling is the honest answer. */
#ifndef R3DX_BUILD_TARGET
#define R3DX_BUILD_TARGET "gfx11"
#endif

/* -- the tuned-config readers the vendored single-op shims call ------------------------------
 *
 * r3d_args.h declares them and r3d_rows.cpp defines them there. This plugin declares no
 * tunables, so the engine appends no tuned keys and every config is the row's constant: wv 0
 * (the kernel's default eight waves), sk 0 (pick_sk's ladder), kb 0, nt 0, impl 0 (the dot2
 * path -- the WMMA arm is not vendored). A shim reading a key the engine never appended takes
 * the fallback, which is what the vendored units were built against. */
extern "C" void r3d_cfg_gemm(const RadArgs* a, R3dGemmCfg* c) {
    (void)a;
    c->wv = 0; c->sk = 0; c->kb = 0; c->nt = 0; c->impl = 0;
}

/* -- the constraints --------------------------------------------------------------------------
 *
 * The same bands as the rows this slice replaces (libr4d's moe_scatter_inv_i32,
 * moe_gather_inv_bf16, gemm_i8a8_multi_m16 and gemm_bf16_nt_multi), with the two differences
 * the vendored kernels carry: the gather's top_k <= 64 is the LDS slot table's cap, enforced at
 * runtime (kGatherSlots) exactly as libr3d's moe_gather enforces it, so the constraint matches
 * cMoeGather; and the i8 multi stages one 128 group, so group 128 is a constraint, not the
 * single-op row's 128/256 choice (the 256 arm has no slice-table form here). */
static const RadConstraint cMoeScatterInv[] = {
    C_GE("n_expert", 1), C_LE("n_expert", 512), C_GE("top_k", 1),
};
static const RadConstraint cMoeGatherInv[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("top_k", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cGemmNtQMultiI8[] = {
    C_GE("M", 1), C_LE("M", 16), C_DIV("K", 128), C_DIV("N0", 16), C_EQ("group", 128),
    C_IN("dtype", "i8a8 i8a8h"),
};
/* inert: a key no schema declares -> the row registers its schema but never claims a band and
 * never demands a stored form (the skeleton's r3dx_stub trick). Kept for the unpark below. */
static const RadConstraint cGemmNtQMultiI8Parked[] = { C_EQ("r3dx_parked", 1) };
static const RadConstraint cGemmNtMulti[] = {
    C_GE("M", 1), C_DIV("K", 16), C_GE("N0", 1), C_IN("dtype", "bf16"),
};

static const RadKernelInfo kKernels[] = {
    /* moe_scatter_inv: the stable counting sort, also writing every slot's row in the sort. The
     * inverse table is what moe_gather_inv reads, so the scatter + gather pair pays the sort
     * once instead of sort + scan. */
    ROW_DEV_NOTUNE("moe_scatter_inv_i32", "moe_scatter_inv", "moe",
                   "moe_scatter's stable counting sort, also writing every slot's row in the sort",
                   "n_expert <= 512; one launch at M*top_k <= 1024 and three above it",
                   "i32 throughout", R3DX_PRIO_ONLY, cMoeScatterInv,
                   r3dx_rad_moe_scatter_inv, r3d_rad_moe_scatter_scratch,
                   nullptr, nullptr, nullptr, nullptr),

    /* moe_gather_inv: the gather over that table -- the sort's slot record read straight, no
     * prepass -- with the shared-expert arm (operands 3 and 4) folded into the same launch. */
    ROW_DEV_NOTUNE("moe_gather_inv_bf16", "moe_gather_inv", "moe",
                   "moe_gather over the slot table moe_scatter_inv wrote: no prepass and no scan "
                   "of the sort; the optional shared arm adds shared[t,c] * act(gate[t]) in the "
                   "same launch",
                   "any M and n with top_k <= 64, the LDS-cached slot table; one block a token",
                   "bf16 in and out, f32 or bf16 routing weights", R3DX_PRIO_ONLY, cMoeGatherInv,
                   r3dx_rad_moe_gather_inv, nullptr, nullptr, nullptr, nullptr, nullptr),

    /* gemm_nt_q_multi: up to five int8 linears at one M and K in ONE launch, one 128-column
     * tile of one slice's weight per block, the group law of gemm_nt_q_i8a8 per slice. Each
     * slice's bytes are that linear's.
     *
     * PARKED 2026-12-14 (IQ8R boot): under IQ8R weights this row's geometry matches the same
     * attn gemm bands as libr3d's gemm_nt_q_i8a8_halo_m16, but the two rows want DIFFERENT
     * stored forms of one weight ('(as it is)' here vs halo's 'r4d.i8h.w.frag64' relayout) and
     * a weight is stored once -> the declare phase stopped startup ("no model started"). The
     * row is dormant anyway: the graph issues gemm_nt_q singles, never gemm_nt_q_multi. Parked
     * via an inert constraint: schema still registers, no band claimed, no stored form demanded.
     * Unpark = swap cGemmNtQMultiI8Parked back to cGemmNtQMultiI8 when the graph names the op
     * or the row merges into libr3d, where halo's relayout hook can cover the whole range. */
    ROW_DEV_NOTUNE("gemm_i8a8_multi_m16", "gemm_nt_q_multi", "gemm",
                   "[PARKED 2026-12-14: IQ8R stored-form collision with libr3d's halo row; "
                   "see cGemmNtQMultiI8Parked] "
                   "up to five gemm_nt_q at dtype i8a8 in one launch: a block a 128-column tile "
                   "of one slice's weight, eight waves a 16-column tile each, the group law of "
                   "gemm_nt_q_i8a8 per slice; each slice's bytes are that linear's",
                   "M <= 16; K a multiple of 128; each N a multiple of 16; every y 16-byte aligned",
                   "gemm_nt_q_i8a8's: i8 A with an f32 scale per (row, 128 K), i8 W with a bf16 "
                   "scale per ROW per 128 K, bf16 C", R3DX_PRIO_ONLY, cGemmNtQMultiI8Parked,
                   r3dx_rad_gemm_i8a8_multi, nullptr, nullptr, nullptr, nullptr, nullptr),

    /* gemm_nt_multi: up to three bf16 gemm_nt at one M and K in one engine call; each slice runs
     * the row a single gemm_nt would select for its N at this M, so each slice's bytes are that
     * gemm_nt's. */
    ROW_DEV_NOTUNE("gemm_bf16_nt_multi", "gemm_nt_multi", "gemm",
                   "up to three gemm_nt over one or two activations at one M and K in one engine "
                   "call; each slice runs the row a single gemm_nt would select for its N at this "
                   "M, so each slice's bytes are that gemm_nt's",
                   "M >= 1; K%16; N0, N1, N2 runtime; bf16",
                   "bf16 A / W / C, fp32 accumulate; each slice's bytes are that gemm_nt's",
                   R3DX_PRIO_ONLY, cGemmNtMulti,
                   r3dx_rad_gemm_nt_multi, r3dx_rad_gemm_nt_multi_scratch,
                   nullptr, nullptr, nullptr, nullptr),
};

/* -- the schema subset and the query exports -------------------------------------------------- */

static const RadKernelSchemaSubset& plugin_schemas(void) {
    static const RadKernelSchemaSubset sub =
        rad_build_kernel_schema_subset(kKernels, (int)(sizeof kKernels / sizeof kKernels[0]));
    return sub;
}

extern "C" int rad_kernel_schema_count(void) { return plugin_schemas().count; }

extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const RadKernelSchemaSubset& sub = plugin_schemas();
    if (i < 0 || i >= sub.count) return nullptr;
    return sub.items[i];
}

extern "C" int rad_kernel_count(void) {
    return (int)(sizeof kKernels / sizeof kKernels[0]);
}

extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    if (i < 0 || i >= rad_kernel_count()) return nullptr;
    return &kKernels[i];
}

extern "C" int rad_kernel_concurrent(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    /* Every row here touches nothing but its operands and the scratch it was handed: the sort's
     * tile counts, the gather's LDS slot table and the split-K partials are all per-launch, so
     * the engine may overlap any two of these calls. */
    return 1;
}

extern "C" int rad_kernel_collective(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    /* Keyed on the init, as libr3d's is: a row is collective when its init builds the exchange
     * buffer. None of these does -- the sort's tile counts are per-launch scratch, not a
     * cross-block buffer -- so no row here is a collective. */
    return (k && k->init) ? 1 : 0;
}

extern "C" int rad_kernel_chain(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    (void)k;
    /* No row here has a chained form: every launch is a plain kernel on the engine's queue
     * (r3dh_chain.h is libr3d's, not this plugin's), so the queue keeps its barrier. */
    return 0;
}

/* -- the identity exports ---------------------------------------------------------------------- */

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr3dmoe",
    "0.1.0",
    "the RDNA3 MoE and multi-GEMM slice: the inverted-index MoE scatter and gather (the stable "
    "counting sort plus the slot table's read-back, the shared-expert gate folded into the "
    "gather), up to five int8 linears at one M and K in one launch over the stored weights, and "
    "up to three bf16 gemm_nt at one M and K in one engine call",
    R3DX_BUILD_TARGET,
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }

RAD_PLUGIN_ABI_LAYOUT_EXPORT

extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }

/* This plugin declares every op it serves; nothing falls back to the generic library behind it. */
extern "C" int rad_plugin_uses_generic(void) { return 0; }

/* The test reads the KFD topology (gfx_target_version 110000..119999 is the gfx11 family) rather
 * than asking a runtime, which open must not initialise. KFD lists only the cards the process may
 * open, so a container without /dev/kfd sees the CPU node alone; with no topology at all there is
 * no card, and the library declines too. */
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
