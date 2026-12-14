/* r3dx_rows.cpp -- the row table and the plugin's exports. Pure host C++: no HIP, no device
 * code, so the table compiles and can be inspected without ROCm (r3dx_selftest dlopens the
 * built .so and cross-checks it).
 *
 * The structure mirrors libr3d's r3d_rows.cpp exactly: constraint tables -> kKernels[] ->
 * plugin_schemas() -> the extern "C" exports -> kInfo -> rad_plugin_open's KFD test. A sibling
 * adding a kernel touches the STUB row of its op and nothing else here (see the stub block).
 */

#include "r3dx.h"

#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "rad_row_macros.h"

#include <dirent.h>
#include <cstdio>
#include <cstring>
#include <string>

/* The build's real target list, injected by CMakeLists.txt as a compile definition (libr3d's
 * R3D_BUILD_TARGET, same idiom). rad_plugin_info's build_target must name the devices this
 * build's code objects run on: the loader warns once when a plugin claims a card the list does
 * not cover (core/plugin/loader.cpp, target_covers). The fallback is the whole family, so a
 * hand hipcc build still claims something honest. */
#ifndef R3DX_BUILD_TARGET
#define R3DX_BUILD_TARGET "gfx11"
#endif

/* Priority: same ladder as libr3d (r3d_plugin.h's R3D_PRIO_ONLY = 50), spaced by tens so a
 * sibling can slot a tuned row ABOVE a default one. Within one plugin higher wins and ties
 * break on declaration order -- so the real rmsnorm row is declared first and wins its op
 * against any future same-priority row here. Across plugins the hierarchy decides: rank
 * libr3dx BEFORE libr3d/libgeneric in --kernels for its rows to shadow theirs (file-name order
 * would put libr3d first: 'libr3d.so' < 'libr3dx.so'). */
enum { R3DX_PRIO_ONLY = 50 };

/* The stub launcher. Every planned fusion op gets its row NOW -- the schema subset below then
 * locks all twelve schemas in hierarchy order, and the row's prose, family and constraint
 * tables are already written -- and a real launch when its kernel lands. A stub is INERT by
 * design: its constraint key "r3dx_stub" is a key no schema declares, and a constraint on a
 * key the geometry does not have simply never holds (rad_builder.cpp), so no band selects a
 * stub and rad-kbench never runs it. Had one been selected it would return RAD_E_UNSUPPORTED
 * and abort the step -- there is no fall-through at runtime, so inert is the only honest
 * placeholder. */
extern "C" int r3dx_stub_launch(const RadArgs* a, RadStream s) {
    (void)a; (void)s;
    return RAD_E_UNSUPPORTED;
}

namespace {

/* ================================================================== constraint tables */

/* The rmsnorm row mirrors libgeneric's cAttnUmt5 (libgeneric/gen_rows.cpp): one IN on `dtype`.
 * A constraint is a necessary condition, not a promise about the tensors -- the shim checks
 * each operand's dtype and refuses what it does not serve (RAD_E_DTYPE / RAD_E_INVAL). */
const RadConstraint cRmsnormBf16[] = { C_IN("dtype", "bf16") };

/* The inert-stub constraint (see r3dx_stub_launch above). A sibling landing a kernel replaces
 * it with the row's real constraints and swaps r3dx_stub_launch for the shim. */
const RadConstraint cStub[] = { C_EQ("r3dx_stub", 1) };

/* ================================================================== the row table */

const RadKernelInfo kKernels[] = {

    /* == the example unit: a REAL kernel, judged by rad-kbench =====================
     *
     * Ranked ahead of libgeneric's rmsnorm_bf16 (this row shadows it for every dtype=bf16
     * band) and ahead of libref's oracle row. The fixture's 50 rmsnorm cases are the proof
     * the loop closes: row -> selection -> launch -> judged against libref's recorded answers
     * at 4e-3 rel-L2 (tools/kbench_core.cpp's rmsnorm tolerance). */
    ROW_DEV_NOTUNE("rmsnorm_bf16", "rmsnorm", "norm",
        "root-mean-square norm with an optional gain: y = x * rsqrt(mean(x^2)+eps) * (w+wadd) "
        "* mult, one workgroup per row, two passes over the row (sum of squares, then scale "
        "and store)",
        "any M, any n; pitched rows (the row pitch in elements is an explicit argument); "
        "n <= 256 runs one wave, else 256 threads (libr3d's row_threads policy)",
        "bf16 y; x bf16 or f32; gain bf16 or f32 or absent; f32 sum of squares, f32 wadd, "
        "f32_to_bf16 only at the store",
        R3DX_PRIO_ONLY, cRmsnormBf16,
        r3dx_rad_rmsnorm,      /* launch   */
        nullptr,               /* scratch  */
        nullptr,               /* layout   */
        nullptr,               /* relayout */
        r3dx_shape_rmsnorm,    /* opd_shape */
        nullptr),              /* unrelayout */

    /* == the planned fusions: STUB rows ============================================
     *
     * To land a kernel, in this order:
     *   1. write <op>.hip -- kernel -> launcher -> shim, copied from r3dx_rmsnorm.hip;
     *   2. add the unit to CMakeLists.txt's R3DX_HIP_SOURCES;
     *   3. declare the shim + shape-hook prototypes in r3dx.h;
     *   4. replace cStub with the row's real constraints, r3dx_stub_launch with the shim,
     *      and fill in the prose below (the schema's own doc strings are the source).
     * The schema-subset registration below needs no edit: it walks the rows. */
    ROW_DEV_NOTUNE("mhc_post_collapse_rmsnorm", "mhc_post_collapse_rmsnorm", "norm",
        "STUB -- the hyper-connection post-collapse mix and the rmsnorm that follows it in one "
        "launch (rank 1: the model's biggest fusion, ~243 launches/fwd).",
        "reserved: x/h/post/comb/pre in, xc/w/y per the schema; any M, n, hc, eps",
        "reserved: bf16 in/out, f32 reduction",
        R3DX_PRIO_ONLY, cStub, r3dx_stub_launch,
        nullptr, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("moe_gather_inv", "moe_gather_inv", "moe",
        "STUB -- the routed-expert gather and its inverse scatter (y_expert -> y through "
        "expert_w / shared / shared_gate), one launch.",
        "reserved: any M, n, top_k; act optional",
        "reserved: dtype per the schema's dtype parameter",
        R3DX_PRIO_ONLY, cStub, r3dx_stub_launch,
        nullptr, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("moe_scatter_inv", "moe_scatter_inv", "moe",
        "STUB -- token -> expert routing in one pass: sorted_tok, expert_offset, expert_count "
        "and the inverse, from expert_ids at expert_base.",
        "reserved: any M, n_expert, top_k; protect optional",
        "reserved: int index planes, dtype per the schema",
        R3DX_PRIO_ONLY, cStub, r3dx_stub_launch,
        nullptr, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("gemm_nt_q_multi", "gemm_nt_q_multi", "gemm",
        "STUB -- the N0..N4 grouped GEMM of the hyper-connection heads against one quantised "
        "activation, one launch (rank 3: ~280 launches/fwd).",
        "reserved: any M, K, group; N1..N4/src0..src4 optional",
        "reserved: bf16/fp8 activations, w4a16-class weights per the schema",
        R3DX_PRIO_ONLY, cStub, r3dx_stub_launch,
        nullptr, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("rmsnorm_ihc_junction", "rmsnorm_ihc_junction", "norm",
        "STUB -- rmsnorm -> hyper-connection junction -> next-block norm fused across the "
        "junction: a, b, post, h, fn/scale/base -> xn/y/x/xq/xs in one launch.",
        "reserved: any M, n, hc, rows, eps; tail/group optional",
        "reserved: bf16 in/out, f32 reduction",
        R3DX_PRIO_ONLY, cStub, r3dx_stub_launch,
        nullptr, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("ihc_pre", "ihc_pre", "hc",
        "STUB -- the hyper-connection pre-mix: h with fn/scale/base -> x (+ optional post).",
        "reserved: any M, n, hc, rows, eps, post_mag",
        "reserved: bf16 in/out, f32 reduction",
        R3DX_PRIO_ONLY, cStub, r3dx_stub_launch,
        nullptr, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("ihc_post", "ihc_post", "hc",
        "STUB -- the hyper-connection post-mix: y + post folded back into h, one launch.",
        "reserved: any M, n, hc",
        "reserved: bf16 in/out, f32 reduction",
        R3DX_PRIO_ONLY, cStub, r3dx_stub_launch,
        nullptr, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("dflash_conv_add_rmsnorm", "dflash_conv_add_rmsnorm", "dflash",
        "STUB -- the MTP drafter's depthwise causal conv + residual add + rmsnorm in one launch "
        "(rank 7: x7).",
        "reserved: any T, hidden_size, taps, group_size, NG, block_size, eps",
        "reserved: bf16 in/out, f32 reduction",
        R3DX_PRIO_ONLY, cStub, r3dx_stub_launch,
        nullptr, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("dflash_conv_had_quant_i8g", "dflash_conv_had_quant_i8g", "dflash",
        "STUB -- the drafter's depthwise causal conv + Hadamard + grouped int8 quantisation in "
        "one launch (rank 7: x7).",
        "reserved: any T, hidden_size, taps, group_size, NG, block_size, group",
        "reserved: bf16 in, i8 q + f32/bf16 scales out",
        R3DX_PRIO_ONLY, cStub, r3dx_stub_launch,
        nullptr, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("attn_paged_gate_quant", "attn_paged_gate_quant", "attn",
        "STUB -- paged attention with an output gate and activation quantisation in one launch "
        "(rank 8: x11).",
        "reserved: any q_len, head_dim, gqa, block_size; causal/window/max_ctx/n_head optional",
        "reserved: q/kv dtypes per the schema, act optional",
        R3DX_PRIO_ONLY, cStub, r3dx_stub_launch,
        nullptr, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("gate_quant_fp8", "gate_quant_fp8", "quant",
        "STUB -- gate * x quantised to fp8 with group scales, plus the bf16 out plane, one "
        "launch (rank 8: x11).",
        "reserved: any M, n, group; act/x_groups optional",
        "reserved: fp8_e4m3 q, bf16 out_bf16",
        R3DX_PRIO_ONLY, cStub, r3dx_stub_launch,
        nullptr, nullptr, nullptr, nullptr, nullptr),
};

/* ================================================================== the schema subset */

/* Every row's op is looked up in the canonical 446-op table (abi/rad_op_schemas.h) and the
 * subset is re-emitted in canonical order: the plugin declares the twelve schemas it serves,
 * and the first plugin in hierarchy order to declare an op locks its schema. All twelve come
 * from the same table the engine uses, so a duplicate declaration across plugins is the SAME
 * schema and never a conflict (loader.cpp: same-shape re-declaration is expected). */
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

/* Every libr3dx row is stateless -- no init/fini, no per-instance state -- so every row is
 * concurrent (libr3d answers 0 for its stateful rows through a kStateful[] list; the list
 * would be empty here). */
extern "C" int rad_kernel_concurrent(int i) { return rad_kernel_at(i) ? 1 : 0; }

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr3dx",
    "0.1.0",
    "the RDNA3 (gfx1100) drop-in fusion plugin: the rmsnorm example unit, plus stub rows for "
    "the planned qwen4 hyper-connection MoE fusions -- their schemas lock in hierarchy order "
    "and their rows carry prose, family and constraint tables, so a sibling lands a kernel by "
    "swapping a stub's launch and constraints, never by touching the table's shape",
    R3DX_BUILD_TARGET,
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }

/* rad_plugin_open: the KFD test, copied from libr3d (r3d_rows.cpp). open must not initialise a
 * runtime, so the test reads the KFD topology rather than asking one: /sys/class/kfd/kfd/
 * topology/nodes, each node's properties, accept when any node reports gfx_target_version in
 * [110000, 120000) -- the gfx11 family. KFD lists only the cards the process may open, so a
 * container without /dev/kfd sees the CPU node alone; with no topology at all there is no card
 * and the library declines. Without this, a tool that resolves kernels without the loader's
 * code-object check would rank libr3dx's rows ahead of a card that cannot run them. */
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