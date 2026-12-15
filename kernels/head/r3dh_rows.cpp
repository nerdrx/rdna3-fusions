/* r3dh_rows.cpp -- the head slice's row table and identity exports.
 *
 * One row: the MTP draft head's vocabulary projection (gemm_nt_q, dtype w2a8, N = 248320,
 * K = 2048, one launch per decode step) as a lane-parallel GEMV -- the family's missing arm.
 * The live graph (2026-12-15) resolves the head's band to libhalo's WMMA tile row
 * (gemm_nt_q_w2a8_halo, priority 75); this row declares the same legality over the same band
 * (M <= 9, the band's own range_hi) at a priority above it, in a plugin that loads first, so
 * the resolver can select the GEMV arm at M = 1 -- and rdh_head_smoke measures the two arms on
 * identical weight bytes either way (see README.md).
 *
 * The export set mirrors kernels/moe/r3dx_rows.cpp: the loader reads rad_plugin_abi_version,
 * rad_plugin_info and rad_kernel_*, and opens the library only if rad_plugin_open finds a gfx11
 * topology it may drive.
 */
#include "r3dh_plugin.h"

#include "rad_abi_layout.h"  /* RAD_PLUGIN_ABI_LAYOUT_EXPORT */
#include "rad_op_schemas.h"  /* RadKernelSchemaSubset, rad_build_kernel_schema_subset */

#include <dirent.h>
#include <cstdio>
#include <cstring>
#include <string>

/* The launch shim (rdh_gemv_w2a8.hip). */
extern "C" int rdh_rad_gemv_w2a8(const RadArgs* a, RadStream s);

/* The layout hooks: rad_gpu_layout.h's w2a8 block, generated with this slice's prefix
 * (r3dh_layout.cpp) -- the same generated functions libhalo's WMMA row uses under its own
 * prefix, hence the same tags, dtypes and stored bytes: the two arms read identical weights. */
extern "C" int rdh_rad_layout_w2a8(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                   const int* sel, const RadTensor* pl, int n, RadLayout* out);
extern "C" int rdh_rad_relayout_w2a8(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                     const int* sel, const RadTensor* pl, int n, void* dst,
                                     int64_t dst_bytes);

/* The head's band. The same legality as libhalo's WMMA row (source/libr3d's cGemmW2A8Halo:
 * fragment-order codes, one packed block per 128 K, int8 activations with an f32 per-row
 * scale), capped at the range the head's band declares -- range_hi = 9 in the live graph, and
 * the band resolves at its hi, so a row that declines M = 9 never fires. M <= 8 runs as one
 * launch; M = 9 runs as two (8 rows, then the ninth) -- see the shim's dispatch note. */
static const RadConstraint cHeadG2A8[] = {
    C_DIV("K", 128), C_DIV("N", 16), C_EQ("group", 128), C_IN("dtype", "w2a8"),
    C_GE("M", 1), C_LE("M", 9) };

static const RadKernelInfo kKernels[] = {
ROW_DEV_NOTUNE("gemm_nt_q_w2a8_gemv", "gemm_nt_q", "gemm",
    "the MTP draft head's vocabulary projection at decode as a GEMV: one wave owns one 16-row "
    "weight tile, every lane streams its own 16 bytes of 2-bit codes straight to registers and "
    "the half-lane pair folds the group with one shuffle -- no LDS staging of the weight, no "
    "WMMA, no a_sum plane. The 2-bit codes decode in-lane by the (128 + code) f16 bias trick "
    "into v_dot2acc_f32_f16 pairs; the group's f16 scale and integer zero are applied once per "
    "128 K, in registers, on the WMMA row's own exact-integer f32 chain",
    "N a multiple of 16; K a multiple of 128; M <= 9, the head band's own range; the weight "
    "pre-permuted into fragment order (the same r4d.w2a8.frag.g128 codes and r4d.w2a8.sz.g128 "
    "scale dwords the WMMA row reads -- this slice's layout hooks are rad_gpu_layout.h's w2a8 "
    "block under this prefix); int8 A with an f32 per-row scale; bf16 C",
    "int8 A with an f32 per-row scale, unsigned 2-bit W with an f16 scale and integer zero per "
    "128 K, bf16 C; every group partial is an exact integer below 2^24 and the group sum, the "
    "f32 fmaf chain and the epilogue are the WMMA row's own, so the two arms agree bit for bit",
    RDH_PRIO_GEMV, cHeadG2A8,
    rdh_rad_gemv_w2a8, nullptr, rdh_rad_layout_w2a8, rdh_rad_relayout_w2a8),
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
    /* The row touches nothing but its operands: the activation staging and the group sums are
     * per-launch LDS, the accumulators per-lane registers -- the engine may overlap any two of
     * these calls (e.g. with the trunk's own gemms on another queue). */
    return 1;
}

extern "C" int rad_kernel_collective(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    /* Keyed on the init, as libr3d's is: a row is collective when its init builds the exchange
     * buffer. This one has no init -- every launch is self-contained on the engine's queue. */
    return (k && k->init) ? 1 : 0;
}

extern "C" int rad_kernel_chain(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    (void)k;
    /* No chained form: the launch is a plain kernel on the engine's queue, so the queue keeps
     * its barrier. (r3dh_chain.h is libr3d's, not this plugin's.) */
    return 0;
}

/* -- the identity exports ---------------------------------------------------------------------- */

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr3ahead",
    "0.1.0",
    "the RDNA3 w2a8 vocabulary-head slice: the MTP draft head's logits projection at M <= 9 as "
    "a lane-parallel GEMV over the same stored fragment-order bytes libhalo's WMMA tile row "
    "reads, with this slice's own layout hooks so the resolver sees one weight, two arms",
    R3DH_BUILD_TARGET,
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
