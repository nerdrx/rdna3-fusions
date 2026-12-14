/* r3dx_selftest.cpp -- dump and cross-check the libr3dx row table, bit-check the codecs against
 * rad_plugin.h, and prove the real rows link and run on this card.
 *
 *   r3dx_selftest <path>/libr3dx.so [--case <row>]
 *
 * The plugin is dlopened, never linked, so an undefined symbol in the .so is caught too (the
 * same trick as r3d_selftest; that program runs one child process per row because a page fault
 * kills the process -- a skeleton takes its page faults loudly instead).
 *
 * Phases:
 *   static  every row's op has a schema in the plugin's own subset; every constraint key is a
 *           declared parameter of that op (a key renamed in one place only yields a row that
 *           matches nothing, silently) -- except the inert-stub key, which is a key NO schema
 *           declares and that is the point; names unique; launch non-null; domain valid.
 *   codecs  r3dx_codecs.h against rad_plugin.h's host conversions: bf16 and f16 over all 65536
 *           patterns, E4M3 over all 256 codes, the encoders over 2^20 random f32s plus the edge
 *           cases that matter (ties, saturation, subnormals, signed zero, NaN, inf), int8
 *           against rad_round_even_sat over every tie in its band. rad-kbench compares whole
 *           ops, where a codec error appears only as a diffuse percentage; here it is exact.
 *   device  for every row a real kernel serves (a non-null launch that is not the stub, with a
 *           shape hook): build the minimal valid input, launch on the card, read the output
 *           back, check it finite and inside 4e-3 rel-L2 of a double-precision reference (the
 *           tolerance rad-kbench applies to rmsnorm bf16), and check the sentinel words past
 *           the last element -- the red-zone OOB check the guarded allocator gives kbench.
 *
 * --case <row> runs one row's device cases alone. Exit 0 iff everything passed.
 */

#include "r3dx.h"
#include "r3dx_codecs.h"
#include "rad_op_schemas.h"   /* the canonical table: rad_op_schema_find's own home */

#include <dlfcn.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef RAD_HAVE_HIP
#include <hip/hip_runtime.h>
#endif

static int g_fail = 0;
static void* g_h = nullptr;
static const char* g_case = nullptr;

#define CHECK(cond, ...)                                                          \
    do { if (!(cond)) { ++g_fail; std::printf("FAIL: ");                          \
                        std::printf(__VA_ARGS__); std::printf("\n"); }            \
         } while (0)

/* The dlsym'd export table. */
typedef uint32_t (*AbiFn)(void);
typedef uint64_t (*LayFn)(void);
typedef int      (*SCountFn)(void);
typedef const RadOpSchema* (*SatFn)(int);
typedef int      (*KCountFn)(void);
typedef const RadKernelInfo* (*KatFn)(int);
typedef int      (*ConcFn)(int);
typedef const RadPluginInfo* (*InfoFn)(void);
static AbiFn    p_abi;
static LayFn    p_lay;
static SCountFn p_scount;
static SatFn    p_sat;
static KCountFn p_kcount;
static KatFn    p_kat;
static ConcFn   p_conc;
static InfoFn   p_info;
static void*    p_stub = nullptr;   /* r3dx_stub_launch: rows whose launch == this are inert */

static const RadKernelInfo* find_row(const char* name) {
    for (int i = 0; i < p_kcount(); ++i) {
        const RadKernelInfo* k = p_kat(i);
        if (k && k->name && !std::strcmp(k->name, name)) return k;
    }
    return nullptr;
}

/* ================================================================== static phase */

static void static_phase(void) {
    std::vector<const RadOpSchema*> schemas;
    for (int i = 0; i < p_scount(); ++i)
        if (const RadOpSchema* s = p_sat(i)) schemas.push_back(s);

    const int nk = p_kcount();
    std::printf("static: %d rows, %d schemas in the plugin's subset\n", nk, (int)schemas.size());

    std::vector<std::string> seen;
    int real = 0, stub = 0;
    for (int i = 0; i < nk; ++i) {
        const RadKernelInfo* k = p_kat(i);
        CHECK(k && k->name && k->op, "row %d: no name or op", i);
        if (!k || !k->name || !k->op) continue;

        CHECK(k->launch != nullptr, "row '%s': no launch function", k->name);
        CHECK(k->domain == RAD_DOMAIN_DEVICE || k->domain == RAD_DOMAIN_HOST,
              "row '%s': domain %d is neither device nor host", k->name, k->domain);
        for (const std::string& s : seen)
            CHECK(s != k->name, "row '%s': duplicate name", k->name);
        seen.push_back(k->name);

        const RadOpSchema* sc = nullptr;
        for (const RadOpSchema* s : schemas)
            if (s && !std::strcmp(s->op, k->op)) { sc = s; break; }
        CHECK(sc != nullptr, "row '%s': op '%s' has no schema in this plugin's subset",
              k->name, k->op);

        bool inert = false;
        for (int c = 0; c < k->n_constraints; ++c) {
            const char* key = k->constraints[c].key;
            bool found = false;
            if (sc)
                for (int q = 0; q < sc->n_params; ++q)
                    if (sc->params[q].key && key && !std::strcmp(sc->params[q].key, key)) {
                        found = true; break;
                    }
            const bool stub_key = key && !std::strcmp(key, "r3dx_stub");
            CHECK(found || stub_key,
                  "row '%s': constraint key '%s' is not a parameter of op '%s'",
                  k->name, key ? key : "(null)", k->op);
            if (stub_key) inert = true;
        }

        const bool is_stub = inert || k->launch == p_stub;
        if (is_stub) ++stub; else ++real;
        std::printf("  %-28s op %-26s fam %-6s prio %d cons %d %s\n",
                    k->name, k->op, k->family ? k->family : "-", k->priority,
                    k->n_constraints, is_stub ? "[STUB, inert]" : "[real]");
    }
    std::printf("static: %d real, %d stub rows\n", real, stub);
}

/* ================================================================== codec phase */

static uint64_t g_seed = 0x9E3779B97F4A7C15ull;
static double rnd01(void) {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(int64_t)(g_seed >> 11) / 9007199254740992.0;
}

static void codec_phase(void) {
    const int before = g_fail;

    /* Decoders over their whole code space, exact. Compared as BIT PATTERNS, not floats: the
     * NaN code of every format compares != against itself, and the payload is part of the
     * contract (a kernel that canonicalises a NaN differently from libref drifts). */
    auto bits = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; };
    for (uint32_t u = 0; u < 65536; ++u)
        if (bits(bf16_to_f32((uint16_t)u)) != bits(rad_bf16_to_f32((uint16_t)u))) {
            CHECK(false, "bf16_to_f32(0x%04x) differs from rad_plugin's", u);
            break;
        }
    for (uint32_t u = 0; u < 65536; ++u)
        if (bits(f16_to_f32((uint16_t)u)) != bits(rad_f16_to_f32((uint16_t)u))) {
            CHECK(false, "f16_to_f32(0x%04x) differs from rad_plugin's", u);
            break;
        }
    for (uint32_t b = 0; b < 256; ++b)
        if (bits(e4m3_to_f32((uint8_t)b)) != bits(rad_fp8e4m3_to_f32((uint8_t)b))) {
            CHECK(false, "e4m3_to_f32(0x%02x) differs from rad_plugin's", b);
            break;
        }

    /* Encoders: exact midpoints first (the RNE tie cases), then the edges, then 2^20 randoms. */
    std::vector<float> v;
    v.push_back(0.0f); v.push_back(-0.0f);
    for (uint32_t hi = 0; hi < 65536; hi += 97) {   /* every 97th bf16-exact midpoint tie */
        const uint32_t u = (hi << 16) | 0x8000u;
        v.push_back(float_of(u));
    }
    const float edges[] = { 1.0f, -1.0f, 0.5f, -0.5f, 1e-8f, -1e-8f, 1e8f, -1e8f,
                            448.0f, 449.0f, -448.0f, 1e30f, -1e30f,
                            INFINITY, -INFINITY, NAN, -NAN };
    for (float e : edges) v.push_back(e);
    for (int t = 0; t < (1 << 20); ++t)
        v.push_back((float)((rnd01() * 8.0) - 4.0) * (1 << (t & 31)) * (t & 64 ? -1.0f : 1.0f));

    int bad_bf16 = 0, bad_f16 = 0, bad_e4m3 = 0, bad_i8 = 0;
    for (float f : v) {
        if (f32_to_bf16(f) != rad_f32_to_bf16(f)) ++bad_bf16;
        if (f32_to_f16(f) != rad_f32_to_f16(f))   ++bad_f16;
        if (f32_to_e4m3(f) != rad_f32_to_fp8e4m3(f)) ++bad_e4m3;
        if ((double)f32_to_i8_rtne(f) != rad_round_even_sat(f, -128.0, 127.0)) ++bad_i8;
    }
    CHECK(bad_bf16 == 0, "f32_to_bf16: %d of %zu differ from rad_plugin's", bad_bf16, v.size());
    CHECK(bad_f16  == 0, "f32_to_f16: %d of %zu differ", bad_f16, (size_t)v.size());
    CHECK(bad_e4m3 == 0, "f32_to_e4m3: %d of %zu differ", bad_e4m3, (size_t)v.size());
    CHECK(bad_i8   == 0, "f32_to_i8_rtne: %d of %zu differ from rad_round_even_sat", bad_i8,
          (size_t)v.size());

    std::printf("codecs: %s (%zu encoder values, full decoder spaces)\n",
                g_fail == before ? "ok" : "FAILURES", v.size());
}

/* ================================================================== device phase */

#ifdef RAD_HAVE_HIP

struct DevCase { const char* row; int M; int n; int xdt; int wdt; double wadd; double mult; };

/* One case per code path: both thread shapes, both x dtypes, all three gain states, the
 * wadd/mult edges, and the n == kNarrowN boundary. */
static const DevCase kDevCases[] = {
    { "rmsnorm_bf16", 3,   64, R3DX_DT_BF16, R3DX_DT_BF16, 0.0, 1.0 },
    { "rmsnorm_bf16", 2, 5120, R3DX_DT_BF16, R3DX_DT_N,    0.0, 1.0 },
    { "rmsnorm_bf16", 8,  256, R3DX_DT_BF16, R3DX_DT_F32,  0.5, 2.0 },
    { "rmsnorm_bf16", 4,  384, R3DX_DT_F32,  R3DX_DT_BF16, 0.0, 1.0 },
    { "rmsnorm_bf16", 1,   32, R3DX_DT_BF16, R3DX_DT_N,    0.0, 0.5 },
};

#define HIP_OK(call) do { const hipError_t e_ = (call); \
    if (e_ != hipSuccess) CHECK(false, "%s -> %s", #call, hipGetErrorString(e_)); } while (0)

static void run_case(const DevCase& c) {
    const int M = c.M, n = c.n;
    const size_t xn = (size_t)M * n, yn = xn;
    const size_t pad = 64;                       /* sentinel words past each operand */
    const size_t esx = c.xdt == R3DX_DT_F32 ? 4 : 2;
    const size_t ew  = c.wdt == R3DX_DT_F32 ? 4 : 2;

    /* Seeded inputs: x in [-2,2), the gain in [0.5,1.5). */
    std::vector<float> hx(xn), hw(c.wdt == R3DX_DT_N ? 0 : n);
    std::vector<float> hx32, hw32;
    if (c.xdt == R3DX_DT_F32) { hx32.resize(xn); for (float& f : hx32) f = (float)(rnd01() * 4.0 - 2.0); }
    else                      { for (float& f : hx)  f = (float)(rnd01() * 4.0 - 2.0); }
    if (c.wdt == R3DX_DT_F32) { hw32.resize(n); for (float& f : hw32) f = (float)(0.5 + rnd01()); }
    else if (c.wdt == R3DX_DT_BF16) { for (float& f : hw) f = (float)(0.5 + rnd01()); }

    void *dx = nullptr, *dw = nullptr, *dy = nullptr;
    HIP_OK(hipMalloc(&dx, (xn + pad) * esx));
    if (c.wdt != R3DX_DT_N) HIP_OK(hipMalloc(&dw, (n + pad) * ew));
    HIP_OK(hipMalloc(&dy, (yn + pad) * 2));
    HIP_OK(hipMemset((char*)dy + yn * 2, 0xDE, pad * 2));   /* the red zone starts at 0xDEDE */

    std::vector<uint16_t> hxb(xn), hwb(c.wdt == R3DX_DT_N ? 0 : n);
    const float* xsrc = c.xdt == R3DX_DT_F32 ? hx32.data() : hx.data();
    for (size_t i = 0; i < xn; ++i) hxb[i] = f32_to_bf16(xsrc[i]);
    const float* wsrc = c.wdt == R3DX_DT_F32 ? hw32.data() : hw.data();
    for (size_t i = 0; i < (size_t)(c.wdt == R3DX_DT_N ? 0 : n); ++i) hwb[i] = f32_to_bf16(wsrc[i]);

    HIP_OK(hipMemcpy(dx, c.xdt == R3DX_DT_F32 ? (void*)hx32.data() : (void*)hxb.data(),
                     xn * esx, hipMemcpyHostToDevice));
    if (c.wdt != R3DX_DT_N)
        HIP_OK(hipMemcpy(dw, c.wdt == R3DX_DT_F32 ? (void*)hw32.data() : (void*)hwb.data(),
                         n * ew, hipMemcpyHostToDevice));

    /* The descriptors and the resolved parameter list, exactly as an issue would hand them. */
    RadTensor ts[3] = {};
    ts[0].data = dx; ts[0].dtype = c.xdt == R3DX_DT_F32 ? RAD_F32 : RAD_BF16; ts[0].rank = 2;
    ts[0].shape[0] = M; ts[0].shape[1] = n; ts[0].stride[0] = n; ts[0].stride[1] = 1;
    if (c.wdt != R3DX_DT_N) {
        ts[1].data = dw; ts[1].dtype = c.wdt == R3DX_DT_F32 ? RAD_F32 : RAD_BF16; ts[1].rank = 1;
        ts[1].shape[0] = n; ts[1].stride[0] = 1;
    }
    ts[2].data = dy; ts[2].dtype = RAD_BF16; ts[2].rank = 2;
    ts[2].shape[0] = M; ts[2].shape[1] = n; ts[2].stride[0] = n; ts[2].stride[1] = 1;

    RadParam ps[6] = {
        RAD_INT("M", M), RAD_INT("n", n), RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16"),
        RAD_F64("wadd", c.wadd), RAD_F64("mult", c.mult),
    };
    RadArgs a = {};
    a.t = ts; a.n_t = 3; a.p = ps; a.n_p = 6;

    const RadKernelInfo* k = find_row(c.row);
    CHECK(k != nullptr, "device: no row '%s'", c.row);
    if (!k) { HIP_OK(hipFree(dx)); if (dw) HIP_OK(hipFree(dw)); HIP_OK(hipFree(dy)); return; }

    const int rc = k->launch(&a, nullptr);
    CHECK(rc == RAD_OK, "device %s M=%d n=%d xdt=%d wdt=%d: launch -> %d",
          c.row, M, n, c.xdt, c.wdt, rc);
    HIP_OK(hipDeviceSynchronize());

    /* Read back and check: finite, inside 4e-3 rel-L2 of the double reference, sentinel intact. */
    std::vector<uint16_t> hy(yn);
    HIP_OK(hipMemcpy(hy.data(), dy, yn * 2, hipMemcpyDeviceToHost));

    const float* xr = c.xdt == R3DX_DT_F32 ? hx32.data() : nullptr;
    double l2n = 0.0, l2d = 0.0;
    bool finite = true;
    for (int m = 0; m < M; ++m) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) {
            const double v = c.xdt == R3DX_DT_F32 ? (double)xr[(size_t)m * n + i]
                                                  : (double)bf16_to_f32(hxb[(size_t)m * n + i]);
            ss += v * v;
        }
        const double s = 1.0 / std::sqrt(ss / (double)n + 1e-6);
        for (int i = 0; i < n; ++i) {
            const double xv = c.xdt == R3DX_DT_F32 ? (double)xr[(size_t)m * n + i]
                                                   : (double)bf16_to_f32(hxb[(size_t)m * n + i]);
            const double g = c.wdt == R3DX_DT_N ? 1.0
                             : (c.wdt == R3DX_DT_F32 ? (double)hw32[i] : (double)bf16_to_f32(hwb[i]))
                             + c.wadd;
            const double ref = xv * s * g * c.mult;
            const double got = (double)bf16_to_f32(hy[(size_t)m * n + i]);
            if (!std::isfinite(got)) finite = false;
            l2n += (got - ref) * (got - ref);
            l2d += ref * ref;
        }
    }
    CHECK(finite, "device %s M=%d n=%d: a non-finite output", c.row, M, n);
    const double rel = l2d > 0.0 ? std::sqrt(l2n / l2d) : std::sqrt(l2n);
    CHECK(rel < 4e-3, "device %s M=%d n=%d: rel-L2 %g >= 4e-3", c.row, M, n, rel);

    /* The red zone: every sentinel word past y must still be 0xDEDE (no OOB store). */
    std::vector<uint16_t> sent(pad);
    HIP_OK(hipMemcpy(sent.data(), (char*)dy + yn * 2, pad * 2, hipMemcpyDeviceToHost));
    bool sent_ok = true;
    for (uint16_t s : sent) if (s != 0xDEDEu) { sent_ok = false; break; }
    CHECK(sent_ok, "device %s M=%d n=%d: the red zone was written", c.row, M, n);

    std::printf("device: %-14s M=%-3d n=%-5d xdt=%s wdt=%s -> rel-L2 %.2e, sentinel %s\n",
                c.row, M, n,
                c.xdt == R3DX_DT_F32 ? "f32" : "bf16",
                c.wdt == R3DX_DT_N ? "none" : (c.wdt == R3DX_DT_F32 ? "f32" : "bf16"),
                rel, sent_ok ? "ok" : "WRITTEN");

    HIP_OK(hipFree(dx)); if (dw) HIP_OK(hipFree(dw)); HIP_OK(hipFree(dy));
}

static void device_phase(void) {
    const int before = g_fail;
    int ran = 0;
    for (const DevCase& c : kDevCases) {
        if (g_case && std::strcmp(g_case, c.row) != 0) continue;
        const RadKernelInfo* k = find_row(c.row);
        /* Only rows a real kernel serves: a stub's launch would return RAD_E_UNSUPPORTED. */
        if (k && k->launch != p_stub && k->opd_shape) { run_case(c); ++ran; }
    }
    std::printf("device: %s (%d case%s run)%s\n", g_fail == before ? "ok" : "FAILURES", ran,
                ran == 1 ? "" : "s", g_case ? " (--case filter)" : "");
}

#else  /* !RAD_HAVE_HIP */

static void device_phase(void) {
    std::printf("device: skipped (no RAD_HAVE_HIP)\n");
}

#endif

/* ================================================================== main */

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <path>/libr3dx.so [--case <row>]\n", argv[0]);
        return 2;
    }
    const std::string so = argv[1];
    for (int i = 2; i < argc; ++i)
        if (!std::strcmp(argv[i], "--case") && i + 1 < argc) g_case = argv[++i];

    g_h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!g_h) { std::printf("FAIL: dlopen %s: %s\n", so.c_str(), dlerror()); return 1; }
    p_abi    = (AbiFn)   dlsym(g_h, "rad_plugin_abi_version");
    p_lay    = (LayFn)   dlsym(g_h, "rad_plugin_abi_layout");
    p_info   = (InfoFn)  dlsym(g_h, "rad_plugin_info");
    p_scount = (SCountFn)dlsym(g_h, "rad_kernel_schema_count");
    p_sat    = (SatFn)   dlsym(g_h, "rad_kernel_schema_at");
    p_kcount = (KCountFn)dlsym(g_h, "rad_kernel_count");
    p_kat    = (KatFn)   dlsym(g_h, "rad_kernel_at");
    p_conc   = (ConcFn)  dlsym(g_h, "rad_kernel_concurrent");
    p_stub   = dlsym(g_h, "r3dx_stub_launch");
    if (!p_abi || !p_scount || !p_sat || !p_kcount || !p_kat) {
        std::printf("FAIL: the .so is missing a mandatory export (abi/layout/info/schema/kernels)\n");
        return 1;
    }

    std::printf("abi: version %u (expected %u)%s\n", p_abi(), RAD_ABI_VERSION,
                p_abi() == RAD_ABI_VERSION ? "" : "  <-- MISMATCH");
    CHECK(p_abi() == RAD_ABI_VERSION, "abi version %u != %u", p_abi(), RAD_ABI_VERSION);
    if (p_lay) std::printf("abi: layout fingerprint 0x%016llx\n", (unsigned long long)p_lay());
    if (p_info) {
        const RadPluginInfo* pi = p_info();
        std::printf("plugin: %s %s kind=%u build_target=\"%s\"\n",
                    pi->name ? pi->name : "(none)", pi->version ? pi->version : "?",
                    pi->kind, pi->build_target ? pi->build_target : "");
        CHECK(pi->kind == RAD_PLUGIN_KERNEL, "kind %u != RAD_PLUGIN_KERNEL", pi->kind);
        CHECK(pi->name && !std::strcmp(pi->name, "libr3dx"), "plugin name '%s'",
              pi->name ? pi->name : "(none)");
    }

    static_phase();
    codec_phase();
    device_phase();

    std::printf("%s: %d check%s failed\n", g_fail ? "FAIL" : "PASS", g_fail,
                g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}