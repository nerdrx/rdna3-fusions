# RESEARCH — Plugin ABI brief: from fused-kernel idea to loaded `.so` on gfx1100

> Brief 3 of the rdna3-fusions project (PLAN.md). The coders' recipe book:
> how to write a new RDNA3 (libr3d-style) kernel plugin for radiance, drop it in, and have
> radiance load and verify it — without rebuilding the engine.
>
> Sources: codeberg.org/StillDeadcode/radiance @ `acd90986892f` (Radiance **2.9.0**, 2026-12-10),
> docs/{PLUGIN,KERNELS,OPS,TOOLS}.md, `abi/`, `core/plugin/loader.cpp`, `cmake/`, `libr3d/`,
> `kernelcommon/`, `plugin/spechub/`, `tests/oot_plugins.sh`, plus the installed prefix
> `/opt/radiance` inside the container and the host toolchain.

---

## 0. TL;DR — the one-paragraph answer

A radiance plugin is a plain `.so` exporting a fixed set of **C symbols**, compiled against the
installed `abi/` headers *alone* (`find_package(radiance REQUIRED)` + `radiance::abi`; nothing of
the engine links in — every helper in `rad_plugin.h` is `static inline`). A **kernel library**
(`RAD_PLUGIN_KERNEL`) exports a table of `RadKernelInfo` rows ("one row per kernel × band") plus an
op-schema table. `rad_add_plugin(name kernels …)` builds/installs it into
`$RADIANCE_HOME/kernels/`. At load the engine dlopens every `.so` in `kernels/` across the
`$RADIANCE_HOME` search path, checks **ABI version 50** and a **struct-layout fingerprint**, reads
each row's *constraints* against the machine, and lets the **first matching row in hierarchy order**
serve each op — libref (the reference) always ranks last and is the correctness oracle. Selection is
**per-op, per-band**: a brand-new `.so` neither has to replace nor be merged into libr3d — it can
*extend* (serve ops/bands libr3d doesn't) or *shadow* (win contested bands if ranked earlier or
higher priority). `rad-kbench` replays fixtures against libref and checks 64 KiB red-zone guards;
`tests/oot_plugins.sh` (`ctest -L oot`) proves the out-of-tree build is bit-identical to in-tree.

---

## 1. Answers to the six research questions

### (a) The exact C ABI + headers

Include **only** these (installed at `<prefix>/include/radiance/`, mirrored in `abi/`):

| Header | What it gives you |
|---|---|
| `rad_abi.h` | `RAD_ABI_VERSION` (= **50u**), `RadPluginInfo`, `RadOpSchema`, `RadParamSpec`, `RadOperandSpec`, `RadKernelInfo`, `RadLayout`, `RadArgs`, all fn typedefs, the optional-export contracts, `RAD_CHAIN_*`, `RAD_FUSE_*`, `RAD_KERNEL_CAP_*` |
| `rad_types.h` | status codes (`RAD_OK 0`, `RAD_E_*` negatives), handles (`RadWeight/RadBuf/RadOp/RadKvGroup` = `uint32_t`), `RadTensor`, `RadParam`, `RadConstraint` + `RAD_C_*` opcodes, `RAD_P_*` param types, `RAD_MAX_RANK 6`, `typedef void* RadStream`, `RAD_FACT_P2P "device.p2p"` |
| `rad_abi_layout.h` | `RAD_PLUGIN_ABI_LAYOUT_EXPORT` — the FNV-1a (seed `0xcbf29ce484222325`) fingerprint over `sizeof`/`offsetof`/field sizes of every row struct in `rad_abi_layout_rows.h` |
| `rad_plugin.h` | the helper library, all `static inline` (mandatory — a non-inline helper breaks `RTLD_NOW`): `rad_param_find/geti/getdim/gets`, `rad_tensor_rows/lastdim/row_pitch`, `rad_ptr_aligned`, `rad_bf16_to_f32`, `rad_f32_to_bf16`, f16/fp8e4m3/e5m2/fp4/fp6/e8m0 codecs, `rad_load_bits/rad_store_bits/rad_load_f32/rad_store_code/rad_store_f32`, `rad_round_even_sat` |
| `rad_op_schemas.h` | the **canonical 446-op schema table** `kRadOpSchemas[]` + `rad_op_schema_find()` + `rad_build_kernel_schema_subset()` + the `RAD_SP_*`/`RAD_SO_*`/`RAD_SCH_ARR` macros |
| `rad_row_macros.h`? | **Not installed.** The row-table DSL (`ROW_DEV`, `ROW_DEV_NOTUNE`, `ROW`, `NOTUNE`, `C_EQ…C_IN`, `C_P2P`) lives in `kernelcommon/rad_row_macros.h` (26 lines) — an out-of-tree plugin either vendors a copy or writes positional aggregates directly. |

**Mandatory exports** (all `extern "C"`):

```c
uint32_t          rad_plugin_abi_version(void);   /* must return RAD_ABI_VERSION (50) */
uint64_t          rad_plugin_abi_layout(void);    /* via RAD_PLUGIN_ABI_LAYOUT_EXPORT  */
const RadPluginInfo* rad_plugin_info(void);       /* {kind, name, version, description, build_target} */
int               rad_kernel_schema_count(void);
const RadOpSchema*   rad_kernel_schema_at(int i);
int               rad_kernel_count(void);
const RadKernelInfo* rad_kernel_at(int i);
```

**Optional exports** — exact symbol names or they are silently never called:
`rad_plugin_open`, `rad_plugin_close`, `rad_plugin_freed`, `rad_kernel_concurrent(i)`,
`rad_kernel_chain(i)` (2 = stronger acquire promise), `rad_kernel_collective(i)` (2 = self-ending
link hold; returns `RAD_LINK_ENDED`), `rad_kernel_fetches_rows(i)`, `rad_plugin_reference()`,
`rad_kernel_reference(i)`, `rad_plugin_generic()`, `rad_plugin_uses_generic()`,
`rad_plugin_option_count()/rad_plugin_option_at(i)`.

Key contracts worth knowing before you write anything:

- `rad_plugin_open` returning `RAD_E_UNSUPPORTED` **declines this machine** (unloaded, rest
  carries on — one installation can ship several cards). Any other negative refuses as an error.
  A kernel library need *not* decline a card its code wasn't built for: the loader reads the code
  objects and drops unfittable device kernels itself. (libr3d still ships a KFD probe —
  `/sys/class/kfd/.../properties`, `gfx_target_version ∈ [110000, 120000)` — as a courtesy.)
- `build_target` is **printed, not trusted** — a free-text list of `RadDeviceProps::arch` spellings
  (or `"host"` for CPU rows). The loader compares against the code objects it finds.
- `rad_kernel_concurrent(i)` nonzero = every launch touches only its operands + scratch → the
  engine may overlap launches. **A row that keeps state between launches (counters, arrival
  blocks) must NOT claim it**; without the symbol every launch is ordered behind everything (always
  correct).
- `rad_kernel_reference(i)` lets one library ship device rows (0) and host oracles (1) side by
  side; `rad_plugin_reference()` marks a whole-library reference (libref). rad-kbench checks every
  other library against the reference; the engine refuses a model whose op only a reference
  implements unless `--debug-accept-reference-kernels`.
- `rad_plugin_uses_generic()` = "my chip library imports hardware-neutral kernels from libgeneric":
  when `--kernels` names you without naming libgeneric, the loader keeps libgeneric ranked right
  after you.

### (b) The structs and how a kernel row is declared

```c
typedef struct RadParamSpec   { const char* key; int type;  int required; int role; } RadParamSpec;
/* type:  RAD_P_INT=1 | RAD_P_STR=2 | RAD_P_RANGE=3 | RAD_P_F64=4
 * req:   RAD_OPTIONAL=0 | RAD_REQUIRED=1 | RAD_DERIVED=2
 * role:  RAD_PROLE_NONE=0 | RAD_PROLE_SEQ_CHUNK=1 | RAD_PROLE_CAPACITY=2   */

typedef struct RadOperandSpec { const char* name; int role; int optional; } RadOperandSpec;
/* role:  RAD_OPD_IN=0 | OUT=1 | INOUT=2 | WEIGHT=3 | WTAB=4
 *        (an absent optional operand arrives as a null RadTensor.data)     */

typedef struct RadOpSchema {
    const char*           op;
    const RadParamSpec*   params;   int n_params;
    const RadOperandSpec* operands; int n_operands;
    const char*           doc;
} RadOpSchema;

typedef struct RadPluginInfo {
    uint32_t    kind;        /* RAD_PLUGIN_KERNEL=1 | _ARCH=2 | _QUANT=3 */
    const char* name;        const char* version;
    const char* description; const char* build_target;
} RadPluginInfo;
```

`RadKernelInfo` is a **positional aggregate** — field order is the API (verbatim from
`abi/rad_abi.h`, `capabilities` documented as *"keep this field last … append new fields after
this one"*):

```c
typedef struct RadKernelInfo {
    const char* name;        /* entry point, unique within the plugin */
    const char* op;          /* the op it implements -- the key callers select on */
    const char* family;      /* attn | gdn | ar | gemm | norm | sample | ... grouping only */
    const char* computes;    /* prose, for a human */
    const char* shape;       /* geometry compiled for, prose */
    const char* dtypes;
    int         domain;      /* RAD_DOMAIN_DEVICE | RAD_DOMAIN_HOST */
    int         priority;    /* higher wins WITHIN this plugin; ties -> declaration order */
    const RadConstraint* constraints; int n_constraints;
    const RadTunable*    tunables;    int n_tunables;
    RadTuneValidFn       tune_valid;
    RadInitFn      init;      RadFiniFn    fini;       /* global state setup/teardown */
    RadLaunchFn    launch;    /* THE KERNEL: int (*)(const RadArgs*, RadStream) */
    RadScratchFn   scratch;   /* bytes needed per launch; NULL = no scratch */
    RadLayoutFn    layout;    RadRelayoutFn relayout;  /* weight-plane repack, usually NULL */
    RadShapeFn     opd_shape; /* how a tool sizes/fills each operand when called cold */
    RadUnrelayoutFn unrelayout;
    RadFuseFn      replaces;  /* the chain of conventional ops this fusion does in ONE launch */
    uint64_t       capabilities; /* RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT=1<<0,
                                    RAD_KERNEL_CAP_CVEC_ROW_OFFSET=1<<1,
                                    RAD_KERNEL_CAP_CVEC_ADD=1<<2 */
} RadKernelInfo;
```

**The row-table DSL** (`kernelcommon/rad_row_macros.h`, 26 lines — vendor it or inline it):

```c
#define NELEM(a) ((int)(sizeof(a) / sizeof((a)[0])))
#define ROW(a)   (a), NELEM(a)
#define NOTUNE   nullptr, 0, nullptr
#define C_EQ(k, v)  { (k), RAD_C_EQ,  (long long)(v), nullptr }   /* also C_LE, C_GE, C_DIV, */
#define C_IN(k, s)  { (k), RAD_C_IN,  0, (s) }                    /* C_IN(k, "comma,list")   */
#define C_P2P       C_EQ(RAD_FACT_P2P, 1)   /* required by every kernel touching peer memory */

#define ROW_DEV(name, op, fam, comp, shp, dt, prio, cons, ...) \
    { (name), (op), (fam), (comp), (shp), (dt), RAD_DOMAIN_DEVICE, (prio), ROW(cons), __VA_ARGS__ }
#define ROW_DEV_NOTUNE(name, op, fam, comp, shp, dt, prio, cons, ...) \
    ROW_DEV(name, op, fam, comp, shp, dt, prio, cons, NOTUNE, nullptr, nullptr, __VA_ARGS__)
```

So `ROW_DEV_NOTUNE(name, op, fam, computes, shape, dtypes, prio, cons[], ...)` expands to
positional slots: `tunables=NOTUNE, init=nullptr, fini=nullptr`, and then `__VA_ARGS__` are, in
order: `launch, scratch, layout, relayout, opd_shape, unrelayout, replaces[, capabilities]`.
Trailing unused slots are **omitted** (zero-initialised). Constraints are plain C initialisers:

```c
static const RadConstraint cGemmGated[] = {
    C_EQ("dtype.w", 14), C_EQ("dtype.a", 14), C_GE("n", 16), C_IN("shape.tag", "dense"),
    C_EQ(RAD_FACT_P2P, 1), /* ... */
};
```

Constraint vocabulary (`docs/OPS.md` is the op contract): facts like `"dtype.a"`, `"n"`, `"m"`,
`"k"`, `"shape.tag"`, `RAD_FACT_P2P`; operators `RAD_C_EQ/LE/GE/DIV/IN`. **A constraint the kernel
doesn't actually honour is a broken promise** — the loader matches constraints against the machine
and picks the first row whose constraints pass, without calling in; the *shim* still re-validates
(extents, pitch, alignment) and returns a negative status when a caller sneaks past it.

**Schema declaration — two patterns:**

1. **Canonical subset (libr3d's pattern; use this for every op already in `docs/OPS.md`):**
   `#include "rad_op_schemas.h"` and export via
   `rad_build_kernel_schema_subset(kKernels, N)` → `RadKernelSchemaSubset`. This helper **aborts**
   ("kernel '%s' names op '%s' missing from abi/rad_op_schemas.h") if a row names an op that isn't
   in the canonical 446-op table — so the table *is* the closed vocabulary. libref declares the
   vocabulary; "libr3d declares no new op: an op declared only by a kernel plugin has no reference
   to be checked against".
2. **Local table (spechub's pattern; only for genuinely NEW ops):** declare
   `static const RadOpSchema kSchemas[] = { … }` (built with the `RAD_SCH_ARR`/`RAD_SO_*`/
   `RAD_SP_*` macros) and export `rad_kernel_schema_count/at` straight from it. spechub's
   `mtp_couple_propose/verify` are absent from `rad_op_schemas.h` (grep count 0) — proof this is
   the sanctioned route.

**Schema locking:** the first plugin *in hierarchy order* to declare an op fixes its schema; a
later plugin declaring the same op with a **different schema is refused at load**, both plugins
named. Operand roles/optionality compare **positionally**; the `key`/`name` strings are diagnostics
only. Same canonical op → identical schema → no conflict, so a second library can safely re-serve
libr3d's ops.

### (c) CMake: `rad_add_plugin` + out-of-tree build

`cmake/RadAddPlugin.cmake` provides three functions:

- `rad_plugin_defaults()` — C++20 + RelWithDebInfo for the plugin.
- `rad_plugin_gpu_targets(<out> <regex>...)` — narrows the prefix's `RAD_GPU_TARGETS` to targets
  matching the regexes; **empty result means "this machine's build skips the plugin, don't fail"**.
- `rad_add_plugin(<name> <kind> SOURCES ... [HIP_SOURCES ...] [GPU_TARGETS ...] [INCLUDES ...])` —
  `kind ∈ {kernels, architectures, quantizers}` (FATAL_ERROR otherwise; the kind doubles as the
  `$RADIANCE_HOME` subdirectory). **The project must `enable_language(HIP)` itself** or you get a
  FATAL_ERROR with the fix printed. Per HIP source it assigns
  `-cuid=<sha256("name/relpath")[0:16]>` so device code objects are **location-independent** —
  that's what makes `ctest -L oot` check 5 (identical code objects in-tree vs out-of-tree) work.
  Links `radiance::abi` (INTERFACE), outputs to `${RAD_PLUGIN_OUT}/${kind}` (default
  `${CMAKE_BINARY_DIR}/radiance_home` = a *working home*), installs to
  `${RAD_PLUGIN_INSTALL_HOME}/${kind}` (default = the installed radiance's own home) unless
  `RAD_PLUGIN_INSTALL=OFF`. `rad_hipify` (applied to HIP_SOURCES) adds `-ffp-contract=off`,
  per-config `-O3 -DNDEBUG -g0`, `--no-offload-compress`, and links `${RAD_HIP_RUNTIME}`.
  `rad_hip_repeatable` adds `-mllvm=-amdgpu-enable-vopd=false` on Clang ≥ 24 **unless**
  `-DRAD_HIP_VOPD_REPEATABLE=ON` (LLVM 24's GCNVOPDUtils cache is non-deterministic; the docker
  image patches LLVM and sets it ON; cost of disabling: 1.4–3.5 % on fp8 prefill tiles).

**Standalone dual-mode CMakeLists** — the pattern used by `libr3d/` and `plugin/spechub/` verbatim:

```cmake
# ---- works both standalone (installed prefix) and inside radiance's tree -------------------
if(NOT COMMAND rad_add_plugin)                     # not inside the engine tree
  cmake_minimum_required(VERSION 3.21)
  project(libr3dx LANGUAGES CXX)                   # add HIP here if you have .hip sources:
  find_package(radiance REQUIRED)                  #   project(libr3dx LANGUAGES CXX HIP)
  if(RAD_HIP_FOUND)                                #   (host has hipcc; container does not)
    enable_language(HIP)
  endif()
  rad_plugin_defaults()                            # C++20 + RelWithDebInfo
endif()

# ---- gfx11 gate: skip cleanly when the build targets no gfx11 ------------------------------
rad_plugin_gpu_targets(L3X_GPU_TARGETS "^gfx11")   # narrows RAD_GPU_TARGETS
if(NOT L3X_GPU_TARGETS)
  message(STATUS "libr3dx: gfx11 only; this build targets ${RAD_GPU_TARGETS} -- not built")
  return()
endif()

set(L3X_DECLARATION  r3dx_rows.cpp)                # pure host C++: row table + exports + schemas

rad_add_plugin(libr3dx kernels
  SOURCES   ${L3X_DECLARATION}
  HIP_SOURCES  ${L3X_HIP_UNITS}                    # one entry per .hip translation unit
  GPU_TARGETS ${L3X_GPU_TARGETS}
  INCLUDES  ${CMAKE_CURRENT_SOURCE_DIR})

# build_target string for RadPluginInfo (printed, not trusted -- must be honest)
string(REPLACE ";" " " L3X_BUILD_TARGET "${L3X_GPU_TARGETS}")
target_compile_definitions(libr3dx PRIVATE L3X_BUILD_TARGET="${L3X_BUILD_TARGET}")
target_compile_options(libr3dx PRIVATE -ffp-contract=off)   # rad_hipify does this for HIP anyway

# libr3d pins device code to HIP_STANDARD 17 (wave32 + its intrinsics); copy if you need the same
set_target_properties(libr3dx PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)

# optional: selftest binary that dlopens the .so, catches undefined symbols, dumps the catalog
# (r3d_selftest pattern; also `r3d_selftest <home>/kernels/libr3d.so --case <row>`)
```

Build against the installed prefix (`/opt/radiance` inside the container; the **host has the
compiler**, the container doesn't — `docs/BUILD_ENV.md`: build on host, ship the `.so`):

```sh
# get a prefix on the host once (container is runtime-only):
docker cp radiance:/opt/radiance /tmp/radiance-prefix      # or bind-mount it

cmake -S libr3dx -B build -G Ninja \
      -DCMAKE_PREFIX_PATH=/tmp/radiance-prefix \
      -DCMAKE_HIP_COMPILER=/opt/rocm/bin/hipcc \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DRAD_HIP_VOPD_REPEATABLE=ON                          # only if you patch/ship that LLVM
cmake --build build            # -> build/radiance_home/kernels/libr3dx.so  (a working home)
cmake --install build          # -> ${RAD_PLUGIN_INSTALL_HOME}/kernels/libr3dx.so
```

`rad-info --plugins` then shows the loaded library with its real target list (libr3d shows
`gfx11-generic gfx1151` — the installed prefix's `RAD_GPU_TARGETS` default is
`"gfx1201;gfx12-generic;gfx11-generic;gfx1151"`, and `^gfx11` narrowing keeps only the gfx11
entries; **there is no chip-specific gfx1100 object in the default prefix** — pass
`-DRAD_GPU_TARGETS="gfx1100;gfx11-generic;gfx1151"` if you want a gfx1100 chip object; the engine
prefers chip objects when both are present).

### (d) How rad-kbench verifies + benches it

`rad-kbench` (docs/TOOLS.md + `--help`, verified in-container):

- **Correctness:** replays recorded fixture cases; every device row is checked against the
  **libref oracle** (f32 accumulation, IEEE RNE, *no FMA, no reassociation*) reporting **max abs /
  rel error**; `-m model.rad` runs the model's real ops instead of fixtures.
- **OOB guards:** allocates **64 KiB red-zone guards on both sides of every operand** and checks
  them untouched after launch (zero out-of-band writes).
- **Fusion claim:** rows with a non-null `replaces` are **byte-compared against the chain of
  conventional ops the chain runs inside your own library** — a fusion that disagrees with its own
  un-fused path fails here.
- **Divergence:** rows can report `opd_shape`-driven divergences (a named skip, not a failure).
- **Timing:** `--bench` uses `hipEventElapsedTime`; knobs `--timing-only`, `--bench-flush`
  (default 256 on a card), `--bench-iters`, `--bench-reps` (default 20), `--bench-warm-ms`
  (default 2000). `--record-rows` re-records answers; `--report out.md` writes the human report;
  `--all-rows` benches every row; `--coverage` shows which rows fired.
- **Selection:** `--kernels liba,libb,...` restricts (and *orders*) the hierarchy for the run —
  exactly how you bench "your plugin instead of libr3d" without touching the install.

Verification commands for a new plugin:

```sh
# 1. does it even load, and does it rank? (loader prints ABI/layout/schema refusals by name)
RADIANCE_HOME=$PWD/build/radiance_home:/opt/radiance/share/radiance \
  rad-info --plugins                      # expect: libr3dx ... built for gfx11-generic gfx1151

# 2. fixture replay + bench, your library ranked FIRST, libref as oracle:
rad-kbench --kernels libr3dx,libr3d,libgeneric,libavx,libref \
           --fixture $RADIANCE_HOME/kernels.rkb \
           --fixture $RADIANCE_HOME/kernels_moe.rkb \
           --op <your_op> --bench --report libr3dx.md

# 3. model-shaped cases (the real acceptance test):
rad-kbench -m /models/qwen4-35b-a3b-uncensored-iq4r-v4.rad --kernels libr3dx,libr3d,libref \
           --bench --report moe.md

# 4. the packaging contract (in-tree only; proves OOT builds are identical):
ctest -L oot      # tests/oot_plugins.sh -- BUILD SOURCE WORK [HIP_COMPILER HIP_TARGETS ...]
```

`oot_plugins.sh` usage: five checks — (1) the OOT home holds the same plugins file-for-file;
(2) every kernel library declares **exactly** its twin's vocabulary (schemas); (3) `rad-info
--plugins` registers the same plugins in the same order; (4) the installed `rad-kbench` replays
cheap host ops from the OOT home; (5) with `HIP_COMPILER` set, libraries rebuild out-of-tree and
**compile to identical device code** (compared via `clang-offload-bundler`).

### (e) Install / search path

- `$RADIANCE_HOME` (or `server.radiance-home` in radiance.yaml) is a **colon-separated list of
  homes**; each home may contain `kernels/`, `architectures/`, `quantizers/`. **Earlier homes win.**
  Baked-in default for the installed package: `RAD_DEFAULT_HOME=/opt/radiance/share/radiance`.
- **Same-stem shadowing:** within a directory, files load in **filename order**; a file whose *stem*
  (`libr3dx.so` → `libr3dx`) was already provided by an earlier home is **shadowed**
  (loader.cpp: `plugin %s is shadowed by %s, which comes first on the search path`).
- **Kernel hierarchy (which row serves which op):** `server.kernels` / `--kernels` /
  `$RADIANCE_KERNELS` — a comma-or-colon separated list naming libraries by `name` or file
  (`libr3d` = `libr3d.so` = path). Rules that bite:
  - A **non-empty list is exclusive**: libraries not named are *not loaded* — name every library you
    want, **including libavx and libref** (the oracle), or you lose the host fallback and the check.
  - Unnamed libraries are not loaded at all (they don't fall back to alphabetical order — alphabetical
    order only *ranks* the unnamed ones that ARE loaded).
  - With no hierarchy at all: everything loads; **reference libraries rank last**, `libgeneric`
    (via `rad_plugin_generic`) ranks after chip-specific libraries; among the rest, filename order.
  - `rad_plugin_uses_generic()` keeps libgeneric loaded and ranked right after the last importer
    when you name a chip library without naming libgeneric.
- Container usage (docs/PLUGIN.md §13):

```sh
docker run -v /my/plugins:/plugins -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance ...
# $PWD/build/radiance_home IS a working home: point RADIANCE_HOME at it, pre-install.
```

### (f) Can a new `.so` shadow/extend libr3d, or must it be merged?

**Both work; neither is forced.** The engine builds a per-op index across all loaded libraries in
hierarchy order and the **first row whose constraints match the machine serves the op** — selection
is per-op, per-band, never whole-library:

- **Extend:** your library serves ops/bands libr3d doesn't (e.g. the 116 RDNA4-only fusion
  families, or narrow-M bands). No conflict as long as re-declared ops carry the *same* schema
  (guaranteed if both use the canonical table).
- **Shadow (win contested bands):** two mechanisms —
  1. **Rank:** name it earlier in `server.kernels`/`--kernels` (`kernels: libr3dx,libr3d,…`).
     Hierarchy position beats everything; priority is *within-plugin only*.
  2. **Filename order (only for unnamed loads):** `"libr3d.so" < "libr3dx.so"` (at the divergence
     character, `'.'`=0x2E < `'x'`=0x78), so a default-loaded `libr3dx.so` **loses** every contested
     band to libr3d and only gets what's left over. To win by filename alone the stem must sort
     earlier (`libr3c…`, `libr2x…`, …) — fragile; prefer an explicit hierarchy list.
- **Precedence reminder:** within one plugin, higher `priority` wins (ties → declaration order);
  *across* plugins, hierarchy order wins and priority is not consulted. So "shadowing libr3d's
  M=1..64 router band" = rank your library first **or** give your row a higher priority than the
  incumbent *and* rank first among equal-priority contenders — in practice: rank first.
- **When merging into libr3d becomes worth it:** when the fusion needs libr3d's private helpers
  (`r3d_plugin.h`, `r3d_args.h`, `r3d_common.h`, `r3dh_*` shims), when you want the
  `rad_add_plugin` twin-vocabulary guarantee for free, or when many bands are affected. The
  standalone `.so` route is still the right *iteration* vehicle: zero engine rebuilds, and the
  loader's refusal messages (ABI/layout/schema/order) tell you exactly what's wrong.

---

## 2. The skeleton: what a new kernel plugin looks like on disk

Modelled on `libr3d/` (69 schemas / 245 kernels) and `plugin/spechub/` (smallest complete example):

```
libr3dx/                          # one directory per plugin library
├── CMakeLists.txt                # the dual-mode file from §1(c)
├── r3dx.h                        # launcher prototypes + unit list (host + device)
├── r3dx_common.h                 # device helpers: kWave=32, block_sum<THR>, wave_max,
│                                 #   bf16/fp8 codecs, address-space(1) stores -- COPY the
│                                 #   gfx11-neutral pieces of libr3d/r3d_common.h
├── r3dx_args.h                   # shim operand readers: r3d_geti_or / r3d_opt(rad_arg_in) /
│                                 #   r3d_has / r3d_addr / r3d_rows_pitch / R3D_NO / r3d_is_bf16
├── r3dx_launch.h                 # R3D_KNAME / R3D_KLAUNCH(<<<...,0,stream>>>) / R3D_KLAUNCH_S
│                                 #   (static LDS) / R3D_DYN_LDS macros
├── r3dx_rows.cpp                 # PURE HOST C++ (no ROCm needed to compile):
│                                 #   - constraint tables  static const RadConstraint cXxx[] = {…};
│                                 #   - schemas           canonical-subset pattern (§1b)
│                                 #   - kKernels[]        ROW_DEV_NOTUNE(...) rows, one per band
│                                 #   - kInfo             { RAD_PLUGIN_KERNEL, "libr3dx", "0.1.0",
│                                 #                          "<desc>", L3X_BUILD_TARGET }
│                                 #   - the 7 mandatory exports + optional ones you need
├── r3dx_<fusion>.hip             # ONE translation unit per fused kernel, containing ALL THREE
│                                 #   layers (the libr3d contract — see §3):
│                                 #     __global__ kernel → extern "C" launcher → extern "C" shim
└── (optional) r3dx_selftest.cpp  # dlopen + catalog dump + --case <row> invocation
```

Device-side building blocks already installed with the engine (in-tree under `kernelcommon/`,
*not* installed — vendor the ones you need): `rad_gpu_wmma_gfx11.h` (16x16x16 `v_wmma`),
`rad_gpu_fp8_wmma_gfx11.h`, `rad_gpu_gdn_wmma_gfx11.h`, `rad_gpu_fwht_gfx11.h`,
`rad_gpu_hc_f16_gfx11.h`, `rad_gpu_moe_sort_gfx11.h`, `rad_gpu_router_topk_gfx11.h`,
`rad_tiling.h`, `rad_gpu_fuse.h` (collective-fusion hook: `RAD_FUSE_PFX`/`RAD_FUSE_UPFX`/
`RAD_FUSE_IS_R4D`/`RAD_FUSE_AR_ONLY` — see `r3d_fuse.cpp`, 11 lines).

**RDNA3 (gfx1100) instruction set you may use** (from `libr3d/CMakeLists.txt`): `v_dot2acc_f32_f16`,
16x16x16 `v_wmma`, `v_cvt_pkrtz_f16_f32`, DPP16, `v_permlanex16`. **Not** gfx12-only: no
`global_load_tr_b128`. Wave32 only. Software decode of quantised weights is the norm (the *lane
map*, not a missing instruction, is why).

---

## 3. The `.hip` unit contract (kernel → launcher → shim, one TU)

From `libr3d/r3d_model_bf16.hip` (the canonical unit) — every device file has exactly three layers:

```cpp
// ============ LAYER 1: the __global__ kernel =========================================
// - templated on thread geometry, __launch_bounds__ed; address-space(1) pointers for
//   operands (lets the compiler emit flat/scratch-safe loads);
// - no printf / assert / recursion / VLA; args <= 768 B; static+dynamic LDS <= 64 KiB;
// - reads dtypes & geometry from the launcher's validated arguments only.
template <int THR, int GROUP, int WDT>
__global__ __launch_bounds__(THR)
void r3d_xxx_kernel(const ushort* __restrict w, const float* __restrict scales, …) { … }

// ============ LAYER 2: extern "C" launcher (the tuning surface) =======================
// - long pointers + int geometry + long stream; allocates NOTHING, synchronises NOTHING;
// - returns -1 null operand, -2 extent, -3 pitch, -4 hip failure (the r3d_* convention);
// - launched as r3d_xxx_kernel<<<grid, THR, 0, stream>>>(...) via R3D_KLAUNCH.
extern "C" int r3d_xxx_launch(const void* w, int64_t n, int64_t k, float* out,
                              long stream) { … }

// ============ LAYER 3: extern "C" shim  (RadLaunchFn) =================================
// int r3d_rad_xxx(const RadArgs* a, RadStream stream);
// - dtype comes from the TENSOR (a->operands[i]), row count from the OPERAND -- never from
//   parameter M (M is the band ceiling); pitch via r3d_rows_pitch; extents via R3D_NEED /
//   r3d_launch_ok checks -> R3D_NO / RAD_E_* on violation;
// - reads scalars with r3d_geti_or / r3d_opt(rad_arg_in(...)); absent optional operand =
//   null RadTensor.data (NOT a short operand list);
// - scratch: bytes sized by the row's `scratch` fn, handed in via RadArgs -- never hipMalloc;
// - then calls the launcher with `stream`.
```

**RadStream rules (enforced by name at the queue level):** the engine's `RadStream` *is* the AQL
queue. Inside a launch you may use **only** `hipLaunchKernel`/`<<<>>>`/`hipLaunchKernelGGL`,
`hipMemcpyAsync`, `hipMemcpy2DAsync`, `hipMemsetAsync`, plus `hipStreamSynchronize` (never from
within a launch), `hipMemset`, `hipGetLastError`/`hipPeekAtLastError`. `hipEventRecord`/
`hipStreamWaitEvent` are **refused by name**. No rocBLAS, no MIOpen, no hipRTC, no cooperative
launches. No `printf`/`assert` (hostcall at first launch; `-DNDEBUG` outside Debug).

---

## 4. Step-by-step recipe: idea → loaded `.so`

1. **Pick the op.** Existing op in `docs/OPS.md` (→ canonical schema subset, checked against
   libref automatically) or a new fusion op (→ local `kSchemas[]`, spechub pattern, and document it
   — `tools/ops_doc_check.sh` under `ctest -R ops_doc` checks table rows against `rad-schemas`).
2. **Write the fusion in one TU** (`r3dx_<fusion>.hip`): layers 1–3 per §3. Reuse `kernelcommon/
   rad_gpu_*_gfx11.h` blocks; keep `-ffp-contract=off` semantics (rad_hipify adds it) so results
   match the no-FMA oracle.
3. **Declare the row(s)** in `r3dx_rows.cpp`: constraint tables (`C_EQ/C_GE/C_IN/C_P2P`), one
   `ROW_DEV_NOTUNE(...)` per band with an honest `priority` (copy libr3d's ladder: `R3D_PRIO_ONLY
   = 50`, `*_GEMM_FP8/M16/VOCAB_M1 = 60`, `*_GEMM_TILED = 40`, `*_GEMM_RAGGED = 30` — higher wins
   *within your plugin*; `R3D_PRIO_ONLY + 10` is the established "beat everything in-plugin" idiom
   used for `moe_router_gemm_topk_scatter_upto64`). Set `replaces` = the conventional-op chain when
   it's a fusion (rad-kbench byte-compares against that chain). Add `opd_shape` unless tools can do
   without. If the row keeps state between launches, do **not** claim it in `rad_kernel_concurrent`
   (and list it under the stateful-prefix convention, e.g. `"ar_"`, `"gemm_nt_q_w4a16asym_m64"`).
4. **Export the ABI** (§1a): version + `RAD_PLUGIN_ABI_LAYOUT_EXPORT` + info + schema + kernel
   exports; `kInfo.build_target` = your real `GPU_TARGETS` list, space-joined.
5. **Write CMakeLists.txt** (§1c dual-mode idiom) and build against the installed prefix on the
   host (`-DCMAKE_PREFIX_PATH=/tmp/radiance-prefix`).
6. **Pre-install test** with the build tree as a home:
   `RADIANCE_HOME=$PWD/build/radiance_home:<installed-home> rad-info --plugins` — the loader
   prints every refusal (ABI mismatch, layout mismatch, schema conflict, shadowing) *by name*.
7. **Verify** (§1d): `rad-kbench --kernels libr3dx,libr3d,libgeneric,libavx,libref --fixture …
   --op <op> --bench --report …` (fixtures + `-m model.rad`), plus a selftest dlopen check.
8. **Rank it**: add to `server.kernels:` / `--kernels` / `$RADIANCE_KERNELS` (e.g.
   `libr3dx,libr3d,libgeneric,libavx,libref`), or install into an earlier `$RADIANCE_HOME` home.
   Remember: a non-empty list is exclusive — name libref too.
9. **Ship**: `cmake --install build` → `<home>/kernels/libr3dx.so`; container run with
   `-v $PWD/build:/plugins -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance`.
10. **Later — merge or keep separate:** if the fusion graduates (stable, hot, needs libr3d
    helpers), fold the row + unit into `libr3d/` and re-run `ctest -L oot` to prove the
    out-of-tree build stays identical.

---

## 5. Gotchas checklist (things that will bite, with the fix)

| # | Gotcha | Fix / rule |
|---|---|---|
| 1 | **ABI version refusal** — plugin returns ≠ 50 → rejected by name with both numbers | return `RAD_ABI_VERSION` from the *installed* header; never hardcode 50 in a second place |
| 2 | **Layout fingerprint refusal** — FNV-1a over row structs differs (e.g. engine rebuilt with reordered fields) → rejected, both fingerprints printed | `RAD_PLUGIN_ABI_LAYOUT_EXPORT` written once per plugin; rebuild against the same prefix |
| 3 | **Positional rows** — trailing slots zero-init; a shifted field still *compiles* because `nullptr` converts to any function pointer | keep `capabilities` last; copy libr3d's row order verbatim when adapting rows |
| 4 | **`rad_build_kernel_schema_subset` aborts** on an op missing from the canonical 446-op table | new op → local `kSchemas[]` (spechub pattern), not the subset helper |
| 5 | **Schema locking** — first declarer in hierarchy order fixes an op's schema; later differing schema → load refusal, both named | same canonical op = same schema = safe; rename (don't re-mean) new fused ops |
| 6 | **Alphabetical load order** — unnamed libraries rank by filename; `"libr3d.so" < "libr3dx.so"` so a late-sorting new lib loses contested bands | explicit `--kernels`/`server.kernels` list; priority is *within-plugin only* |
| 7 | **Exclusive hierarchy** — naming some libraries loads *only* those | include `libavx`, `libref` (and `libgeneric` unless `rad_plugin_uses_generic` saves you) |
| 8 | **libref oracle** — f32 accum, RNE, no FMA, no reassociation; `-ffp-contract=off` is added by `rad_hipify` for you | never hand-contract in `.hip`; use `rad_plugin.h` conversions (truncating narrowing can't be checked) |
| 9 | **`build_target` is printed, not trusted** — loader reads code objects; wrong-gfx objects are dropped with a `target_covers` warning | honest `L3X_BUILD_TARGET`; pass `-DRAD_GPU_TARGETS=gfx1100;…` if you want chip objects |
| 10 | **RadStream purity** — `hipEventRecord`/`hipStreamWaitEvent` refused by name; no hipMalloc inside launches | scratch via the row's `scratch` fn; sync only via `hipStreamSynchronize` outside launches |
| 11 | **Resource ceilings** — args ≤ 768 B, LDS ≤ 64 KiB, no hostcall/printf/assert/recursion/VLA, uncompressed fat binary (`--no-offload-compress` is automatic) | split big argument structs; move constants to `__constant__`/template params |
| 12 | **Absent optional operand** = null `RadTensor.data`, not a shorter operand list | shim checks data pointer, never operand count, for optionality |
| 13 | **Constraints are necessary, not sufficient** — the loader picks rows without calling in; the shim re-validates | every constraint must be honoured by the kernel; every band edge must pass shim checks |
| 14 | **VOPD / LLVM 24** — `rad_hip_repeatable` disables VOPD unless `RAD_HIP_VOPD_REPEATABLE=ON` (host clang = AMD clang 24.0.0git); docker patches LLVM + sets it ON | set `-DRAD_HIP_VOPD_REPEATABLE=ON` for bench-identical numbers; else expect 1.4–3.5 % on fp8 prefill tiles |
| 15 | **Host/container split** — container `radiance` has no compiler; host has hipcc 7.17.0 (AMD clang 24) + cmake 4.5.1 + ninja; `/opt/radiance` exists only in the container | `docker cp radiance:/opt/radiance /tmp/radiance-prefix` once, build OOT on host, ship the `.so` (the `BUILD_ENV.md` workflow) |
| 16 | **OOT identity** — `rad_add_plugin` stamps `-cuid` from name+relpath so code objects are location-independent | keep file names/paths stable if you want `ctest -L oot` check 5 to pass |
| 17 | **Stateful rows & `rad_plugin_freed`** — state keyed by operand address must be dropped when the engine frees that memory | export `rad_plugin_freed` if you keep per-buffer counters; don't claim `rad_kernel_concurrent` for those rows |
| 18 | **HIP_STANDARD** — libr3d pins device code to **17** (standalone default is C++20 host) | `set_target_properties(libr3dx PROPERTIES HIP_STANDARD 17 …)` when copying libr3d device code |
| 19 | **`rad_row_macros.h` isn't installed** | vendor the 26-line header or write positional aggregates directly |
| 20 | **Fusion honesty** — `replaces` makes rad-kbench byte-compare your fusion against its own chain; `opd_shape` divergences are named skips | fill `replaces` for every fusion; leave `opd_shape` null only if tools can skip the operand |

---

## 6. Verified environment facts (this machine, 2026-12-14)

- Host: hipcc `7.17.0-0000000`, **AMD clang 24.0.0git**, `/opt/rocm/bin/hipcc`; cmake 4.5.1; ninja;
  g++/clang++. Container `radiance` (image `stilldeadcode/radiance:latest`): runtime-only, no
  compiler; `/opt/radiance` = installed prefix; models at `/models` (bind
  `/run/media/nerdrx/Lex/Strata/models/radiance`).
- Installed prefix: `RADIANCE_ABI_VERSION 50`; `RAD_HIP_FOUND ON`; `RAD_HIP_RUNTIME
  /opt/rocm/lib/libamdhip64.so`; `RAD_GPU_TARGETS "gfx1201;gfx12-generic;gfx11-generic;gfx1151"`;
  `RAD_PLUGIN_OUT` default `${CMAKE_BINARY_DIR}/radiance_home`; `RAD_PLUGIN_INSTALL_HOME` =
  `${RADIANCE_HOME}` = `/opt/radiance/share/radiance`; `radiance::abi` carries
  `RAD_DEFAULT_HOME="/opt/radiance/share/radiance";RAD_HAVE_HIP=1;__HIP_PLATFORM_AMD__=1`.
- `rad-info --plugins` (container, gfx1100 present): ranking **libavx (356/356) → libr3d (245
  kernels / 69 schemas, built for gfx11-generic gfx1151) → spechub → libgeneric (316/266) →
  libref (356/356, reference)**; glm/libhalo/libr4d decline this machine.
- `abi/rad_op_schemas.h`: **446 canonical ops**; every planned RDNA3 fusion target op is present
  (`mhc_*`, `ihc_*`, `ar_mhc_post*`, `ar_ln_had_quant_i8`, `rms_mod*`, `hc_*`, `gdn_gated_rmsnorm`,
  `moe_gemm_q`, `gated_quant_fp8`, `gemm_nt_q_gated`, `ar_rmsnorm_*`, `raon_*` …) → **subset
  pattern works for the whole port**; `mtp_couple_*` (spechub) are the local-table exception.
- Upstream: codeberg.org/StillDeadcode/radiance @ `acd90986892f8c6da16342989a24fc4850191d2a`,
  "Radiance 2.9.0", 2026-12-10. Docs that exist: PLUGIN/KERNELS/ARCHITECTURES/MOE-W4/QWEN4-35B/
  DOCKER/OPS/TOOLS (+ GUIDE); 404s: KERNELS_RDNA3, RDNA3, HYPERCONNECTION, QUANT, RECIPES, BUILD.
