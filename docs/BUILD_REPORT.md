# BUILD_REPORT — kernels/libr3dx (the canonical libr3dx plugin skeleton)

Date: 2026-12-14 · Repo: `/run/media/nerdrx/Lex/Hermes/rdna3-fusions` (branch `main`, no git
commands run here — the orchestrator commits) · Target: **gfx1100** (RX 7900 XTX) · Host: ROCm 7.17.

Status: **the loop closes end-to-end.** A real `libr3dx.so` compiles from `build.sh` on the host,
loads in the engine, passes the selftest (`PASS: 0 checks failed`) and passes rad-kbench
(**1388/1388, 0 failed**) against both recorded fixtures with the new `.so` under test.

---

## 1. Environment and exact commands

Tool versions (measured on the host, 2026-12-14):

| tool | version | notes |
|---|---|---|
| hipcc | HIP 7.17.0-0000000, `/opt/rocm/bin/hipcc` | AMD clang 24.0.0git (`bdc35841c97ff51400273b91d7bc05c96e19c2d9`) |
| cmake | 4.5.1 | `-G Ninja` |
| ninja | 1.13.2 | |
| container `radiance` | engine + prebuilt tools only (`/opt/radiance/bin`: rad-kbench, rad-info, rad-schemas, rad-convert, rad-export, rad-sidecar, rad-tokcheck, r3d/r4d/halo selftests) | **no compiler inside** — host hipcc builds, container runs kbench |

One-time prefix export (the container has the engine headers + `radiance-config.cmake` but no
compiler; the host builds against a copy):

```bash
docker cp radiance:/opt/radiance /tmp/radiance-prefix     # -> $PREFIX/lib/cmake/radiance/radiance-config.cmake
```

The whole loop is one command (`build.sh` defaults: `PREFIX=/tmp/radiance-prefix`,
`BUILD_DIR=$REPO/build/libr3dx`, `GPU_TARGETS=gfx1100`, `SELFTEST=0`, `KBENCH=0`):

```bash
SELFTEST=1 KBENCH=1 bash kernels/libr3dx/build.sh
```

What `build.sh` runs, in order:

```bash
# 1. configure (dual-mode: works in-tree via the top-level project AND standalone)
cmake -S kernels/libr3dx -B build/libr3dx -G Ninja \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DCMAKE_PREFIX_PATH=/tmp/radiance-prefix \
      -DRAD_GPU_TARGETS=gfx1100 \
      -DR3DX_SELFTEST=ON                       # only when SELFTEST=1
# 2. build -> build/libr3dx/radiance_home/kernels/libr3dx.so (+ bin/r3dx_selftest when SELFTEST=1)
cmake --build build/libr3dx
# 3. selftest: ABI version, layout fingerprint, row/schema cross-check, codec round-trips,
#    5 device cases with red-zone sentinels
./build/libr3dx/bin/r3dx_selftest build/libr3dx/radiance_home/kernels/libr3dx.so
# 4. kbench: the container has the engine, so copy the artifacts in and run there
docker exec radiance sh -c 'mkdir -p /tmp/r3dx'   # NOTE: busybox — see gotcha 1
docker cp build/libr3dx/radiance_home/kernels/libr3dx.so  radiance:/tmp/r3dx/
docker cp source/data/kernels.rkb      radiance:/tmp/r3dx/
docker cp source/data/kernels_moe.rkb  radiance:/tmp/r3dx/
docker exec radiance /opt/radiance/bin/rad-kbench \
    --home /opt/radiance/share/radiance \
    --kernels /tmp/r3dx/libr3dx.so:libref \
    --fixture /tmp/r3dx/kernels.rkb --fixture /tmp/r3dx/kernels_moe.rkb
```

Exit code 0 = all stages passed. Reproducibility: `rad_add_plugin` assigns each HIP source a
location-independent CUID (`-cuid=<sha256(plugin/relpath)[:16]>`), so code objects are identical
wherever the plugin is built.

---

## 2. What was built

### kernels/libr3dx/ — the skeleton (11 files)

| file | lines | role |
|---|---|---|
| `rad_row_macros.h` | 30 | **vendored** DSL (`NELEM/ROW/NOTUNE/C_EQ/C_LE/C_GE/C_DIV/C_IN/C_P2P/ROW_DEV/ROW_DEV_NOTUNE`) — not installed with the ABI headers (gotcha 2) |
| `r3dx_common.h` | 164 | device helpers: wave32 guard, `ldg_u16/u32/f32`, `r3dx_xor_lane<N>`, `block_sum<NTHREADS>`, `wave_max`, wmma wrappers, `wave_slot_count()`, `kLdsCap` |
| `r3dx_args.h` | 213 | host arg accessors (`r3dx_geti/gets/getf/opt/has/pgeti_or/pgets`), dtype-name parser, `R3DX_WAVE=32`, `R3DX_ACT_GROUP=128`, `R3DX_FP8_BLOCK=128` |
| `r3dx_codecs.h` | — | bf16/f16/e4m3/e5m2/int8 codecs, bit-for-bit mirrors of `rad_plugin.h` (selftest verifies over 1,049,271 encoder values) |
| `r3dx_launch.h` | 33 | `R3DX_KLAUNCH`, `R3DX_KLAUNCH_S`, `R3DX_KNAME` + host-mode fallbacks |
| `r3dx.h` | 54 | plugin contract: launcher (ptrs as longs, geometry as ints, stream as long; returns 0/-1/-2/-3/-4) and shim (`RadLaunchFn`) |
| `r3dx_rmsnorm.hip` | 223 | **the ONE example unit, 3-layer contract**: kernel → launcher → shim (+ `r3dx_shape_rmsnorm`) |
| `r3dx_rows.cpp` | 253 | 12-row table (1 real + 11 inert stubs), `plugin_schemas()` via `rad_build_kernel_schema_subset`, `rad_plugin_open` (gfx11 node scan) |
| `r3dx_selftest.cpp` | 396 | offline verifier: ABI/fingerprint/rows/schemas, codec round-trips, 5 device cases with `0xDE` red-zone sentinels |
| `CMakeLists.txt` | 69 | dual-mode (in-tree `if(NOT COMMAND rad_add_plugin)` bootstrap + standalone), `rad_plugin_gpu_targets(R3DX_GPU_TARGETS "^gfx11")`, self-skip message when the list is empty |
| `build.sh` | 74 | the exact commands of §1, env-knob driven |

### kernels/extra/ — stretch staging (2 headers, no .hip yet)

| file | lines | role |
|---|---|---|
| `r3dx_extra_common.h` | 254 | device-only shared helpers in an **anonymous namespace** (two TUs include it; `#error`-guarded device-only): `kGroup=128`, `kGroupWide=256`, `kSumLanes=256`, `kCliffWaves=2048`/`kCliffWindow=32`, `kQThr=256`/`kQWaves`, `kHadGrp=128`, `bf2f/f2bf`, `block_sum<NTHREADS>`, `wave_max`, `r3dx_act_threads`, `r3dx_cliff_rows`, `r3dx_fwht_wave<HAD>`, `q8_top<I8>`, `q8_pack4<I8>(v0..v3,inv)`, `quant_groups<I8,SUB>`, `load4_bf16` |
| `r3dx_extra.h` | 84 | host declarations for the stretch units: `r3dx_dflash_conv_had_quant_i8g`, `r3dx_dflash_conv_add_rmsnorm` (+ `mult` — patched at wrap-up, was missing), `r3dx_gate_quant_fp8`, their shims and shape-hook prototypes. Pure host C++, so `r3dx_rows.cpp` compiles without ROCm |

### Artifacts

- `build/libr3dx/radiance_home/kernels/libr3dx.so` — **1,104,664 B** (built 17:08; link-only
  rebuild, sources unchanged since 08:18–08:35). `libr3dx 0.1.0`, kind=1 (`RAD_PLUGIN_KERNEL`),
  `build_target="gfx1100"`, ABI version 50, layout fingerprint **`0xf522516bd1b5d30b`**.
- `build/libr3dx/bin/r3dx_selftest` — 372,656 B.

### What did NOT compile (yet)

The stretch `.hip` units (`r3dx_dflash_conv.hip`, `r3dx_gate_quant.hip`) are **staged, not written**:
`kernels/extra/` holds the shared helpers and the exact host contract (prototypes above), and
everything needed to port them is mined and recorded in §6 — the port is a transcription job from
`source/libr4d/r4d_dflash_conv_fused.hip` and `r4d_fused_quant.hip`, not a research job. Their rows
(`dflash_conv_add_rmsnorm`, `dflash_conv_had_quant_i8g`, `gate_quant_fp8`) sit in the table as inert
stubs, so the schema subset already locks in hierarchy order for them.

---

## 3. Verification results

### 3.1 Selftest (fresh run against the 17:08 `.so`, rc=0)

```
abi: version 50 (expected 50)
abi: layout fingerprint 0xf522516bd1b5d30b
plugin: libr3dx 0.1.0 kind=1 build_target="gfx1100"
static: 12 rows, 12 schemas in the plugin's subset
  rmsnorm_bf16                 op rmsnorm                    fam norm   prio 50 cons 1 [real]
  mhc_post_collapse_rmsnorm    ...  moe_gather_inv  moe_scatter_inv  gemm_nt_q_multi
  rmsnorm_ihc_junction  ihc_pre  ihc_post  dflash_conv_add_rmsnorm  dflash_conv_had_quant_i8g
  attn_paged_gate_quant  gate_quant_fp8                     (all "prio 50 cons 1 [STUB, inert]")
static: 1 real, 11 stub rows
codecs: ok (1049271 encoder values, full decoder spaces)
device: rmsnorm_bf16  M=3 n=64   xdt=bf16 wdt=bf16 -> rel-L2 1.68e-03, sentinel ok
device: rmsnorm_bf16  M=2 n=5120 xdt=bf16 wdt=none -> rel-L2 1.61e-03, sentinel ok
device: rmsnorm_bf16  M=8 n=256  xdt=bf16 wdt=f32  -> rel-L2 1.68e-03, sentinel ok
device: rmsnorm_bf16  M=4 n=384  xdt=f32  wdt=bf16 -> rel-L2 1.67e-03, sentinel ok
device: rmsnorm_bf16  M=1 n=32   xdt=bf16 wdt=none -> rel-L2 2.00e-03, sentinel ok
device: ok (5 cases run)
PASS: 0 checks failed
```

Red-zone OOB: every device case pads the output allocation by 64 words filled with `0xDE`; the
sentinel must survive the launch (it does — no kernel writes outside its operand).

### 3.2 rad-kbench (both fixtures, new `.so` under test, rc=0)

```
fixture   kernels.rkb:     724 case(s), v6, recorded 2026-11-14 from qwen3.8-27b-iq8r-dflash.rad
fixture   kernels_moe.rkb: 621 case(s), v6, recorded 2026-11-14 from qwen3.6-35b-a3b-iq8r.rad
reference libref, 1024 sampled position(s) an operand plus the full norm
libraries libr3dx@0.1.0 libref@0.1.0 (under test: libr3dx libref)
1388 checked, 1388 passed, 0 failed, 17 skipped, 0 diverged, 0 capped. worst rel_l2 = 3.442e-03
memory:  60 case(s) ran inside guarded allocations, 0 wrote outside one
47 of 368 declared kernel row(s) ran; not reached: libr3dx 11, libref 310 (--report names them)
time:    load 0.15 s, draw 39.97 s, hash 0.38 s, upload 0.03 s, launch 0.00 s (libr3dx 0.00 s),
         readback 0.02 s, compare 0.38 s, cache 0.31 s; 41.37 s wall
```

**Per-row outcome for libr3dx**: 12 rows declared, 1 reached — `rmsnorm_bf16` (the only real row),
passed. The other 11 are stubs and were *not reached* by design (inert placeholders whose schemas
lock in hierarchy order; they carry no launchable geometry until a sibling swaps them). The
`worst rel_l2 = 3.442e-03` belongs to libref's own rows, not libr3dx's (libr3dx's five device cases
measure 1.61e-03–2.00e-03).

**The 17 skips (refusal reason, not failures)**: `embed_lookup` (one case needs 7.10–7.12 GiB) and
`logits_gemm` (7.11–7.28 GiB) — over the 3.44 GiB per-case budget; raise `--max-bytes` to check them.

**Contention with the live engine**: the engine shares the XTX with the benchmark. Correctness is
unaffected (rel-L2 vs the cached libref reference is deterministic; launch time 0.00 s shows no
visible queuing), but wall-clock comparisons across runs are not meaningful while the engine is
live. `draw 39.97 s` dominates the 41.37 s wall and is host-side, not GPU-bound.

**Red-zone OOB (kbench side)**: 60 cases ran inside guarded allocations, 0 wrote outside one.

---

## 4. Gotchas hit (and resolved) in this build

1. **Container shell is busybox, and `mkdir` is not on PATH.** `docker exec radiance mkdir -p …`
   fails with `OCI runtime exec failed: … exec: "mkdir": executable file not found in $PATH`
   (exit 127) because `/bin/sh -> /usr/bin/busybox` and the applet needs a shell. Fix in
   `build.sh`: `docker exec radiance sh -c 'mkdir -p /tmp/r3dx'`.
2. **`rad_row_macros.h` is not installed with the ABI headers** (`source/abi/` ships only
   `rad_abi.h`, `rad_op_schemas.h`, …). Vendored verbatim (30 lines) so a sibling's row reads
   exactly like libr3d's.
3. **`RAD_GPU_TARGETS` defaults to `gfx1201;gfx12-generic;gfx11-generic;gfx1151`** — gfx1100 is
   not in it. `rad_plugin_gpu_targets("^gfx11")` can therefore yield an empty list; the CMakeLists
   prints "not built" and `return()`s instead of failing. Always pass `-DRAD_GPU_TARGETS=gfx1100`
   (build.sh does).
4. **`rad_add_plugin` needs the HIP language enabled at `project()` scope** — otherwise it
   FATAL_ERRORs with a message that does not name the cause. The standalone bootstrap uses
   `project(libr3dx LANGUAGES CXX HIP)`.
5. **CMake leaves `CMAKE_DEPFILE_FLAGS_HIP` / `CMAKE_INCLUDE_SYSTEM_FLAG_HIP` empty**, so a bare
   `add_library` records no header deps and a header edit relinks around stale objects. Using
   `rad_add_plugin` (which calls `rad_hip_rule_fixes`) avoids this — do not hand-roll the target.
6. **The engine rejects a compressed fat binary at first launch.** `rad_hipify` forces
   `--no-offload-compress` on both compile and link; a manual hipcc build must add it too.
7. **`-ffp-contract=off` is mandatory** for quantised cross-rank ops (an FMA on either side breaks
   the replicated-state invariant by ~1 ULP). Set by `rad_hipify`; keep it for any manual build.
8. **LLVM 24's VOPD pairing is not repeatable** (pointer-keyed load-cache). `rad_hip_repeatable`
   disables VOPD unless `RAD_HIP_VOPD_REPEATABLE=ON` (the docker image patches libLLVM; the host
   clang does not) — costs 1.4–3.5% on fp8 prefill tiles, irrelevant to these ops, but explains
   why host-built code differs slightly from container-built code.
9. **Device asserts are hostcalls and the engine's queues have no hostcall buffer** → `NDEBUG` is
   required in device builds (`RelWithDebInfo` → `-O3 -DNDEBUG -g0` via `rad_hipify`).
10. **A plugin `.so` must land in `$RADIANCE_HOME/<kind>/kernels/`** or the loader never scans it.
    `rad_add_plugin` sets `LIBRARY_OUTPUT_DIRECTORY` to `${RAD_PLUGIN_OUT}/kernels`; a direct-hipcc
    fallback must reproduce that path (here: `build/libr3dx/radiance_home/kernels/`).
11. **First declarer in hierarchy order locks an op's schema**, and load order is alphabetical
    (`libr3d.so` < `libr3dx.so`) — rank explicitly in the hierarchy list; `libref` is appended last
    as the oracle (`--kernels /tmp/r3dx/libr3dx.so:libref`).
12. **Constraint keys must be parameters the op declares** in `rad_op_schemas.h` (static phase
    checks), with one escape: the stub key `r3dx_stub` (`cStub[] = { C_EQ("r3dx_stub", 1) }`),
    which no schema declares — that is what keeps the 11 stub rows inert but countable.
13. **A row runs device cases in the selftest only if its `opd_shape` is non-null** and its launch
    differs from `r3dx_stub_launch` (dlsym'd). Stub rows are skipped automatically; adding rows
    never breaks the device phase (it iterates the hardcoded `kDevCases` table, not the rows).
14. **`rad-kbench` skips cases whose operands exceed the 3.44 GiB budget** (embed_lookup,
    logits_gemm) — a skip, not a failure; `--max-bytes` raises it.
15. **kbench caches reference results** (`/opt/radiance/share/radiance/cache/kbench/3b56eac3a42eb6b8`):
    1328 of the results came from cache; use `--no-cache` to force a full reference recompute.
16. **`r3dx_extra.h`'s `r3dx_dflash_conv_add_rmsnorm` launcher was missing `float mult`** — found
    on the final re-read (the header's own comment promises "wadd/mult … default 0 / 1" and the
    r4d body multiplies by `mult`). Patched at wrap-up: the prototype now carries
    `float wadd, float mult, …` (21 params).
17. **`block_sum` arity differs between libraries**: r4d's `block_sum<NW>` takes the **wave**
    count; r3dx's `block_sum<NTHREADS>` takes the **thread** count (256, not 8). The port must
    convert (`r3dx_extra_common.h` already exposes the r3dx form).
18. **`q8_pack4` takes four floats + inv**: `q8_pack4<I8>(v0, v1, v2, v3, inv)` — not `(v, inv)`.
19. **Shape hooks in libr3dx fill `RadOpdDesc` manually** (field-by-field, per
    `r3dx_shape_rmsnorm`, r3dx_rmsnorm.hip:200–223) — the r4d `opd(...)`/`R4D_PICK(list)` macro
    idiom is not available out-of-tree; do not copy it verbatim.
20. **`gate_had_quant_iq8r` and `gate_had_quant_i8g` are two ROWS of the SAME op**
    (`gate_had_quant_i8g`, r4d_rows.cpp:5029/5035), distinguished by the `group` constraint
    (128 vs 256) — the canonical table has no `rot` parameter for the gate family; rotated formats
    are separate ops. Land three rows (`gate_quant_fp8`, `gate_had_quant_i8g`,
    `gate_had_quant_iq8r`) over two ops, all pointing at one shim.

---

## 5. Integration notes — how a sibling slots a kernel in

The row table is the single integration surface. From `r3dx_rows.cpp:93–99` (the recipe, verbatim):

1. **Write `<op>.hip`** — kernel → launcher → shim, copied from `r3dx_rmsnorm.hip`. The launcher
   takes pointers as longs, geometry as ints, a stream as a long, allocates nothing, synchronises
   on nothing, and returns 0 or a negative code (-1 null pointer, -2 bad extent, -3 bad pitch,
   -4 HIP launch failed). The shim reads operands via `r3dx_args.h`, takes the dtype from the
   **tensor** (not the `dtype` parameter) and the row count from the **operand** (not `M`, which is
   the band's upper bound), checks strides, returns a RAD status.
2. **Add the unit to `CMakeLists.txt`'s `R3DX_HIP_SOURCES`** — one entry per `.hip` (a plain path,
   or `"path|extra flags"` as libr3d's `R3D_UNITS` allow). `../extra/<name>.hip` works:
   `rad_add_plugin` resolves sources absolutely and derives the CUID from
   `<plugin>/<relpath>`. If a unit includes a `kernels/extra/` header, add
   `${CMAKE_CURRENT_SOURCE_DIR}/../extra` to the `rad_add_plugin(... INCLUDES ...)` list.
3. **Declare the shim + shape-hook prototypes in `r3dx.h`** (host C++ only — `r3dx_rows.cpp`
   must compile without ROCm). `kernels/extra/r3dx_extra.h` already declares the stretch ones.
4. **Replace the stub row's `cStub` with the real constraints, `r3dx_stub_launch` with the shim,
   and fill in the prose** (the schema's doc strings in `rad_op_schemas.h` are the source). The
   `plugin_schemas()` registration needs no edit — it walks the rows.

Row-macro contract — `ROW_DEV_NOTUNE` expands to 15 slots, in order:
`name, op, fam, comp_prose, shp_prose, dt_prose, prio, ROW(cons)` → then `NOTUNE` (`nullptr, 0,
nullptr`), two `nullptr`s, then the six call slots `launch, scratch, layout, relayout, opd_shape,
unrelayout`. Constraint macros: `C_EQ/C_LE/C_GE/C_DIV` (int keys), `C_IN` (string key), `C_P2P`.
Priority ladder: `R3DX_PRIO_ONLY = 50` (same as libr3d) — a sibling may raise it for a tuned row
that should outrank a default. Every constraint key must be a parameter the op declares
(`kRadSp_*` in `source/abi/rad_op_schemas.h`), except the `r3dx_stub` escape key.

**Sibling status at hand-off** (per the orchestrator):

- `kernels/hc/` builds as **`librhc`** (own CMakeLists/build.sh/README; `hch_*` prefixes;
  `hch_ihc_bf16.hip`, `hch_mhc.hip`, `hch_stretch.hip`, `hch_fuse.cpp`) — it covers the
  `ihc_pre`/`ihc_post`/`rmsnorm_ihc_junction`/`mhc_post_collapse_rmsnorm` stub family.
- `kernels/moe/` builds as **`libr3dx`** with **4 real rows** (`r3dx_moe_gather.hip`,
  `r3dx_moe_scatter.hip`, `r3dx_gemm_nt_bf16_multi.hip`, `r3dx_gemm_i8a8_multi.hip`) — the
  orchestrator **merges the MoE rows into this skeleton's stub rows** (`moe_gather_inv`,
  `moe_scatter_inv`, `gemm_nt_q_multi`) at integration. Merge = take moe's constraint tables,
  shims and shape hooks over the stub rows; the schema subset and static-phase cross-check need no
  further edits.
- `kernels/extra/` (this coder) stages the DFlash2 + gate-quant fusions: helpers and prototypes are
  written, the two `.hip` units are a transcription of `source/libr4d/r4d_dflash_conv_fused.hip`
  (402 lines) and `r4d_fused_quant.hip` (gate body at 343–431, emit at 985–1038, shims at
  1240–1385) minus the `ar_*` all-reduce machinery, the `CH`/chain layer (r3dx has no chained
  launch) and the `situ` activation arm (the two-source gate path rejects mode > 2).

### Mined facts for the stretch port (so nobody re-reads the ABI brief twice)

- **DFlash had_quant** (op `dflash_conv_had_quant_i8g`, `kRadSp_262`/`kRadSo_297`): operands
  `IN("x") [T,H] bf16, IN("delta") [T,taps*NG] bf16, WGT("base") [taps,H] bf16, OUT("q") [T,H]
  int8, OUT("scale") [T,H/group] f32`; x/q/scale must be disjoint. Guard ladder (r4d:239–299):
  nulls → `RAD_E_INVAL`; dtype absent-or-bf16; five required operands with exact ranks
  (`x==2, d>=2, q==2, sc==2`); disjointness; `T` 1..65535, `H` ≤ 0x7fffffff; `q->shape == [T,H]`;
  taps ∈ {2,4}, `group_size` pow2 4..128, `NG` > 0, `block_size` pow2; `group` ∈ {128,256};
  `H % qgrp == 0 && H % cgrp == 0 && NG == H/cgrp`; `sc->shape == [T, H/qgrp]`; pitch/alignment
  checks (`xp&3`, `qp&3`, 8-byte base align) → `RAD_E_STRIDE`/`RAD_E_ALIGN`. Body: one workgroup
  per token row, `kQThr=256` threads, each wave owns `nkb = H/qgrp` scale groups
  (`for kb = wave; kb < nkb; kb += kQWaves`), each lane 4 contiguous columns; conv → bf16 round →
  `r3dx_fwht_wave<128>` (unnormalised; fold `kRotScale = 0.08838834764831845f` into the scale) →
  symmetric int8 per group. `SUB=2` = IQ8R's 256-wide group (one scale over two 128-wide
  rotations).
- **DFlash add_rmsnorm** (op `dflash_conv_add_rmsnorm`, `kRadSp_263`/`kRadSo_298`): same conv
  prefix, then `x = bf16(x + h2)` in place and `y = bf16(x * rsqrt(mean(x²)+eps) * (w + wadd) *
  mult)`; `src/x/y` disjoint; `w` is f32-or-bf16 (`wf32` switch); reduction partition matches
  `kSumLanes = 256`.
- **Gate** (op `gate_quant_fp8` / `gate_had_quant_i8g`, both `kRadSp_257` = `{M, n, group, dtype,
  act, x_groups}` / `kRadSo_79`): body template `<ACT, I8, ROT, SUB>`; ACT 0 silu / 1 sigmoid
  (default here) / 2 none; the activation is rounded to bf16 **before** the multiply (skipping the
  round trip changes the output); ROT requires `n % 128 == 0`; SUB=2 int8-only, `n % 256 == 0`.
  Work split: `thr = min(nkb, r3dx_act_threads(M,n)/32) * 32`, one wave per 128- (or 256-) column
  group, `for kb = wave; kb < nkb; kb += thr/32`. Grouped-x path (`x_groups > 1`): x holds stacked
  `[M, n/xg]` planes; `x_grp_stride = xg*M*xp`.
- **Constraint tables to copy** (r4d_rows.cpp:2186–2200, 1887–1902):
  `cDflashConvHadQuantI8g = { C_GE("T",1), C_LE("T",65535), C_DIV("hidden_size",128),
  C_GE("hidden_size",128), C_GE("taps",2), C_LE("taps",4), C_DIV("group_size",4),
  C_GE("group_size",4), C_LE("group_size",128), C_DIV("group",128), C_GE("group",128),
  C_LE("group",256), C_IN("dtype","bf16") }`;
  `cDflashConvAddRmsNorm = { C_GE("T",1), C_LE("T",65535), C_DIV("hidden_size",32),
  C_GE("hidden_size",32), C_GE("taps",2), C_LE("taps",4), C_GE("group_size",1),
  C_LE("group_size",256), C_IN("dtype","bf16") }`;
  `cQuantActFp8 = { C_DIV("n",4), C_EQ("group",128), C_IN("dtype","bf16") }`;
  `cHadQuantActFp8 = { C_DIV("n",128), C_EQ("group",128), C_IN("dtype","bf16") }`;
  `cHadQuantActIq8r = { C_DIV("n",256), C_EQ("group",256), C_IN("dtype","bf16") }`.
- **Shape hooks** (manual `out->` fill): dflash had_quant `{opd(D,T,H), opd(D,T,taps*NG),
  opd(D,taps,H), opd(RAD_I8,T,H), opd(RAD_F32,T,H/grp)}` with `D` from the `dtype` param
  (default bf16), guard `H % group == 0`; dflash add_rmsnorm same minus `group`, `w` = `RAD_F32`;
  gate `{opd(D,M,n), opd(D,xg*M,n/xg), opd(RAD_F8E4M3|M,n), opd(RAD_F32,M,ceil(n/g)), opd(D,M,n)}`
  with `g ∈ {128,256}` and `xg` default 1 (`xg>1` requires `n%xg==0 && (n/xg)%g==0`). r3dx's
  `r3dx_shape_gate_had_quant_i8g` variant uses `RAD_I8` for the codes.

---

## 6. Open items

- The two stretch `.hip` units (§2/§5) — staged, not compiled.
- `--report` was not passed to rad-kbench, so the 47 reached rows are not individually named in the
  log; re-run with `--report` if per-row naming is wanted for the audit.
- `kernels/moe/` builds as its own `libr3dx` — the orchestrator's merge into this skeleton's stub
  rows is the integration step (see §5).
