# `kernels/hc/` — the hyper-connection fusion slice (librhc, gfx1100)

The **hc/mhc/ihc family is this model's hottest launch path**: the graph for
`qwen4-35b-a3b-iq8r.rad` confirms `hc_read`×82 + `hc_write`×82 + `hc_write_read`×79
≈ **243 launches per forward** on the hyper-connection path alone (4 residual streams,
hc=4, 80 connections + mixer, low-rank gate 256), out of ~1030–1340 launches per
decode step. Per `research/RESEARCH_hotpath.md` the step is 10.3–13.5 ms with PCIe
expert streaming at 55–70%, so **launch fusion is worth ≈5–10% of the step** — but the
ranked wins here are the ones that also **delete intermediate DRAM traffic**, because
compute is not the wall. This slice ports the RDNA4-only (libr4d) fused hc kernels to
`gfx1100` as a drop-in plugin, exactly the shape of the `kernels/moe/` and
`kernels/libr3dx/` siblings: one directory, no git, builds against the installed
prefix, verified by `rad-kbench` in the `radiance` container.

## What's in the slice — 9 rows, 3 `.hip` units

| # | row (kernel) | op | unit | fusion (conventional launches → 1) | graph relevance |
|---|---|---|---|---|---|
| 1 | `mhc_collapse_rmsnorm_bf16` | `mhc_collapse_rmsnorm` | `hch_mhc.hip` | collapse + RMSNorm (2 → 1) | #1 ranked fusion (`RESEARCH_fusions.md`) |
| 2 | `mhc_post_collapse_rmsnorm_bf16` | `mhc_post_collapse_rmsnorm` | `hch_mhc.hip` | mhc_post + collapse + RMSNorm (3 → 1) | #1 ranked fusion, hottest family |
| 3 | `ihc_pre_bf16` | `ihc_pre` | `hch_ihc_bf16.hip` | 1 → 1 (already fused upstream; ported for completeness) | hc path, ×40 layers |
| 4 | `ihc_post_bf16` | `ihc_post` | `hch_ihc_bf16.hip` | 1 → 1 | hc path |
| 5 | `rmsnorm_ihc_junction_bf16` | `rmsnorm_ihc_junction` | `hch_ihc_bf16.hip` | **5 → 1** (`add, rmsnorm, ihc_post, ihc_pre, rmsnorm`) | #4 ranked fusion; rmsnorm is a libgeneric fallback today |
| 6 | `gate_mul_bf16` | `gate_mul` | `hch_ihc_bf16.hip` | 1 → 1 (sigmoid gate applied with one rounding) | hc mixer |
| 7 | `hc_token_gate_eval_bf16` | `hc_token_gate_eval` | `hch_stretch.hip` | 1 → 1 (stretch #3) | token-gate steering |
| 8 | `hc_token_gate_add_bf16` | `hc_token_gate_add` | `hch_stretch.hip` | 1 → 1 (stretch #3) | token-gate steering |
| 9 | `hc_cast_tgate_add_bf16` | `hc_cast_tgate_add` | `hch_stretch.hip` | 1 → 1 with **one write-back** (stretch #3) | token-gate + MoE cast junction |

Rows 1–2 are the slice's headline (ranked #1); row 5 is ranked #4; rows 7–9 are the
"stretch" tier, included because 1–2 landed cleanly. Rows 3/4/6 are the junction's
constituent ops, ported so the junction row is verifiable against them individually.

## Fused-op semantics (operands in/out)

All operands bf16 unless noted; `M` = token rows, `n` = hidden width, `hc` = streams
(2..8; this model uses 4). Written from the ported bodies — see each unit's header
block for the upstream symbol map.

### 1. `mhc_collapse_rmsnorm_bf16` — port of `r4d_ds41_elem.hip:1935-2115,2266-2310`

- `x[m,i] = Σ_j pre[m][j] · ds_bf(h[m][j·n+i])` — collapse the hc streams with the
  pre-mix weights `pre [M,hc]`, **one rounding** (`ds_bf` = the upstream downscale
  scalar; no intermediate store of the collapse result).
- `y[m,i] = f32_to_bf16(bf(xc) · rsqrtf(mean(xc²)+eps) · (w[i]+wadd) · mult)` —
  grouped RMSNorm of the collapsed stream, weight `w [n]` plus optional additive
  `wadd` and multiplier `mult` folded in.
- Reads `h [M,hc·n]`, `pre [M,hc]`, `w [n]` (+opt `wadd`, `mult`); writes `x [M,n]`,
  `y [M,n]`. **Two conventional launches (mhc_collapse + rmsnorm) → one; `x` never
  round-trips — the norm consumes the collapse's output from registers.**
- Constraints: `M≥1, n≥1, 2≤hc≤8, dtype=bf16`. Publishes a `replaces` hook
  (`hch_fuse_mhc_collapse_rmsnorm`, 2 steps: `mhc_collapse {0,1,2}` → `rmsnorm {2,3,4}`).

### 2. `mhc_post_collapse_rmsnorm_bf16` — port of `r4d_ds41_elem.hip:2018-2115,2312-2358`

- `out[m][k·n+i] = f32_to_bf16(Σ_j comb[m][j][k]·h[m][j·n+i] + post[m][k]·x[m,i])` —
  the mHC post-mix: combine streams via `comb [M,hc·hc]` and add the residual `x`
  scaled by `post [M,hc]`.
- `xc[m,i] = Σ_k pre[m][k]·bf(out[m][k·n+i])` then `y = rmsnorm(xc)` — collapse +
  norm of the mixed stream, again from registers.
- Reads `x, h [M,hc·n], post [M,hc], comb [M,hc·hc], pre, w [n]`; writes
  `out [M,hc·n], xc [M,n], y [M,n]`. **Three conventional launches (mhc_post +
  mhc_collapse + rmsnorm) → one; the traffic win is three bf16 intermediates that
  never touch DRAM between steps.**
- Constraints: `M∈[1,65535], n∈[1,16384], 2≤hc≤8, dtype=bf16`. Publishes
  `hch_fuse_mhc_post_collapse_rmsnorm` (3 steps, nine operands: `mhc_post {0..4}` →
  `mhc_collapse {4,5,6}` → `rmsnorm {6,7,8}`).

### 3. `ihc_pre_bf16` — port of `r4d_ihc_bf16.hip` (upstream `r4d_ihc.h` math)

- `f = f32(h); r = 1/sqrt(Σ f²/(hc·n) + eps)` — L2-style scale over the whole token.
- `c[j] = (fn[j]·f)·r`; `pre[j] = sigmoid(c[j]·scale[0] + base[j]) + hc_eps` for
  `j<hc`; `x = bf16(Σ_j pre[j]·f[j])` — the input hyper-connection pre-mix.
- When `post` is present (rows==2·hc, two-entry scale):
  `post[j] = post_mag·sigmoid(c[hc+j]·scale[1] + base[hc+j]) + hc_eps`.
- Reads `h [M,hc·n]`, `fn`, `scale`, `base`, (+eps); writes `pre [M,hc]`, `x [M,n]`,
  (+opt `post`). 512-thread workgroup per token row (`kIhcThreads`, `hch_ihc.h:23`).

### 4. `ihc_post_bf16`

- `h[j][i] = bf16(post[j]·f32(y[i]) + f32(h[j][i]))` — in place on the hc streams:
  the post-mix scales the block output `y` by the per-stream gate `post` and adds it
  into the residual streams, one rounding.

### 5. `rmsnorm_ihc_junction_bf16` — the #4 fusion, 5 launches → 1

The iHC junction, in one launch: `[add,] rmsnorm, ihc_post, ihc_pre, rmsnorm` — the
block's sandwich norm, the post-mix into the streams, the next connection's pre-mix
from the same registers, and the next block's input norm. Every intermediate is
rounded exactly as the chain stores it, so the result is **byte-identical to
`add_bf16, rmsnorm_bf16, ihc_post_bf16, ihc_pre_bf16, rmsnorm_bf16` in sequence**
(documented claim of the upstream body; the port keeps it). One 512-thread workgroup
per token row. Reads `y [M,n]`, `h [M,hc·n]`, `post/pre/fn/scale/base`, (+opt `add`);
writes the residual streams, `x [M,n]`, and the gate vectors.

### 6. `gate_mul_bf16`

- `out = a · sigmoid(g)` with **one rounding**, eight entries per thread. The hc
  mixer's gated product as a standalone row (the junction row folds this math in).

### 7–9. Token-gate steering trio — port of `r4d_hc_bf16.hip` (stretch tier)

- `hc_token_gate_eval` / `hc_token_gate_add`: the token-gate steering law — plain
  add / geodesic (`hc_geodesic_coeffs`) / cosine projection, with the documented
  clamps and degenerate guards. `hc_token_gate_add` adds the steered gate into the
  hc stream; `eval` scores the gate without the add.
- `hc_cast_tgate_add`: cast + token-gate + add in one pass; **writes back once**
  (`hp[i] = f2bf(hr[cnt])`) — the single write-back is the fusion's win, since the
  conventional chain stores and reloads the cast result.
- Shared machinery: `hc_steer_reg`/`hc_steer_mem` steering law (`hch_stretch.hip`).

## Provenance & RDNA3 deltas

Everything is a **port of `source/libr4d/` (the RDNA4 library) with mechanical
renames** (`r4d_→hch_`, `R4D_→HCH_`); `source/` is a read-only reference clone, so
the slice vendors what it needs under its own directory. Per-symbol upstream line
maps live in each `.hip` unit's header block; the row table's provenance block in
`hch_rows.cpp` cites every constraint table and shape hook.

- `hch_mhc.hip` ← `r4d_ds41_elem.hip` (`kFzWave`/`kFzCols` + `fz_block_sum` :1758-1773,
  `ds_bf16`/`ds_bf` :50-57, `collapse_norm_*` :1935-2012, `post_collapse_norm_*`
  :2018-2115, bodies :2266-2358) + `r4d_ar_mhc_pcn.hip` (the AR variant —
  **deliberately not ported**; single-card slice, `RAD_FUSE_AR_ONLY 0` upstream).
- `hch_ihc_bf16.hip` ← `r4d_ihc_bf16.hip` (514 lines) + `r4d_ihc.h` (405) + the
  `ihc_post`/`gate_mul`/junction rows from `r4d_rows.cpp` / `r4d_shapes.cpp`.
- `hch_stretch.hip` ← `r4d_hc_bf16.hip` (7567 lines, subset: the token-gate trio
  + steering law; the F8/E4M3 mix paths, `wave_dot_swz`, `hc_project`,
  `hc_token_gate_pid`, `mtp_enter`, `hc_cast_route`, `hc_cast_add` are out of
  scope). `hch_gdn_wmma.h` is not vendored — the codec quartet is inlined.
- `hch_fuse.cpp` ← `r4d_fuse.cpp` (11 lines) + `kernelcommon/rad_gpu_fuse.h`
  (1155), reduced to the two mHC hooks; the knobs are applied by rename instead of
  macros (see the file's provenance header). `pi`, `struct Step`, `mirror_norm`
  and both hooks are verbatim.
- **RDNA3 deltas: effectively none in the device text.** `kFzWave = 32` and
  `kWave = 32` are upstream's own values; no gfx12-only instructions are used
  (`wave_dot_swz`, the sole `global_load_tr_b128` user, is not ported); the chained
  (`HCH_CH_EMIT`) variants stay for fidelity but a single gfx1100 card always takes
  the unchained branch. The one deliberate delta: `hch_cliff_rows` keeps **libr4d's**
  logic where the sibling `libr3dx` stub returns `rows` unchanged.
- Vendored `rad_row_macros.h` is byte-identical to both siblings' copies.

## Compile status (all verified 2026-12-14, host hipcc 7.17 / clang 24)

```text
# 1. acceptance floor: syntax-only per .hip against gfx1100          -> rc=0 ×3
cd kernels/hc && /opt/rocm/bin/hipcc -fsyntax-only -x hip --offload-arch=gfx1100 \
    -I/tmp/radiance_prefix/include/radiance -I. hch_mhc.hip hch_ihc_bf16.hip hch_stretch.hip
   (only diagnostic: clang++: warning: argument unused during compilation: '--hip-link')

# 2. host units (hipcc -x c++ mis-drives clang's cuda_wrappers vs glibc-16;
#    g++ is the correct host compiler — the sibling slices behave identically) -> rc=0 ×2
g++ -fsyntax-only -std=c++20 -I/tmp/radiance_prefix/include/radiance -I. hch_rows.cpp hch_fuse.cpp

# 3. full device codegen (beyond the floor)                          -> rc=0 ×3
/opt/rocm/bin/hipcc -c -x hip --offload-arch=gfx1100 -O2 \
    -I/tmp/radiance_prefix/include/radiance -I. <unit>.hip -o /tmp/<unit>.o
#   /tmp/hch_mhc.o 682368 B  /tmp/hch_ihc_bf16.o 1526248 B  /tmp/hch_stretch.o 88000 B
#   strings: amdgpu11.00-amd-amdhsa-unknown-gfx1100 (correct ISA)

# 4. dual-mode CMake build (the real deliverable path)               -> 6/6, zero warnings
cmake -S . -B /tmp/hcbuild -G Ninja -DCMAKE_PREFIX_PATH=/tmp/radiance_prefix -DRAD_GPU_TARGETS=gfx1100
cmake --build /tmp/hcbuild
#   [6/6] Linking HIP shared module radiance_home/kernels/librhc.so   (3482184 B, .hip_fatbin)
#   fatbin embeds exactly the 9 device kernels; dlopen smoke test:
#   abi_version=50  name=librhc version=0.1.0 target=gfx1100
#   kernel_count=9  schema_count=9  uses_generic=1  rad_plugin_open()=0 (RAD_OK)

# 5. one command runs 1-4 + the kbench leg:
PREFIX=/tmp/radiance_prefix KBENCH=1 ./kernels/hc/build.sh
```

The plugin registers through `rad_add_plugin` (dual-mode CMakeLists: standalone
`add_library` OR plugin-module when `RADIANCE_HOME` is found), exports
`rad_plugin_kernel_info/schemas/open/…` + `rad_plugin_uses_generic()=1` (the KFD
open scans `/sys/class/kfd/.../properties` for `gfx_target_version ∈ [110000,120000)`;
this host's node 1 = 110000 → `RAD_OK`).

## kbench verification (container `radiance`, gfx1100 AQL backend)

`build.sh`'s `KBENCH=1` leg copies the `.so` into the container's
`$RADIANCE_HOME/kernels/` (kbench addresses libraries by **name**) and replays the
shipped fixtures with `librhc` ranked ahead of `libref`:

```text
libraries    librhc@0.1.0 libgeneric@0.1.0 libref@0.1.0 (under test: librhc libgeneric libref)
2054 checked, 2054 passed, 0 failed, 17 skipped, 0 diverged, 0 capped. worst rel_l2 = 3.442e-03
726 case(s) ran inside guarded allocations, 0 wrote outside one
79 of 681 declared kernel row(s) ran; not reached: librhc 9, libgeneric 283, libref 310
```

**The library loads and passes everything it is asked — but its 9 rows are "not
reached" by any fixture**, and that is structural, not a defect: all three fixtures
(`kernels.rkb`, `kernels_moe.rkb`, and a fresh 2295-case recording from
`/models/qwen4-35b-a3b-iq8r.rad`) were recorded from `libref`, whose graph resolves
the hc path to `hc_read/hc_write/hc_write_read` — the *unfused* ops. The fused rows
fire when (a) the engine's resolved program requests them (after integration into
libr3d proper, or a graph recorded against r4d-style op names), or (b) kbench is
driven with `--record-rows`/`--all-rows` to synthesise rows for ops the container
graph never selects. The report's fusion-oracle table already credits the slice:
**librhc declares 2 fusion claims** (the two `replaces` hooks) and all 9 rows appear
in the per-kernel/op table with `device` domain and correct constraint coverage.

The 61 failed / 48 diverged cases in the wider 3-fixture replay belong to other
libraries' rows (`hc_read` host rows vs `ref_hc_read`, `sample_temp`) and are
pre-existing — none is a librhc row.

## Honest impact estimate (from graph counts, not promises)

- **Launches:** if the engine resolves the fused ops on this model's graph, the two
  mHC rows collapse 2–3 launches per collapse site and the junction row collapses 5
  → 1. `RESEARCH_fusions.md:51` sizes this at **~80–160 launches/fwd removed** out of
  ~243 hc-path launches; against ~1030–1340 launches/step at ~2–3 µs each that is
  the documented **0.5–1 ms (5–10%)** of the 10.3–13.5 ms step. On a step that is
  55–70% PCIe-bound, expect the low end until the fusion actually changes which ops
  the resolver picks — the slice alone does not rewrite the graph.
- **Traffic:** the mHC rows are the real win — `mhc_post_collapse_rmsnorm` keeps
  three bf16 intermediates (each up to `M·hc·n` = the 8192-wide residual stream per
  token) in registers instead of DRAM, and the junction keeps the whole
  norm→post→pre→norm chain register-resident. At hc=4, n=2048, bf16: one collapsed
  stream is 4 KiB/token; the fused paths save ~3 round-trips of that per site × ~40
  layers. This is intermediate-traffic elimination, the ranked-above criterion.
- **What is NOT claimed:** no 2×. Compute is not the wall; these fusions cannot move
  the PCIe streaming bound. The value is (1) fewer launches on the hottest path and
  (2) less DRAM traffic between hc ops, which compounds with the resident-stream
  property (`RESEARCH_fusions.md:51`).

## Integration notes / open questions

- **Load order:** `--kernels librhc:libref` (or `librhc:libgeneric:libref`) — first
  wins; the sibling `libr3dx` slice already stubs `mhc_post_collapse_rmsnorm`,
  `rmsnorm_ihc_junction`, `ihc_pre`, `ihc_post` with the same ops and schema, so
  merging this slice into libr3d proper means one of the two must yield (this slice
  has the ported bodies + `replaces` hooks; the stubs do not).
- **The rows are numerically unverified by kbench** (0 of 9 reached — see above).
  The device text is verbatim r4d with no RDNA3 deltas, and everything compiles,
  loads and declares correctly, but a numerical pass needs either an engine graph
  that requests the fused ops or a `--record-rows`-driven fixture. **This is the
  first thing to run after integration.**
- `hch_cliff_rows` deliberately keeps libr4d's cliff logic (libr3d's stub passes
  `rows` through) — flagged for audit since it is the one behavioural delta.
- The chained (`HCH_CH_EMIT`) code paths are dead on a single gfx1100 card; kept for
  fidelity with upstream and cheap to strip if the orchestrator prefers.
- Out of scope, deliberately: `hc_token_gate_pid` (`__launch_bounds__(1)`),
  `mtp_enter`, `hc_cast_route`, `hc_cast_add`, `hc_project`, the E4M3/F8 mix paths,
  and the `ar_` (AR-variant) mHC hooks.

## File map

| file | lines | role |
|---|---|---|
| `hch_mhc.hip` | 390 | slice item 1 — both mHC rows (kernel→launcher→shim ×3 layers) |
| `hch_ihc_bf16.hip` | 514 | slice item 2 — `ihc_pre`, `ihc_post`, `gate_mul`, `rmsnorm_ihc_junction` |
| `hch_stretch.hip` | 669 | slice item 3 — token-gate steering trio |
| `hch_rows.cpp` | 475 | the 9 `ROW_DEV_NOTUNE` rows, shape hooks, schema subset, 6 plugin exports, KFD open |
| `hch_fuse.cpp` | 170 | the two `replaces` fusion hooks (port of `rad_gpu_fuse.h`) |
| `hch.h`, `hch_args.h`, `hch_common.h`, `hch_chain.h`, `hch_emit.h`, `hch_ihc.h`, `hch_q8.h`, `hch_fwht.h`, `hch_gdn_args.h`, `hch_launch.h` | 1839 | vendored headers (mechanical `r4d_→hch_` renames; `rad_row_macros.h` byte-identical to siblings) |
| `hch_shapes.h` | 115 | ported shape builders (no `r4d_shapes.cpp` dependency) |
| `CMakeLists.txt` | 60 | dual-mode: standalone OR `rad_add_plugin` module, `^gfx11` target |
| `build.sh` | 74 | one-command build + optional `KBENCH=1` container replay |
