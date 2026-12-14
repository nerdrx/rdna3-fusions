# PLAN — closing the RDNA3 fusion gap

## Why this exists
libr3d (RDNA3/gfx1100) = 69 op families. libr4d (RDNA4) = 178. **116 RDNA4-only families**, mostly
fusions for the hyper-connection MoE model class. Weaker RDNA4 cards outrun the XTX on kernel
depth, not silicon. This project ports the high-value fusions to RDNA3 as drop-in `.so` plugins.

## Method (structured, 3+3)

### Phase 1 — RESEARCH (3 subagents, parallel)
1. **Fusion ranking** (`research/RESEARCH_fusions.md`)
   - Diff libr4d vs libr3d op families; map the 116 RDNA4-only ops onto qwen4's issued hot path.
   - Rank by: launch-count saved, memory-traffic saved, matrix-core utilization, difficulty.
   - Deliverable: ranked top 8-12 + a "start here" top-3.
2. **Hot-path trace** (`research/RESEARCH_hotpath.md`)
   - Reconstruct the per-decode-step op chain from `/graph` (issued ops + bands + device kernels).
   - Rank bottlenecks: bandwidth vs launch-overhead vs compute. Estimate launches/token.
   - Answer: where does the 2× actually live (fusions? expert-on-card? MTP depth? precision?).
3. **ABI recipe** (`research/RESEARCH_plugin_abi.md`)
   - The exact path from "fused-kernel idea" → "loaded .so on gfx1100".
   - C ABI exports, RadOpSchema/RadKernelInfo/RadPluginInfo, CMake rad_add_plugin, out-of-tree
     build, rad-kbench verification, install/search-path (alphabetical hierarchy, libref oracle).

### Phase 2 — CODE (3 subagents, parallel; consumes Phase 1 briefs)
- Each coder takes a slice of the ranked fusion list and writes the HIP kernel + plugin scaffold.
- Verified against `rad-kbench --model <container> --bench` (correctness vs libref + OOB guards).
- Drop-in `.so` layout under `kernels/<family>/`.

## Decision rule for ranking (from the hot-path brief)
Decode is memory/PCIe-bound (expert tiering), so a fusion's value =
  (launches eliminated) + (bytes of intermediate traffic eliminated) − (kernel complexity).
Matrix-core-only gains (fp8/int8) are secondary here unless they also cut traffic.

## Drop-in contract
- New `.so` exports `rad_plugin_abi_version` + `rad_plugin_abi_layout` + `rad_plugin_info`
  (kind=RAD_PLUGIN_KERNEL, target "gfx1100") + `rad_kernel_schema_*` + `rad_kernel_*`.
- Compiled against the installed `abi/` headers alone (no engine rebuild).
- Loads from `$RADIANCE_HOME/kernels/*.so`; first matching kernel row wins (alphabetical order).
- Later: merge winners into libr3d proper.

## Open questions (research must answer)
- Can a new .so SHADOW/extend libr3d, or must it be merged? (alphabetical load order)
- Which of the 116 ops does qwen4 ACTUALLY issue (graph-confirmed) vs which are just available?
- Are the mhc/ihc collapse+norm fusions the right first target, or is the MoE gather/scatter
  inverted-index path bigger?

## Results (2026-12-14) — all three answered
1. **Shadow/extend, no merge required** — abi v50 hierarchies are per-op first-match-wins;
   three plugins (`librhc`, `libr3dmoe`, `libr3dx`) coexist, installed to the container's home
   `kernels/`. Merge into libr3d proper stays the stated end-game.
2. **Graph-confirmed**: qwen4 issues the *unfused* singles today (~243 hc-path + ~730 MoE-path
   launches/step); the fused rows are dormant until the graph/binding names them.
3. **Both first targets landed, plus the rank-#1**: `mhc_post_collapse_rmsnorm` (3→1),
   `rmsnorm_ihc_junction` (5→1) in `librhc`; the inverted-index MoE pair in `libr3dmoe`.
   14 real fused rows total; combined kbench 2088/2088 pass, 0 diverged.
   Detail: `docs/INTEGRATION.md`, `docs/BUILD_REPORT.md`.