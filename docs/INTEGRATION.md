# INTEGRATION — the three slices as one drop-in set (2026-12-14)

How `kernels/hc/`, `kernels/moe/` and `kernels/libr3dx/` were merged into a single
coexisting plugin hierarchy, and what was verified after the merge.

## The collision, and why three plugins won

The MoE slice and the skeleton both named their output `libr3dx.so`, and the skeleton's
row table carried stubs for ops the other two slices implement for real. Two options:

1. **Merge everything into one `libr3dx`** — rejected: the slices vendored *different*
   header sets (MoE: verbatim `r3d_*` full copies from `source/libr3d`; skeleton: trimmed
   `r3dx_*` subset) and declare incompatible `r3dx.h` contracts (umbrella vs prototypes).
   Surgery on verified code for cosmetic uniformity.
2. **Three coexisting plugins** — chosen: radiance natively loads a hierarchy of kernel
   `.so`s (`$RADIANCE_HOME/kernels/`, per-op first-match-wins, ABI v50). Each slice stays
   exactly as its coder verified it.

Merge actions taken:

- **Renamed** the MoE plugin identity `libr3dx` → `libr3dmoe` (CMakeLists `project()` /
  `rad_add_plugin()`, `RadPluginInfo.name`, README). Source files keep their `r3dx_*` names;
  only the plugin/output identity changed. No symbol collisions between the three `.so`s
  (distinct shim names; shared vendored helpers are static-inline).
- **Pruned 7 stub rows** from the skeleton (`kernels/libr3dx/r3dx_rows.cpp`):
  `mhc_post_collapse_rmsnorm`, `rmsnorm_ihc_junction`, `ihc_pre`, `ihc_post` → real bodies in
  **librhc**; `moe_gather_inv`, `moe_scatter_inv`, `gemm_nt_q_multi` → real rows in
  **libr3dmoe**. Pruning matters because *first declarer in hierarchy order locks an op's
  schema* — stubs left in place would have locked "reserved" schemas ahead of the real rows.
  Skeleton now: 1 real exemplar (`rmsnorm_bf16`) + 4 inert future stubs (`dflash_conv_add_rmsnorm`,
  `dflash_conv_had_quant_i8g`, `attn_paged_gate_quant`, `gate_quant_fp8`) = 5 rows.
- **Rebuilt all three** clean from the renamed/pruned sources (host hipcc 7.17 / gfx1100):
  `build/moe/…/libr3dmoe.so` (1,909,504 B), `build/libr3dx/…/libr3dx.so` (1,103,432 B),
  `build/librhc/…/librhc.so` (3,482,232 B).
- **Installed all three into the container's home** `/opt/radiance/share/radiance/kernels/` —
  the canonical drop-in location. Hierarchy: `librhc.so : libr3dmoe.so : libr3dx.so : libref`
  (priority 50 = libr3d's; rank explicitly — file-name order alone is not enough).

## Post-merge verification (all re-run after rename/prune)

| check | result |
|---|---|
| skeleton selftest vs pruned `.so` | **PASS, 0 failed** — "5 rows, 5 schemas; 1 real, 4 stubs" |
| MoE GPU smoke vs `libr3dmoe.so` | **ALL PASS (0)** — scatter/gather 128/128 + 128/128 exact, i8a8 group law 96/96, bf16 multi-dots 48/48, worst ulp 0 |
| rad-kbench, `libr3dmoe.so` alone (moe fixture) | **605/605 passed**, all 4 rows reached, worst rel_l2 3.319e-03 |
| rad-kbench, combined `librhc:libr3dmoe:libr3dx:libref` (both fixtures) | **2088/2088 passed, 0 failed, 0 diverged**, worst rel_l2 3.442e-03; 776 guarded allocations, 0 OOB |
| combined census | not-reached: librhc 9 (fixtures never request fused hc ops), libr3dmoe 4 (graph issues unfused singles), libr3dx 4 (= exactly the inert stubs), libgeneric 284, libref 312 |

The `rmsnorm_bf16` exemplar row ran 60 cases in the combined hierarchy and passed all 60
while **shadowing libgeneric's row** — the skeleton's shadowing contract, proven live.

## Gotchas found during integration

1. **`--home` injects its `kernels/` dir into the hierarchy.** A stale same-stem `.so` in
   home *shadows* the `--kernels` one: the first combined runs reported a 12-row `libr3dx`
   (the old skeleton build) even though `/tmp` held the new 5-row file. Symptom: census
   numbers that contradict the `.so` you just built. Fix: refresh home, or use distinct
   stems. (`rad-kbench` also keeps a reference-result cache — "1312 from the cache" — but
   the census came from the loaded files, not the cache.)
2. **The container is busybox**: no `mkdir`/`ls` on PATH — `docker exec radiance sh -c '…'`
   for applets; `docker cp` needs the parent dir to exist (or an explicit filename).
3. **hipcc treats a positional `.so` as source** — link plugin libs with `-L<dir> -l<name>`,
   never as a bare argument.
4. **Dormant rows are the expected state**: the engine graph currently issues the *unfused*
   singles (`hc_read`/`hc_write`/`hc_write_read`, `moe_gemm_q`, …), so kbench never selects
   the fused rows. They activate when the graph/binding names the fused ops (post-merge into
   libr3d or a config that requests them) — no rebuild needed. The two mHC `replaces` hooks
   in `librhc` can already be checked byte-for-byte today via `--no-fusion`.

## What "drop into radiance later" looks like

The three `.so`s are installed and load together (abi 50, fingerprints verified). To make
the fused rows *fire*: point the engine's graph/binding at the fused op names
(`mhc_post_collapse_rmsnorm`, `moe_scatter_inv`/`moe_gather_inv`, `gemm_nt_q_multi`, …) —
e.g. via the hierarchy + a graph that requests them — or merge the winners into `libr3d`
proper (the stated end-game; `docs/BUILD_REPORT.md` §5 is the merge recipe).
Expected impact (from the research briefs, launch/traffic counts — not yet measured
end-to-end): ~80–160 launches/fwd saved on the hc path (≈0.5–1 ms of the 10.3–13.5 ms step)
plus ~80–160 on the MoE path; the 55–70% PCIe expert-streaming bottleneck stays where it is.

## Post-ship fix: the IQ8R boot collision, and parking `gemm_nt_q_multi` (2026-12-14 18:45)

The first engine boot with `libr3dmoe.so` loaded **and** IQ8R weights (the A/B test) died in
the declare phase — `no model started`, 66× `E declare`:

```
weight 'blk.N.attn_qg/k/v.weight' is wanted in two stored forms:
  'r4d.i8h.w.frag64' by gemm_nt_q_i8a8_halo_m16   (libr3d — relayouts the weight)
  '(as it is)'       by gemm_i8a8_multi_m16       (libr3dmoe — reads raw int8 groups)
A weight is stored once.
```

Diagnosis: under IQ4R the attn weights are trellis u4 codes, so libr3d's i8a8-halo row never
claims them — one claimant, no collision (that's why IQ4R boots fine). IQ8R stores them as
plain int8 group-128, and our `gemm_nt_q_multi` row's geometry (`M ≤ 16, K%128, group 128,
dtype i8a8/i8a8h`) matches the same bands — two loaded rows demanding two stored forms of one
weight. The row was dormant anyway (the graph issues `gemm_nt_q` singles; `gemm_nt_q_multi`
is never named).

**Fix: park the row** with an inert constraint (`C_EQ("r3dx_parked", 1)` — a key no schema
declares; the skeleton's `r3dx_stub` trick): schema still registers, no band is claimed, no
stored form is demanded. The original constraint table stays in place for the unpark.
**Unpark** when a graph names `gemm_nt_q_multi`, or at merge-into-libr3d time where halo's
relayout hook can cover the whole range ("a kernel that relayouts has to cover the whole range
or none of it"). `gemm_nt_multi` (bf16) was NOT parked — no collision (its form matches the
single bf16 rows).

Lesson for future slices: **declare-phase collisions are geometric, not graph-bound** — a row
whose constraints match a weight's quant/shape demands its stored form even when the graph
never selects it. Audit sibling rows' constraint overlap before loading a new plugin against
a different quant of the same model.
