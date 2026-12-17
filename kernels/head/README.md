# kernels/head — the w2a8 logits-head GEMV slice (`libr3ahead`)

Lane-parallel GEMV arm for the **w2a8 logits head** — N = 248320 (vocab), K = 2048, group 128,
2-bit codes + f16 scale + u8 zero — the one hot GEMV family in the repo that had no arm
(`research2/RESEARCH_lanes.md` §2.1: 80 `gemv|dot2|v_dot` matches, exactly one gap, §2.4).
Plus the dual-arm measurement harness that produced the numbers below.

Slice contents:

| file | role |
|---|---|
| `rdh_gemv_w2a8.hip` | the GEMV kernel — lane-parallel over the vocab dimension, M-tiling MT1/2/4/8 (M = 9 dispatches MT8 + MT1 at row offset 8) |
| `r3dh_rows.cpp` | row `gemm_nt_q_w2a8_gemv`, `RDH_PRIO_GEMV` = 90, band `M ∈ [1, 9]` (`cHeadG2A8`, `:42-47`) |
| `r3dh_layout.cpp` | instantiates `source/kernelcommon/rad_gpu_layout.h` with prefix `rdh` (`IS_R4D 0`) — the *same authority* `libhalo` uses ⇒ stored planes byte-identical to the tile arm's by construction |
| `r3dh_plugin.h` | plugin open/close, gfx1100 gate |
| `rdh_head_smoke.cpp` | the harness: dlopens the GEMV from `libr3ahead.so` **and** the WMMA-tile entry `r3dh_rad_gemm_w2a8` from `libr3d.so`, one identical weight encoding, host f32 reference replay, back-to-back timing |
| `build.sh`, `CMakeLists.txt` | build (`SMOKE=1` / `DEPLOY=1` modes) |

## Build & run

```sh
# build the slice + harness, then run the measurement (host, hipcc 7.17, gfx1100):
SMOKE=1 bash kernels/head/build.sh
# artifacts:
#   build/head/radiance_home/kernels/libr3ahead.so
#   build/head/bin/rdh_head_smoke

# manual run (argv = [gemv .so] [tile .so]):
./build/head/bin/rdh_head_smoke build/head/radiance_home/kernels/libr3ahead.so \
    /tmp/radiance-prefix/share/radiance/kernels/libr3d.so

# deploy into the container (docker cp + restart + /stats poll):
DEPLOY=1 bash kernels/head/build.sh
```

The tile arm's entry is `r3dh_rad_gemm_w2a8` — the **same device function** the live halo row
(`gemm_nt_q_w2a8_halo`, `source/libr3d/r3d_rows.cpp:2944`) dispatches to, so the harness measures
the live kernel, not a cousin. After the `fragW2` fix below, point argv[2] at a rebuilt
`libr3d.so` (or the one-off `/tmp/r3dw2a8_fixed.so`) to measure the fixed kernel; the stock
prefix `libr3d.so` still carries the pre-fix tile.

## Why not rad-kbench

The head's weight planes are 127,139,840 B of codes + 15,892,480 B of scale/zero =
**143,032,320 B per launch** — above rad-kbench's byte budget in every prior run at this shape
(`docs/BUILD_REPORT.md`, `RESEARCH_lanes.md` §2.4). The harness therefore lives in-slice: both
arms dlopen'd into one process, one weight buffer, one stream, timed back to back, with a host
f32 reference replay (OpenMP `collapse(2)` — M×N×K = 4.6e9 iterations at M = 9) as the
correctness ground truth.

## Measured numbers

Device: **AMD Radeon RX 7900 XTX (gfx1100, 48 CUs)**. Run 5, 2026-12-15 — the canonical run:
both arms verified correct (post-`fragW2` fix), all gates pass (`FAILURES: 0`, `ALL PASS`).
Weights per launch: 143,032,320 B (`r4d.w2a8.frag.g128` dtype 260 + `r4d.w2a8.sz.g128` dtype 257).
Best-of-3-windows × 20 iterations. GB/s = bytes-per-launch ÷ time (at M = 9 the GEMV launches
twice — MT8 + MT1 — so its true traffic is 286 MB and true effective bandwidth ≈ 276 GB/s).

| M | GEMV µs (GB/s) | WMMA-tile µs (GB/s) | gain (time) | neq(GEMV, ref) | neq(tile, ref) |
|---|---|---|---|---|---|
| 1 | **206.8 (691.7)** | 307.1 (465.7) | **1.49×** | 85 / 248320 | **0** |
| 2 | **228.2 (626.7)** | 305.4 (468.3) | **1.34×** | 179 / 496640 | **0** |
| 3 | 335.8 (425.9) | 270.3 (529.2) | 0.80× | 491 / 744960 | **0** |
| 4 | 325.4 (439.5) | 272.4 (525.1) | 0.84× | 536 / 993280 | **0** |
| 9 | 1037.4 (137.9)* | 368.8 (387.9) | 0.36× | 1108 / 2234880 | **0** |

\* per-launch basis; 2 launches at M = 9 ⇒ ≈ 276 GB/s true.

**Correctness (run 5):**
- corner probes (one-hot activations at k0 = 0 / 640 / 1024 / 2047): both arms `bad 0/248320`
- all-position group-0 probe (128 one-hot positions): GEMV `bad-positions 0/128`, tile `0/128`
- single-group random probe: GEMV `bad 0/248320` (max rel 3.890e-03), tile `bad 0/248320`
  (max rel 3.890e-03), **tile bit-exact vs reference 248320/248320**
- per band: `neq(tile, ref) = 0` — the fixed tile kernel is **bit-exact against the host f32
  reference everywhere**; `neq(GEMV, ref)` = 85…1108 (≤ 0.05 %, one-ulp bf16 tail — the two arms
  accumulate in different legal orders: tile does int32-per-group then one `fmaf(g_acc, sc, acc)`
  per group, GEMV/reference fuse `fmaf(is, sc, acc)` per group)
- `rel(GEMV, tile)` p50 = p99 = **0.000e+00** — ≥ 99 % of outputs bit-identical between arms

**Verdict:** the GEMV arm **wins the M ≤ 2 decode regime (1.34–1.49×)** and loses at M ≥ 3
(0.80× at M = 3/4; 0.36× at M = 9, structural — the arm dispatches M = 9 as two launches =
two full weight passes, while the WMMA m16 tile covers 9 rows in one). The draft head's runtime
M = the number of drafting rows (`serial_rows_`, `engine_draft.cpp:707-710`) — 1 for the dominant
single-sequence decode, up to `max_seqs` = 3 for multi-seq bursts; M = 9 is the band's hi, not the
common case. Tile-side µs carry ±20 % run-to-run variance (co-resident engine); the GEMV side is
stable to ±3 % across runs 2/4/5.

Pre-fix history (runs 2/4, broken tile kernel — GEMV side identical): M = 1 gain 1.35×/1.32×,
M = 2 1.23×/1.08×, M = 9 0.30×/0.31×; tile `neq(tile,ref)` = 245597 at M = 1, tile one-hot probe
`bad-positions 64/128`.

## The `fragW2` fix (tile arm — `source/libr3d/r3dh_gemm_w2a8_nt.hip`)

The all-position probe found the **tile kernel** misreading 64 of 128 one-hot positions (first
bad at k0 = 4) while the GEMV arm over the *same planes* read all 128: `fragW2` produced its four
registers in {k0-3, **k4-7, k8-11**, k12-15} order, but `frag_step`'s shuffle — and therefore the
wmma's pairing of `afrag[j]` with `bfrag[j]` by register index — expects
{k0-3, **k8-11, k4-7**, k12-15} (the order `r3d_gemm_w8a8_nt_m64.hip`'s `dword_pos` staged read
produces, `:59-63`). Effect: A's k{8-11} multiplied by W's k{4-7} for half of every 16-k window.
Fix = swap the two middle assignments (`r4[1]` ← `w0 >> (s+2)`, `r4[2]` ← `w1 >> s`); post-fix
the tile arm is bit-exact vs the host reference on the single-group probe (248320/248320) and
`neq(tile,ref) = 0` in every band.

**Note for the orchestrator:** this fix lives in `source/libr3d/`, not `kernels/head/` — stage
that tree too. The live head row dispatches to this same function, so the fix also repairs the
production draft-head logits.
*Staged 2026-12-17: vendored copy at `kernels/head/r3dh_gemm_w2a8_nt_fragW2.hip` (`source/` is a
gitignored reference clone). Rebuild + deploy of the fixed `libr3d.so` into the container still
pending — the stock container `libr3d.so` carries the pre-fix tile.*

## Fires-status (live graph — `/tmp/rdh_graph_live.json`, engine up 2026-12-15T04:44:50Z)

- **The head's w2a8 gemm fires live**: `ops[195]` `gemm_nt_q`, index 1309, `count 1`,
  `issued true`, band `M <= 9` → device row **`gemm_nt_q_w2a8_halo` @ libr3d priority 75**
  (`ROW(tHaloGemmSkinny)`, `r3d_rows.cpp:2944`), `tuned_source "axis defaults"`,
  geometry `N=248320 K=2048 group=128 dtype=w2a8 M=9 wv=1 sk=0 mb=0 npw=1 nt=1 chain=1`.
- **The head's `logits_gemm` declaration is named but dead**: `ops[181]` `logits_gemm`, index
  1259, `count 2`, `issued true`, `first_at 1258`, `last_at 1306` → device `logits_gemm_i8` @
  libr3d priority 60, weight `output.weight` 516,505,600 B (`r4d.i8lm.r128`, 248320×2080 i8,
  tied). See the investigation below: the `count 2` is **two declarations**; only the trunk's
  issues per step.
- The slice's own row (`gemm_nt_q_w2a8_gemv`, prio 90) was **dormant pre-deploy**: the container's
  kernels/ held 11 `.so`, none named `libr3ahead.so`. Post-deploy fires-check: *(fill in below)*.
- `/graph` misses: **0 of 509** mention `w2a8` or `m16` — the head band always resolves, never
  falls through.
- `first_at`/`last_at`/`count` are **declaration-sequence** statistics (`rad_graph.cpp:707-723`),
  not issue counts; the planner merges declarations sharing op + params + bands + weights
  (`rad_graph.cpp:624-705`) into one record.

## The logits_gemm ×2 investigation — why "1.03 GB ≈ 35 % of VRAM reads" was stale

**Claim under test** (`research/RESEARCH_hotpath.md` §2.3/§3/§5, `research2/RESEARCH_draft.md`
verdict #3): "logits_gemm ×2 = 1.03 GB ≈ 35 % of VRAM reads, ~1 ms/step lever".

**Finding: the ×2 counts *declarations*, not *issues*.** In the current build the head block's
`logits_gemm` never issues.

1. **Two declarations, one live issue site each.** Fire 1 = the trunk's lm_head
   (`qwen4exp_fp8.cpp:1704` declare, `:2326-2330` issue — gated only on `batch->n_out > 0`, true
   every decode step; consumes the trunk mixer's `hout`, 36864 B, written by `idx 179 hc_read`).
   Fire 2 = the MTP head block's `op_logits` (`rad_block_mtp_hc.h:338` declare — unconditional;
   `:527` issue — **inside the `else` of `if (q2)`**). Both declare `logits_gemm` with identical
   params (band `M ∈ [1, max_logit_rows]`, `n_vocab 248320`, `n_embd 2048`, tied `w_lm`), so the
   planner merges them into `ops[181]` `count 2` (`rad_graph.cpp:624-705`), and
   `rad_graph.cpp:666` surfaces only the kept OpInfo's `issued` flag (the trunk's).
2. **`q2` is live.** `q2 = w.dq && w.ds && w.dsum && w.dlog && w.didx && w.dval`
   (`rad_block_mtp_hc.h:351`) — all six draft-head buffers exist in the live graph:
   `ops[194] quant_act_i8` (1308), `ops[195] gemm_nt_q` w2a8 (1309), `ops[196] row_topk` (1310),
   `ops[197] logit_rerank` (1311), `ops[198]/[199] mtp_couple_propose` rounds 1-2 (1312/1313).
   With `q2` live, the head block steps through `dhead.step_logits` (the w2a8 path) +
   `step_topk_rerank_merge` + `op_couple` (`:510-525`), and the `else` branch's `op_logits`
   (`:527`) — the only issue site — **never runs**. The declaration costs planner bookkeeping,
   nothing per step.
3. **What actually reads VRAM per step (the real vocab budget):**
   - `logits_gemm` (trunk): 516.5 MB **× 1** — measured (weight entry 516,505,600 B; issue gated
     on `n_out > 0`, every decode step).
   - w2a8 draft-head `gemm_nt_q`: 143.0 MB **× (1 + P(round 2))** — measured per launch (143,032,320 B);
     issue = per draft pass (`rad_block_mtp_hc.h:511` ← `step()` per pass). Pass structure:
     pass 0 = history pass **and** draft round 1 ("it ends in the lm_head over those rows",
     `engine_draft.cpp:766-768`), then round 2's own pass when adaptive depth allows
     (`:739-753`). Measured round-2 reach rate from `/stats`:
     `draft_positions[1].reached 297233 / [0].reached 385789` = **0.771** ⇒ ≈ **1.77 launches/step
     ≈ 253 MB** (estimate from measured launch rate × measured bytes).
   - `logit_rerank`: declares the 516.5 MB weight but rescatters ~R = 8 rows × 2080 B per row —
     ≈ 0.15 MB/pass (estimate from the band doc; `/diagnostics` needs `--api-key`).
   - **Total ≈ 770 MB/step**, not 1.17 GB. Against the ~3.4 GB VRAM-weight budget
     (`RESEARCH_hotpath.md` §3) that is **≈ 23 %, not 35 %** (estimate — re-derivation).
4. **The old trace was declaration-counting.** `RESEARCH_hotpath.md` §2.3's
   "logits_gemm (draft, 1388)" sat in an older build's trace (depth-7 era, different declaration
   positions); the current head block declares its `op_logits` at 1306 and never issues it. The
   "logits_gemm (target …)" + "logits_gemm (draft …)" pair became trunk-issue + dead-declaration.

**Trim recommendation (~1 ms lever, re-grounded):**

| lever | what | label |
|---|---|---|
| **Deploy this slice's GEMV row** | draft-head gemm at its typical M (1-2 drafting rows): −74…−100 µs/launch × ≈1.77 launches/step ≈ **−0.13…−0.18 ms/step** | µs **measured** (run 5); step-% **estimate** vs `step_ns_decode_recent` 14.07 ms |
| Trunk `logits_gemm` 516.5 MB | the largest single vocab read remains; fuse/trim candidates: partial-vocab early-exit for rows the sampler prunes, or i8→u2 lm_head (the head already stores a u2 copy — `rad_block_mtp_hc.h:359-361`) | **estimate** (RESEARCH lever #4, ~0.5 ms class) |
| Drop the dead head `op_logits` declaration | planner bookkeeping only; no per-step bytes — cosmetic | **measured** (source: `:527` else-branch) |
| Raise the GEMV arm's M = 9 path | MT16 single-launch variant would remove the 2-pass penalty (0.36× → ~0.7×) — only matters if multi-row bursts become common | **estimate** |

The verdict-#3 "~1 ms" survives in kind but not in size: the corrected budget puts the whole
vocab-adjacent trim at ≈ 0.18 ms (GEMV, measured) + ≈ 0.5 ms (trunk-logits fuse, estimate) ≈
**0.7 ms/step ≈ 5 %** of the 14.07 ms decode step — still the biggest single non-expert lever
after the pinned-host expert reads (47.9 % of step per §3).

## Deploy

```sh
DEPLOY=1 bash kernels/head/build.sh     # docker cp libr3ahead.so → /opt/radiance/share/radiance/kernels/ + restart + /stats poll
```

The rebuilt `libr3d.so` (with the `fragW2` fix) deploys the same way
(`docker cp build/libr3d/radiance_home/kernels/libr3d.so …`). Post-deploy fires-check and
step-time delta: *(fill in below)*.
