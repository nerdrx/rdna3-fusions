# RESEARCH_draft — speculative-decode headroom & the dormant-fusion activation recipe

Baseline: `qwen4-35b-a3b-uncensored-iq4r-v4.rad` (arch `qwen4exp`, 40 layers + MTP head,
256-expert MoE top-8, IQ4R trellis weights) on RX 7900 XTX (gfx1100), engine
`http://127.0.0.1:8080`, container `radiance` (radiance v2.9.0). Measured 2026-12-15,
engine uptime ~6134 s, 1–3 concurrent tool-calling requests (64k–112k-token prompts).

Commands used throughout:

```sh
curl -s http://127.0.0.1:8080/stats | python3 -m json.tool   # counters, draft_positions, requests[]
curl -s http://127.0.0.1:8080/server_info | python3 -m json.tool
curl -s http://127.0.0.1:8080/metrics
curl -s http://127.0.0.1:8080/graph > /tmp/graph.json        # plan, bands, misses
docker exec radiance sh -c 'ls /opt/radiance/share/radiance/kernels/'
docker logs radiance 2>&1 | grep -E 'chained|prefix|n-gram|speculation|draft depth'
cat /run/media/nerdrx/Lex/Strata/models/radiance/radiance.yaml   # READ-ONLY config
```

---

## 0. Verdict up front

**Tokens per step: ~2.03 today; the spec-decode well is nearly dry (≤ +0.10 tok, +5 %).**
The live cap is **2** (not 7 — the yaml was edited ~100 ms before this boot), the adaptive
window is `1..2`, and the controller already drafts depth 2 on only ~59 % of rows because
the marginal acceptance (pos-2 conditional 45.5 %) no longer pays for a full MTP-head round.
"Cap-4 beats cap-7 (+4–8 %)" is confirmed *as a principle* (deep probes are waste) but is
moot live: cap is 2. The real per-step headroom is elsewhere — expert placement/prefetch
(1.5–2×), batch scaling (3.2× at 3 streams), logits-path trim (~1 ms).

**Fusions: nothing is "woken" by config — every dormant row waits for an ARCH to name its
op.** The engine consults `replaces` hooks only as *coverage* at graph-build time
(`rad_graph.cpp:296`: "coverage, not advice"); firing is decided by
`arch names op (rad_op_declared) → plugin declares row → constraints/bands/priority select`.
`librhc`'s two mHC `replaces` hooks cannot fire on qwen4 without a model change (qwen4exp
never names `mhc_*`); `moe_scatter_inv`/`moe_gather_inv` need one arch-side buffer
(`Wire::inv`, a 3-line `decl_b` following `inkling2.cpp:768-770`) — the rows are already
installed and their constraints already match (256 ≤ 512 experts, top_k 8 ≤ 64, bf16).

---

## (a) Speculative decode

### a.1 Live configuration and the cap-7 ghost

`radiance.yaml` (read-only, mtime 2026-12-14 22:46:14 +0100; container StartedAt
2026-12-14T21:46:14Z — the file was edited immediately before this boot):

```yaml
num-speculative-tokens: 2
draft-window: adaptive
draft-verify: traversal   # lossless: verifies more drafts per step (arXiv 2505.12398 sec.4); draft_accept was 0.63
draft-coupling: on        # more accepted drafts on sampled requests; adaptive depth needs it
#draft-depth: adaptive    # conflicts with draft-window: adaptive (both pick depth)
#draft-depth-load: on     # with 5+ busy sequences, draft only what pays for its verify
```

Boot log confirms:

```
I speculation: 'mtp' drafts 2 token(s) a step in 2 serial pass(es); prompt lookup fills in for any sequence it declines
I draft depth: adaptive, 1..2; a sequence stops at the first draft emitted less than 10% of the time, and the depth moves at +2% at most every 8 steps
```

The "cap 7" in the task brief and in `research/RESEARCH_hotpath.md:113` is **stale**:
that document itself records "`num-speculative-tokens: 7` but `draft-window: adaptive`
settles at depth 2". All 1006 logged boots show 2. So the live question is not cap-4 vs
cap-7 but **cap-2 + adaptive vs raising the cap at all**.

### a.2 Live acceptance curve (`/stats`, uptime 6134 s)

```
draft_accept      0.7145
draft_positions   [{reached 249103, accepted 213970, rate 0.8590},
                   {reached  94300, accepted  42886, rate 0.4548}]
steps 136358 · steps_decode 130996 · steps_held 68602
step_ns_decode_best 10162232 (10.16 ms) · step_ns_decode_recent 10743536 (10.74 ms)
decode_tps 228.07 (2 streams) · prefix_hit_rate 0.8835
/metrics: draft_tokens_total 396646 · engine_steps_ahead_total 142696 · lookup_proposals_total 0
```

Derived from the counters (`draft.h:99-102` semantics: position *j* is reached only if
every earlier position was accepted; `reach_[j]`/`hit_[j]` are per-row):

| quantity | value | arithmetic |
|---|---|---|
| rows that drafted ≥1 token | 249 103 | `reach[0]` |
| rows that drafted 2 tokens | 147 543 (**59.2 %**) | `draft_tokens_total − reach[0]` = 396 646 − 249 103 |
| rows at depth 1 | 101 560 (40.8 %) | `reach[0] − 147 543` |
| pos-1 acceptance | 85.9 % | 213 970 / 249 103 |
| pos-2 acceptance, conditional on reaching | 45.5 % | 42 886 / 94 300 |
| **tokens per drafting row-step** | **2.03** | 1 + (213 970 + 42 886) / 249 103 |

Compare the old cap-7 era (hotpath §1): 90 % of verifies ran depth 2, acceptances
0.847/0.466/0.244/0.189/0.125, **2.24 tok/step**. Today's controller reaches depth 2 on
only 59 % of rows → 2.03 tok/step (−9 % tokens/step) but each step is cheaper — under
contention (52 % of decode steps are `steps_held`, 2–3 streams) the cost model prices
steps higher and prunes depth 2 more aggressively. That is the adaptive window working,
not regressing.

### a.3 What one draft position actually costs

The MTP head + sampler tail is plan array positions 185–227 (`mtp_enter` @ 185):
**43 plan positions, 23 issued** (1.7 % of the 1328 issued positions per forward):

```
[185] mtp_enter            -> mtp_enter_e4m3        @libr3d
[186-189] gemm_nt_q ×4     -> gemm_nt_q_iqr_m64     @libr3d     (head projections, IQ4R trellis)
[190] cast · [191-192] moe_gemm_q ×2 -> moe_gemm_iqr @libr3d    (head MoE)
[194] gemm_nt_q_gated      -> gemm_nt_q_gated_iqr_m16 @libr3d
[195-196] cast, quant_act_i8 -> @libgeneric
[197] gemm_nt_q (rng 1-9)  -> gemm_nt_q_w2a8_halo   @libr3d     (draft logits, 143 MB)
[198-199] row_topk, logit_rerank -> @libgeneric
[200-201] mtp_couple_propose ×2 -> spechub_mtp_couple_propose @spechub   (one per round)
[216-220,224] sample_temp/mask/topk/argmax/topp/pick -> @libgeneric
[225] mtp_trav_verify      -> spechub_mtp_trav_verify @spechub
```

Launch share is small (23/1328 = 1.7 %), but the *time* share is not: the draft path reads
the w2a8 head logits (143 MB) plus the head MoE experts, and `logits_gemm ×2`
(target i8 516 MB + draft) was already estimated at ~35 % of VRAM reads / ~1 ms per step
in `RESEARCH_hotpath.md` §5. A serial round is "2 serial passes" per the boot log, so a
deeper window re-runs head passes: **marginal cost of one extra draft position ≈ 0.5–0.9 ms**
(head-layer pass + logits + couple_propose + a wider verify row), against a step of
10.2–13.5 ms.

### a.4 The cap-4 vs cap-7 trade, quantified

Marginal expected accepted tokens per extra draft position (old-era conditional
acceptances 0.847/0.466/0.244/0.189/0.125):

| position | P(accept | reached) | marginal E[tokens] | cost of the round |
|---|---|---|---|---|
| 3 | 0.244 | 0.847×0.466×0.244 ≈ **+0.096** | ~0.5–0.9 ms | break-even to slightly negative |
| 4 | 0.189 | ≈ +0.018 | ~0.5–0.9 ms | negative |
| 5 | 0.125 | ≈ +0.002 | ~0.5–0.9 ms | clearly negative |
| 6–7 | — | ≈ +0.000 | ~0.5–0.9 ms each | pure waste |

So cap-7 spent ~2–3 extra head rounds per step buying ≈ +0.02 tokens: the "+4–8 %"
cap-4 win is exactly the value of keeping pos-3 (+0.096 tok ≈ +5 % of 2.03) while
dropping the pos-5..7 probes. The R9700 depth sweep agrees independently:
depth 0/2/3/4/5 → **138/215/204/192/173 tok/s, peak at 2** (hotpath §1).

Live, the adaptive controller has already internalised this: it drafts depth 2 on 59 % of
rows and stops a sequence "at the first draft emitted less than 10 % of the time, depth
moves at +2 % at most every 8 steps" (`draft.cpp`). **Raising the cap to 4 today would add
probe headroom, not tokens** — the controller would simply keep choosing 1–2 unless pos-3
acceptance recovers above ~24 % *and* head-round cost drops below ~0.5 ms.

### a.5 Why does the window settle at ~1–2? (cost, not coupling, not traversal)

- **Coupling** *helps*: `draft-coupling: on` raised `draft_accept` 0.63 → 0.71 (yaml
  comment + `/stats`). Not the brake.
- **Verify traversal** is lossless and cheap: one `spechub_mtp_trav_verify` launch per
  step verifies the whole bound draft (arXiv 2505.12398; `strings spechub.so` documents
  the FP32-mass target law / FP64 walk over `topo [M,2]`). Not the brake.
- **The draft head is the cost**: each extra position re-runs a serial MTP-head pass
  (4× `gemm_nt_q_iqr_m64` + 2× `moe_gemm_iqr` + w2a8 logits 143 MB + `couple_propose`),
  ≈ 0.5–0.9 ms, while marginal acceptance past pos-2 is ≤ 24 % and falling. The
  controller's step-time model (`draft.cpp:step_time()`, `cost_class()`) prices exactly
  this trade, and under contention (steps_held 52 %, 2–3 streams) the price side rises.
  ⇒ **drafting cost is the binding constraint**; the window settles where marginal yield
  ≈ marginal cost, which on this workload is depth 1–2.

### a.6 Would ngram/PLE-based drafting (spechub) propose better at depth 1–2?

**Untestable in this configuration, and probably not better:**

- `lookup_proposals_total = 0`, `lookup_held_total = 0` (`/metrics`): prompt-lookup never
  fires because "prompt lookup fills in for any sequence **it declines**" — the MTP head
  never declines.
- `--spec-ngram` is **either/or** with the head: `engine_bringup.cpp:2185` errors when
  `spec_ngram > 0 && drafter_.kind != RAD_DRAFT_NONE`. No hybrid exists in this build.
- The 19.07 GiB n-gram table (pinned RAM, `ngram-placement: ram`) is already consumed by
  the PLE ops in the graph (`ngram_ids` ×1, `ngram_hint` ×2, `embed_lookup_q` ×2 issued,
  @libgeneric) — same table, different consumer.
- MTP pos-1 acceptance is 85.9 %; ngram would have to beat that on tool-call JSON
  repetition to win, and it loses on free text. Verdict: **low expected value, one
  restart to test** (drop the head container, `--spec-ngram`, compare `draft_accept`).

### a.7 Would cap 4 + something else compound?

Marginally, and only under load: `#draft-depth-load: on` (commented out in the yaml —
"draft only what pays for its verify" with 5+ busy sequences) is the compounding
candidate, because today's pruning is contention-driven. With cap 4 + depth-load + the
logits-path trim (~1 ms, hotpath §5) the pos-3 probe becomes affordable again; expected
compound gain **+2–5 % tok/step**, not more. The 2× levers remain expert placement/PCIe
prefetch and batch scaling (hotpath §4).

---

## (b) Fusion activation

### b.1 How the engine consults `replaces` and chained launches

`replaces` is **not** an activation switch. From `source/core/build/rad_graph.cpp:296`:

> "A kernel with `replaces` declares, as data, the conventional chain it computes;
> rad-check checks it against that chain. This section is coverage, not advice: an op
> with no fusion is not a defect, and a fusion that did not fire is usually banded on
> purpose."

The fusions section (`rad_graph.cpp:290-440`) walks rows with `RAD_FUSE_PRESENT_ALL`,
skips `n_step < 2` ("a one-op chain is not a fusion", :316), calls
`replaces(params, n_params, …)` (:318) and reports `fuse_steps` (:386-422) /
`kernel_hooks` (:427-437) into `/graph`. **Firing** is decided upstream, per position:

1. the **arch names the op** — `rad_decl_op(b, "op", …)` / `rad_decl_op_optional`
   (`rad_builder.cpp:3160-3200`; `rad_op_declared(b, op)` at :3175);
2. a loaded **plugin declares a row** with that op name whose `RadConstraint`s match the
   geometry, at a priority the hierarchy allows (order: `libavx,libr3d,libr3dmoe,libr3dx,
   librhc,spechub,libgeneric,libref`; `R3DX_PRIO_ONLY = 50`);
3. the position is `issued` in the plan for the launch M-range.

**Chained launches** are engine-side (`aql.h:95`, `aql.cpp:485/684/1252/1463` —
"`n` chained launches onto `stream`, launch i storing i + 1 at `seen[i]`", capped by
`kChainUnbarredMax`). Enablement is **per model**, probed at bringup
(`engine_bringup.cpp:1650-1695`): on only where `RadArchProbe::chain_pays` measured a
gain (`RAD_CHAIN_SPEC` with a drafter / `RAD_CHAIN_ALWAYS`; env `RAD_CHAIN` overrides,
`RADIANCE_AQL_CHAIN=0` disables). R9700 evidence in the same block: Qwen3.8-27B IQ8R step
32.1→22.0 ms, Gemma 4 31B 35.8→27.6 ms, but routed Qwen3.6-35B-A3B **lost 1–2 %**
(grouped GEMMs have no chained form). Live boot: "chained launches: on -- the model's
plugin measured a gain with them".

### b.2 What is dormant, and exactly what wakes it

`/graph` device-band census (sums to 1631 = `len(order)`, a complete partition):

| plugin | op kinds | issues/forward | status |
|---|---|---|---|
| libr3d | 172 | 1245 | live (workhorse) |
| libgeneric | 50 | 350 | live |
| **libr3dx** | 3 | 33 | **live** (`rmsnorm_bf16` ×33) |
| **spechub** | 3 | 3 | **live** (`couple_propose` ×2, `trav_verify` ×1) |
| **librhc** | 0 | **0** | dormant — vocabulary mismatch |
| **libr3dmoe** | 0 | **0** | dormant — nothing names its ops |

Installed rows (`docker exec radiance ls /opt/radiance/share/radiance/kernels/` →
`glm libavx libgeneric libhalo libr3d libr3dmoe libr3dx libr4d libref librhc spechub`):

| family | rows (source) | what must name them | qwen4exp status |
|---|---|---|---|
| librhc mHC | `mhc_collapse_rmsnorm_bf16`, `mhc_post_collapse_rmsnorm_bf16` (`kernels/hc/hch_rows.cpp:302,315`) + the **two `replaces` hooks** (`kernels/hc/hch_fuse.cpp`, payloads = `rad_gpu_fuse.h:1087-1120`; the AR variant deliberately not ported) | `deepseek41.cpp:827/832` names `mhc_collapse_rmsnorm` / `mhc_post_collapse_rmsnorm` | **never named** — qwen4's HC vocabulary is `hc_read`/`hc_write`/`hc_write_read` (82+82+79 launches/step, all served by libr3d) |
| librhc IHC/gate | `ihc_pre_bf16`, `ihc_post_bf16`, `rmsnorm_ihc_junction_bf16`, `gate_mul_bf16` (`hch_rows.cpp:330-367`) | `hyv4flash_common.h`, `hyv4flash_attn.h`, `hyv4flash_dfly.h` | never named |
| librhc token gates | `hc_token_gate_eval/add_bf16`, `hc_cast_tgate_add_bf16` (`hch_rows.cpp:374-381`) | `rad_block_hc.h:690-730` — requires checkpoint `cvec->tgate_n_gates > 0` + `tgate_tbl`/`tgate_cfg` (early `RAD_OK` otherwise) | this checkpoint has no token gates (qwen4exp only reads `cvec->tgate_has_pid`, :952) |
| **libr3dmoe inv pair** | `moe_scatter_inv_i32` (`kernels/moe/r3dx_rows.cpp:70`), `moe_gather_inv_bf16` (:79) | `rad_block_moe_q.h:1423`: `if (w.inv && rad_op_declared(b,"moe_scatter_inv") && rad_op_declared(b,"moe_gather_inv"))` | **dormant on one buffer**: qwen4exp never allocates `Wire::inv`. `raon1mini.cpp:302`, `glm5next.cpp:328`, `hyv4flash_moe.h:251`, `inkling2.cpp:769` do |
| libr3dmoe multi-dot | `gemm_i8a8_multi_m16` (op `gemm_nt_q_multi`, :99), `gemm_bf16_nt_multi` (:113) | `rad_block_attn_gated_q.h:482-510`: needs `!qkv_lora && q8_fed && q8_rot && !qg.iqr` (same for k, v) + `rad_op_declared("gemm_nt_q_multi")`; issued only for `M ≤ kMultiMaxM` (=16, :127) | **doubly dormant** (see b.4) |

### b.3 Can librhc's two mHC `replaces` hooks fire WITHOUT a graph change?

**No.** The hooks ride on the two mHC rows; a row enters the plan only when the graph
names its op, and qwen4exp names no `mhc_*` op. The hooks themselves are validation
payloads ("coverage, not advice") — they let rad-check verify the fused chain against the
conventional chain and let `/graph` report launches saved; they never *pull* a row in.
Activating them = serving a deepseek41-class checkpoint (or teaching qwen4exp's HC block
to name `mhc_collapse_rmsnorm`, which would be a graph change, not a config change).

### b.4 The concrete activation recipe, per family

**`moe_scatter_inv` / `moe_gather_inv` (the inverted-index pair) — 3 lines of arch:**

```cpp
/* qwen4exp_fp8.cpp, MoE wire setup — the inkling2.cpp:768-770 pattern */
if (rad_op_declared(b, "moe_scatter_inv") && rad_op_declared(b, "moe_gather_inv"))
    m.b_inv = decl_b(b, nm.f("inv"), RAD_I32, { T * m.K });   /* slot table {T*top_k} */
```

Preconditions already satisfied: libr3dmoe.so installed (hierarchy loads it), both ops
declared, constraints match (`n_expert ≤ 512` → 256 ✓; `top_k ≤ 64` LDS cap → 8 ✓; bf16
gather ✓; `M ≥ 1` ✓). Effect when it fires (`rad_block_moe_q.h:1423-1448`): the sort also
writes `w.inv` (the gather's slot table), `moe_gather_inv` skips its prepass/scan, and
`router_topk_scatter` is suppressed (`topk_scatter_rows = 0` when `scatter_inv`, :1445).
No config knob; rebuild the arch plugin. Savings ≈ −1 launch × 41 blocks + the gather
prepass per MoE block (est. 0.3–0.6 ms/step, ~3–6 % — honest range, unmeasured).

**`gemm_nt_q_multi` / `gemm_nt_multi` — two independent blockers on qwen4:**

1. *Parked row*: `kernels/moe/r3dx_rows.cpp:61`
   `static const RadConstraint cGemmNtQMultiI8Parked[] = { C_EQ("r3dx_parked", 1) };`
   — parked after the IQ8R-boot declare collision ("no model started": the row and
   libr3d's `gemm_nt_q_i8a8_halo_m16` want DIFFERENT stored forms of one weight, and a
   weight is stored once; INTEGRATION.md §merge recipe). Unpark = swap
   `cGemmNtQMultiI8Parked` → `cGemmNtQMultiI8` and rebuild, **or** merge the row into
   libr3d where the halo relayout hook can cover both forms.
2. *Weight encoding*: the fused q/k/v path requires all three projections plain rotated
   int8 — `qg.i8_rot && !qg.iqr` (:495-503). `/graph` shows `blk.N.attn_qg.weight` stored
   as **`r3dh.iqr.w` / `r3dh.iqr.s`** (IQ4R trellis, dtype `plugin-private`, 10 486 272 B)
   while `attn_k` is plain `r4d.i8h.w.frag64` / `r4d.i8.s.t16`. So on the **IQ4R** path the
   guard fails structurally (trellis qg); it could only fire on an IQ8R container — which
   is exactly the context in which the row was parked. Consistent with `misses`: `multi`
   appears in **zero** of the 427 misses (never declared, not merely banded out).

**librhc rows** — no qwen4 recipe exists; they fire on deepseek41 (mHC), hyv4flash
(IHC/gate_mul) and token-gate checkpoints. On this box that means the *other* models,
not qwen4.

**Already-live fused rows** (for contrast): libr3dx `rmsnorm_bf16` ×33, spechub
`mtp_couple_propose` ×2 + `mtp_trav_verify` ×1 — they fire because the arch/drafter names
their ops and their constraints match. No action.

---

## (c) Misc

### c.1 prefix_hit_rate variance (0.48 vs 0.92)

Workload, not config. Live samples this session: **0.8835 / 0.8897 / 0.9066** — every
request's `cache` ≈ its prompt (e.g. prompt 112 873 / cache 110 592): warm multi-turn
tool-calling sessions restoring 2048-token-boundary checkpoints (`prefix-resume`, 8
checkpoint slots × 62.53 MiB pinned host, retention `geometric-backoff`,
`prefix_evictions 754`, `hit_cut_tokens 5 213 568`). The 0.48 boots were cold/short
prompt mixes. `prefix_cache_mib` is **4096** on disk and in the current boot's log (an
earlier boot logged 8192 — the yaml was edited between boots; `bridges.h:120`: "without
`--prefix-cache-mib` every session is in VRAM"). It affects **prefill** steps (skipped
recompute → fewer chunks → fewer `steps_held`), not decode step count directly; decode
throughput feels it only through the interleave. `checkpoint-policy: tip-only` is
commented out (default retention in force).

### c.2 kv i4r, batching, prefill-interleave

- `kv-cache-dtype: i4r` — **on**; `kv_attn` group = 4-token entries, 22 880 B/block
  (`/graph` `kv_groups`), i4 kv confirmed.
- `max-num-batched-tokens: 2048` ("QSA score plane at 295K: batch × context / 4 ≤ 512M"):
  `prefill_chunks_capped 1085` — chunks routinely hit the cap.
- `--prefill-interleave`: `steps_held` is defined (`metrics_common.h:38-40`) as "decode-only
  steps the hold inserted, issued ahead or not; each kept a ready chunk out." Live:
  **68 602 / 130 996 = 52 %** of decode steps are held steps, `engine_steps_ahead_total
  142 696` — the interleave is carrying heavy prefill load (112k-token prompts) between
  decodes. This is why per-step time (10.7 ms) and `decode_tps` (228 at 2 streams) swing
  with co-tenant traffic, and why the draft controller prunes depth (a.5).

---

## Verdict — ranked levers (iq4r baseline, honest estimates)

| # | lever | est. gain | cost/risk | evidence |
|---|---|---|---|---|
| 1 | **Expert placement / PCIe prefetch** (hotpath's 1.5–2× lever) | +50–100 % | kernel+placement work | hotpath §4; 8.68 GB vram / 7.98 GB pinned experts |
| 2 | **Batch scaling** (max-num-seqs 3 already; keep sessions warm) | up to ~3.2× aggregate | traffic-dependent | hotpath §4: 300 tok/s @ 2 streams vs ~94 single |
| 3 | **Logits-path trim** (logits_gemm ×2 = 1.03 GB + w2a8 head 143 MB ≈ 35 % of VRAM reads) | ~1 ms/step (~10 %) | moderate | hotpath §5 |
| 4 | **Spec-decode: leave cap at 2**; test `#draft-depth-load: on` under load; optionally cap-4 probe | +2–5 % tok/step | config-only, one restart | a.2–a.5; R9700 sweep peaks at depth 2 |
| 5 | **Activate `moe_scatter_inv`/`moe_gather_inv`** (3-line arch buffer) | ~3–6 % (−41 launches + gather prepass) | arch rebuild; low risk (guarded by `rad_op_declared`) | b.4 |
| 6 | **ngram drafting test** (drop head, `--spec-ngram`) | unknown, likely ≤ 0 | one restart, either/or | a.6; `lookup_proposals_total = 0` |
| 7 | librhс mHC/IHC/gate rows, `gemm_nt_q_multi` | 0 on qwen4 | model change / unpark + IQ8R | b.2–b.4 |

## Generality (per owner note: "everything gets faster in general")

- **Spec-decode cap / adaptive window — mechanism general, optimum model-specific.**
  Every model with a drafter runs the same `DraftController` (yield-vs-step-cost, +2 %/8
  steps, 10 % stop rule). The *settled depth* is a property of the head's acceptance
  curve and round cost: qwen4+MTP settles at 1–2 (cap 2); the R9700 sweep peaked at 2
  for a 27B dense; a cheaper head would settle deeper. "Cap-4 ≥ cap-7 because deep
  probes are waste" generalises; the number 2 does not.
- **ngram drafting — engine path general, starved here.** Prompt lookup serves any
  drafter that declines; on this box it is at 0 only because the MTP head never declines
  and `--spec-ngram` is either/or. A headless model (or a future `--draft-hybrid`) would
  use it unchanged. The n-gram table placement (`ram`, 19.07 GiB) is per-model config.
- **Fused-row activation recipe — the most general lever.** The recipe is
  *arch names op → row installed → constraints match → bands/priority select*, with
  `replaces` as verification-only coverage. It applies to every model on the box: the
  inv pair fires for any arch that allocates `w.inv` (raon1mini, glm5next, hyv4flash,
  inkling2 already do — those wake libr3dmoe with **zero kernel work**); the mHC rows
  fire for deepseek41-class checkpoints; token gates for `tgate_*` checkpoints. Nothing
  here is qwen4-specific except *which* families happen to be dormant for it.
- **Prefix-cache behaviour — fully general.** All models/sessions share the mechanism
  (2048-token-boundary checkpoints, pinned host slots, geometric-backoff retention);
  hit rate is workload-driven (0.48 cold → 0.92 warm), and `prefix-cache-mib` /
  `checkpoint-policy` are per-model knobs that move prefill steps and TTFT, never decode
  step count. Chained launches: generic engine mechanism (`aql.cpp`), enablement
  per-model via the `chain_pays` probe — which is why the boot log attributes it to "the
  model's plugin" rather than to the device.

## Caveats

- Engine is shared with another client: `decode_tps` swung 23.9–228 across samples;
  step-time figures are contended medians, not single-stream bests.
- The 247 MB/step pinned-expert PCIe figure is derived (tier placement × top-8 routing);
  `radiance_fleet_host_read_bytes` reads 0 (no direct counter).
- The inv-pair saving (3–6 %) is an estimate from launch counts + the gather prepass,
  not measured — it needs the arch rebuild to verify.
- Whether the MTP head layer re-executes per draft round at launch-trace level is still
  unverified (plan counts say 1×; boot log says "2 serial pass(es)").
- `/diagnostics` returns `permission_error` (container Cmd has no `--api-key`), so no
  per-op timing endpoint; all timing is from `/stats` deltas.
