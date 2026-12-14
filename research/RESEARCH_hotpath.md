# qwen4-35b-a3b DECODE HOT PATH — gfx1100 / RDNA3 (RX 7900 XTX)

**Research brief for the RDNA3 fusion-port project.** Model: `qwen4-35b-a3b-uncensored-iq4r-v4` (Qwen4-35B-A3B family, 40 layers, hidden 2048, 256 routed experts top-8, ~3B active params/token, IQ4R 4-bit trellis weights). Engine: radiance v2.9.0, single RX 7900 XTX (24 GiB, ~960 GB/s), `expert_tiered` placement, PCIe 4.0 x16 (~26–32 GB/s effective).

**Evidence base:** engine `/graph` dump (11,083,676 B; 1636 op positions, `Σcounts == len(order)`, 0 index/first_at/last_at mismatches), `/stats` + Prometheus `/metrics` scrape, `/models/radiance.yaml`, docs `QWEN4-35B.md` / `ARCHITECTURES.md` / `MOE-W4.md`, SSE decode probes, `rad-info --plugins`, `r3d_selftest`, `rad-kbench` replay (2191/2191 pass, worst rel_l2 4.27e-03), docker logs. Claims that are modeled rather than directly counted are flagged.

---

## 1. Verdict (TL;DR)

One decode step issues **~1030–1340 kernel launches** (1336 issued plan positions minus fused-band dedup) and takes **10.3 ms best / ~13.5 ms recent** (engine `decode_step_seconds_best/recent`), yielding ~2.2 tokens/step at adaptive draft depth 2.

**The step is dominated by host-tier expert streaming over PCIe (~55–70% of step time), not by VRAM bandwidth (~25–30%), not by compute, and not by launch dispatch (~15–25%, partially overlapped).** The 2x does **not** live in fusions alone, MTP depth, or precision — it lives in **expert placement/prefetch** (getting the pinned 48% of expert bytes off the critical path), with **launch fusion** and the **logits path** as secondary levers, and **batching** as the already-proven ~3x amortizer.

---

## 2. Per-step op chain (ordered)

Reconstructed from `/graph` `order[]` + per-op `bands` (issued ranges at decode M≤8) + geometry strings. Positions 0–1341 = entry+trunk, 1342–1399 = MTP, 1400–1620 = vision (dead for text), 1621–1635 = sampler.

### 2.0 Entry (4 launches)
```
embed_lookup (token emb, 1.017 GB table, vram) → scatter_rows → hc_enter (hc=4 streams init) → rope_table (cached)
```

### 2.1 PLE n-gram block (once/step, ~12 launches)
```
ngram_ids → embed_lookup_q (PLE table 40.96 GB MAPPED host, gather ~few rows/step — latency-bound)
→ ngram_hint → embed_lookup_q → cast → ple_gate → ple_conv → add (+ ple_key gemm 17 MB, ple_value 4.3 MB)
```
Note: two `embed_lookup_q` instances each *list* 20.48 GB of mapped weights, but only gathered n-gram rows (≈ tens of KB × heads) cross PCIe per step — zero-copy resident (`copyless-residents: true`). Table size ≠ step traffic.

### 2.2 Trunk layer (40 layers; schedule **G A G G A G G G A G G G … A A**)
Attention layers start at graph positions [40, 108, 240, 372, 504, 636, 768, 900, 1032, 1164, 1296] (11 incl. final layer 40); the other 30 are Gated DeltaNet. The MTP head (position 1345) is an attention-type layer.

**GDN layer — 21–22 launches** (per `gdn_conv_recurrent_update_had` decode range 1..8):
```
hc_read → hc_write → gemm_nt_q N=12288 K=2048 i8a8h (ssm_inz, 15.8 MB) → gemm64
→ gdn_conv_prep → gdn_kkt_solve_c64 → gdn_chunk_scan_k128_v128_c64 → gdn_gated_rmsnorm
→ gdn_conv_recurrent_update_had_k128_v128 (FUSED: conv+recurrent-state+hadamard+quant; state 2 MB R+W)
→ gemm_nt_q N=2048 K=4096 (out, 8.5 MB)
→ hc_read → hc_write → hc_write_read (FUSED: prev-write + this-read)
→ [MoE block, below]
```

**Attention layer — ~33–35 launches:**
```
hc_read → hc_write → hc_write_read (fused) → gemm_nt_q N=8192 K=2048 (qkv+gate proj, 17 MB)
+ 2× gemm_nt_q N=512 → rmsnorm ×2 → rope ×2
→ qk_norm_rope_gate_kv_store (FUSED, i4r kv) → gate_had_quant_i8g → attn_paged_gate_had_quant (FUSED attn+gate+quant, i4r KV)
→ gemm_nt_q N=2048 K=4096 (o-proj) → gemm N=640 (QSA key proj) → qk_norm_rope_gate → rmsnorm → rope
→ qsa_work → qsa_block_key → qsa_tail_store → qsa_score → qsa_select (5-launch QSA cluster)
→ hc_read → hc_write → hc_write_read
→ [MoE block]
```

**MoE block (every layer) — 8–10 launches:**
```
router_gemm_topk_scatter (FUSED: router gemm + softmax-top8 + stable counting-sort scatter + shared-expert gate; range 1..64)
→ moe_gemm_q (moe_gemm_iqr @libr3d, 256-expert gate_up 1,049,088 B + down 524,800 B per expert; top-8 ⇒ 12.6 MB/layer)
→ gated_had_quant_i8g (FUSED silu/mul + Hadamard + i8 quant)
→ moe_gemm_q (down) → moe_gather (slot-ascending weighted sum)
→ gemm_nt_q shexp up → gated_had_quant_i8g → gemm_nt_q shexp down
```

**Dead-at-decode twins (79 positions, fused variants win at M≤8):** `gdn_conv_update` ×30, `gdn_recurrent_update` ×30 (ranges 1..2048 vs fused 1..8), `qk_norm_rope_gate` ×11, `gemm_nt_q` ×1, 7 sampler ops. Fusions are expressed as **distinct fused op kinds** (`hc_write_read`, `router_gemm_topk_scatter`, `qk_norm_rope_gate_kv_store`, `attn_paged_gate_had_quant`, `gdn_conv_recurrent_update_had`, `gated_had_quant_i8g`) — every op's `fuse_steps`/`replaces` fields are empty; schema docs state the fused kernel is "byte-identical to these two launches."

### 2.3 MTP head + draft rounds (~60 launches)
```
logits_gemm (target, i8, 516.5 MB full-vocab) → embed_lookup → mtp_enter
→ MTP head layer (1343–1387): hc ops → gemm_nt_q N=8192 + 2×N=512 → fused attn/QSA block (same as 2.2) → MoE block
→ logits_gemm (draft, 1388) → gemm_nt_q N=248320 K=2048 w2a8 head (143 MB, 1390) → row_topk (R=8) → logit_rerank (FP64, 1392)
→ mtp_couple_propose ×7 (1393–1399, round=1..7, range 1..4 — coupled FP64 top-8 sampling per draft position)
```

### 2.4 Sampler (8 launches)
`sample_temp → sample_mask → sample_topk → sample_argmax → sample_topp → sample_pick → mtp_trav_verify (spechub, traversal verify) → sample_logprobs` — all @libgeneric prio 100, latency-bound small kernels over the 248,320-vocab.

---

## 3. Byte budget per step (modeled; M=1 row, ctx≈40K)

| Stream | Bytes/step | Rate | Time | Share |
|---|---|---|---|---|
| **Pinned-host experts (PCIe)** | ~247 MB (47.9% of 516 MB top-8 expert reads) | ~26–32 GB/s | **7.7–9.5 ms** | **~55–70%** |
| VRAM weights (dense trunk + logits×2 + w2a8 head + hc/router) | ~3.4 GB (model: 3.93 GB vram incl. ~0.5 GB logit_rerank overcount) | 960 GB/s | ~3.5–4 ms | ~25–30% |
| KV + GDN state + QSA scan | ~0.57 GB @40K ctx (state 120 MB R+W; QSA block-key scan ~310 MB; QSA-selected KV 129 MB) | 960 GB/s | ~0.6 ms | ~5% (scales O(ctx): ~1.55 GB QSA scan alone @200K) |
| PLE gather + activations | ~KB–MB | host RAM random access | ~0.1–0.3 ms (latency) | ~1–2% |
| **Launch dispatch** (~1030–1340 × 2–3 µs) | — | — | 2–4 ms (partially async-hidden) | ~15–25% |

Sum (PCIe-dominant, VRAM/launch partially overlapped) ≈ **11–14 ms** vs measured 10.34 ms best / 13.47 ms recent — closes.

**Expert tiering detail (graph weights):** per-layer `moe_gemm_q` carries 512 weight entries split **268 vram / 244 pinned** (≈52% on-card, 48% host). Aggregate: 8.676 GB vram / 7.978 GB pinned across 82 ops. Config: `expert-pin-top: 1` was *dropped* — "heat engine beats static pinning (#906); was leaving ~5700 hot experts slotless"; `host-pool-mib: 20000`; `weights-disk-tier: true`.

**Multi-row caveat:** verify runs M=1–3 rows (target + ≤2 coupled drafts). Expert reads scale with *distinct* experts, not rows; draft rows from the same continuation route heavily overlapping (observed step time does not triple at M=3), so the PCIe term grows sub-linearly — but batching 2 streams (~300 tok/s = 3.2× single-stream) still amortizes dense weight + logits reads best.

---

## 4. Bottleneck ranking

1. **Host-tier expert streaming over PCIe — ~55–70%.** 247 MB/step pinned-fraction crosses a ~30 GB/s link; this single term ≈ the whole step budget. The fp8/int8 matrix-core 2x path is idle here: IQ4R trellis codes force a wide BF16-class dequant (`moe_gemm_iqr` chosen; `moe_gemm_i8a8` eligible but the trellis layout wins on capacity). *Levers:* raise on-card expert fraction (VRAM is full: 21.5/24 GiB — needs smaller expert bytes or better heat-driven placement), prefetch/pipeline host experts one layer ahead to overlap PCIe with compute, batch more streams.
2. **VRAM weight stream — ~25–30%.** ~3.4 GB/step at M=1. Biggest single items: **logits_gemm ×2 (1.03 GB, full 248,320-vocab i8 gemm per step)** + w2a8 draft head (143 MB) ≈ 35% of VRAM traffic; dense trunk gemms ~1.2 GB; GDN state R+W 120 MB. *Levers:* fuse/early-exit logits for draft rows, keep vocab gemm i8 (already), batch.
3. **Launch dispatch — ~15–25%.** ~1030–1340 launches/step at 2–3 µs each; AQL async queue hides part of it behind GPU work, but CPU dispatch is serial. Fusions already in the engine remove ~200–300 launches/step (~16%). Remaining fat: MoE chain (4 launches → fewer), QSA cluster (5), sampler chain (8 small kernels), PLE block (12).
4. **QSA block-key scan — grows with context.** ~2816 B/block × (ctx/4) × 11 layers: 310 MB @40K, ~1.55 GB @200K ctx — at long context this rivals the dense trunk. *Lever:* resident/compressed block keys.
5. **Latency-bound small ops — few % but many.** ~25 op families run on **libgeneric** (prio 100, untuned for RDNA3): rmsnorm, rope, qsa_work/block_key/tail_store/select, row_topk, logit_rerank, full sampler chain, ple_gate/ple_conv, ngram ops, embed_lookup, cast/add. Individually small; collectively a launch-count tax.

**Compute is nowhere near the wall:** kbench replay 2191/2191 correct; libr3d launch time 0.19 s vs libref 10.38 s across the suite; the int8/fp8 2x path idle (trellis dequant).

---

## 5. MTP / spec-decode verify cost

- Config asks for `num-speculative-tokens: 7` but **`draft-window: adaptive` settles at depth 2**: verify-depth histogram d1/d2/d3/d4/d5/d6/d7 = 16,254 / **326,410 (90%)** / 13,857 / 5,968 / 428 / 21 / 5 (Σ 362,943); `draft_depth_adaptive = 2`; `draft_refills_total = 0`.
- Acceptance: pos1 **0.847**, pos2 **0.466**, pos3 0.244, pos4 0.189, pos5 0.125; overall `draft_accept ≈ 0.61` ⇒ **~2.24 tokens/step**.
- Verify is one `mtp_trav_verify` launch (spechub, traversal — "lossless: verifies more drafts per step, arXiv 2505.12398 §4") plus 7 lightweight `mtp_couple_propose` FP64 sampling ops; the MTP head layer itself has count=1 (not re-run per round — *unverified at launch-trace level*).
- Doc evidence (R9700): depth sweep 0/2/3/4/5 → 138/215/204/192/173 tok/s — **depth 2 is the peak**; deeper drafts add verify rows (more expert reads) without landing (pos3+ ≤24%). **MTP depth is not the 2x lever; the adaptive controller already found the optimum.**

---

## 6. Where the 2x lives (ranked)

| Lever | Est. gain | Evidence |
|---|---|---|
| **1. Expert placement / PCIe prefetch** — overlap host-tier streaming with compute; raise on-card fraction via heat-aware placement or smaller expert bytes | up to ~1.5–2x step time | PCIe term ≈ 7.7–9.5 ms of a 10.3–13.5 ms step; 48% of expert bytes host-pinned; matrix cores idle |
| **2. Batch scaling** (already proven) | ~3.2x tok/s at 2 streams | 300 tok/s window vs ~94 single-stream; dense weights + logits amortize |
| **3. Launch fusion** — collapse MoE chain, QSA cluster, sampler, PLE | ~0.5–1 ms (5–10%) | ~200–300 launches/step remain fusable; ~2–3 µs each |
| **4. Logits path** — fuse/trim the 2×516 MB vocab gemms + w2a8 head + row_topk/logit_rerank | ~1 ms at M=1 | logits+w2a8 = ~35% of VRAM reads; 3 launches → 1–2 candidates |
| **5. MTP depth** | ~none (already optimal at 2) | depth histogram 90% d2; R9700 sweep peaks at 2 |
| **6. Precision** | capacity trade, not speed | IQ4R ~4.25 bpw is the capacity optimum for 24 GiB; i8 experts double bytes → worse tiering; trellis blocks the int8 2x path |

**Plugin reality check:** `libr4d`, `libhalo`, `glm` all *decline gfx1100* (`rad-info --plugins`); the RDNA3 workhorse is **libr3d** (245 kernels, 69 schemas, built for gfx11-generic/gfx1151) + spechub + libgeneric. The port question is therefore *extending libr3d's fused/dequant kernels on gfx11*, not switching plugins. One known defect: `conv2d_nhwc_bf16` row fails selftest ("declares a layout hook; libr3d stores weights in order").

---

## 7. Caveats / open items

- Engine is **shared with another client** during measurement (docker logs: 84–88K-prompt tool calls at 77.8–97.2 tok/s) — decode spread 39–97 tok/s in-session vs 299–311 tok/s single-stream earlier; bottleneck *shares* are modeled, not per-op timed (the `rad-kbench --timing-only` pass was starved: 164/164 `init() refused` under contention).
- Per-step byte model applies top-8/256 expert fraction to `moe_gemm_q` and counts `logit_rerank` at full table (overcount ~0.5 GB); PLE mapped-table traffic counted as gathered rows only.
- `radiance_fleet_host_read_bytes` reads 0 — no direct counter for PCIe expert traffic; the 247 MB/step figure is derived from tier placement × top-8 routing.
- Whether the MTP head layer re-executes per draft round at runtime is unverified (op counts say 1; 7 `mtp_couple_propose` ops exist).
