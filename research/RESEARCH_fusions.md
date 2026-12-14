# RDNA3 (libr3d) Fusion-Port Brief — qwen4-35b-a3b hyper-connection MoE

**Target:** AMD RX 7900 XTX (gfx1100, RDNA3). **Model:** `qwen4exp_fp8` / qwen4-35b-a3b-uncensored-iq4r-v4 — 35B MoE (256 routed experts, top-8, 3B active), 40 layers, hidden 2048, expert width 512. **Hybrid:** Gated DeltaNet (linear) + gated attention, **4-stream gated residual / hyper-connection (hc=4)**, QSA indexer, PLE n-gram table. **Weights:** IQ4R (4-bit trellis/UTN, `gemm_nt_q_iqr`, `moe_gemm_q`).

---

## Grounding (how this was derived, not hand-waved)

- `docker exec radiance rad-info --plugins` → **`libr4d` "declines this machine and is not loaded."** Loaded: `libavx`(host), **`libr3d`** (order 1, gfx11-generic/gfx1151, **245 kernels / 69 schemas**), `spechub`, **`libgeneric`** (order 3, 316 kernels / 266 schemas), `libref`(oracle). So `http://127.0.0.1:8080/graph` **is this XTX's own decode graph**.
- Set-diff of `rad-schemas libr4d.so` (178 ops) vs `libr3d.so` (69 ops) = **116 RDNA4-only op families** (saved: `~/r4d_only.txt`).
- Graph: 233 op nodes, **70 distinct ops, 62 issued**. Device-band plugin usage: **libr3d 335, libgeneric 44, spechub 8**. The 116 r4d-only ops are **not issued** here — the model *wants* them but libr3d serves generic/unfused analogs or libgeneric fallbacks.
- `rad-schemas` prints only `params`/`operands` (no `computes` doc); the r4d-only descriptions below are inferred from operand signatures + the libr3d analog's `computes` text pulled from the graph.

### Decode hot path, ranked by graph launch count (`count` = graph nodes per forward)

| family | op (libr3d kernel) | launches/fwd | note |
|---|---|---|---|
| **hyper-connection (hc=4)** | `hc_read`×82 (`hc_read_e4m3`), `hc_write`×82 (`hc_write_bf16`), `hc_write_read`×79 (`hc_write_read_e4m3`) | **~243** | "4 streams of 2048 (8192 wide), low-rank gate 256; 80 connections plus the mixer" |
| **MoE** | `moe_gemm_q`×82 (`moe_gemm_iqr`), `gated_had_quant_i8g`×82, `moe_gather`×41, `moe_scatter`×41, `router_*`×41×3 | **~450** | 256 experts top-8; gate/up `N=1024 K=2048 parts=2`, down `N=2048 K=512 parts=1` |
| **IQ4R GEMM** | `gemm_nt_q` (~280 across N=2048/4096, 1024/2048, 12288/2048, 512/2048, 8192/2048…) | **~280** | trellis decode into int8 wave-matrix fragments |
| **Gated DeltaNet** | `gdn_conv_recurrent_update_had`×30, `gdn_chunk_scan`×30, `gdn_kkt_solve`×30, `gdn_gated_rmsnorm`×30, `had_quant_act_i8g`×30 | ~150 | 30 linear layers |
| **libgeneric fallbacks** | `rmsnorm`, `qsa_work`, `qsa_select`, `qsa_tail_store`, `qsa_block_key`, `ple_conv`, `ple_gate`, `ngram_*`, `rope`, `add`, `cast` | — | **libr3d has NO kernel** → generic device path |

**The thesis, confirmed:** libr3d's hot path is *already fused* at a baseline (`hc_write_read` = "one launch fewer a connection"; `router_gemm_topk_scatter` = "ONE launch for M=1..64"; `gdn_conv_recurrent_update_had` = conv+state+quant in one). The 116 r4d-only ops push **deeper fusion** on exactly the two dominant families — the **hc=4 gated residual** (~243 launches) and the **MoE/IQR GEMM** path (~730 launches). That is where an RDNA4 card wins.

---

## Ranked candidates (top 10)

Scored by `launch-count reduction × hotness × (1/difficulty)`.

| # | r4d-only fusion | attacks | est. impact | difficulty |
|---|---|---|---|---|
| **1** | `mhc_post_collapse_rmsnorm` / `mhc_collapse_rmsnorm` | hc_read/write ×243 | **very high** | med-high |
| **2** | `moe_gather_inv` + `moe_scatter_inv` | moe_gemm_q ×82 + gather/scatter ×82 | **high** | med |
| **3** | `gemm_nt_q_multi` / `gemm_nt_multi` | gemm_nt_q + moe_gemm_q ~280 | **high** | med |
| 4 | `rmsnorm_ihc_junction` / `ihc_pre` / `ihc_post` | rmsnorm(fallback) + layer junction ×40 | med-high | med-high |
| 5 | `qsa_norm_work_pool_tail_fp8/i8` + `idx_pool_gated_*` | 4 qsa_* libgeneric fallbacks/layer | med | med |
| 6 | `hc_token_gate_add` / `hc_token_gate_eval` / `hc_cast_tgate_add` | hc_write ×82 (token gate) | med | med-high |
| 7 | `dflash_conv_add_rmsnorm` / `dflash_conv_had_quant_i8g` | MTP drafter ×7 serial rounds | med | med |
| 8 | `attn_paged_gate_quant` / `gate_quant_fp8` | attn_paged + quant tail ×11 | med | med |
| 9 | `hc_cast_route` / `hc_cast_add` | MoE routing into residual | low-med | med |
| 10 | `stream_gate_add` / `gate_mul` | per-stream gating primitives | low-med | low-med |

---

### 1. `mhc_post_collapse_rmsnorm` (+ `mhc_collapse_rmsnorm`, `mhc_mix`, `ar_mhc_post_collapse_rmsnorm`) — **multi-hyper-connection collapse + RMSNorm fused**

- **What it fuses.** `mhc_post_collapse_rmsnorm` operands `x,h,post,comb → out,pre,xc,w,y` (params `M,n,hc,eps,wadd,mult`): collapses the **4 hc streams** (mean over streams), applies the **post-connection mix**, the **grouped RMSNorm**, and writes the next connection's pre-state — **one launch**. `mhc_collapse_rmsnorm` (`h,pre → x,w,y`) is the lighter collapse+norm; `mhc_mix` (`h → fn,scale,base,pre,post,comb`) is the mix-matrix primitive.
- **Why it matters for THIS model.** The hc=4 gated residual is the **single hottest family (~243 launches/fwd)**. libr3d runs `hc_read_e4m3` (grouped_rmsnorm + low-rank gate `sigmoid(mix_up@silu(mix_down@N/hc))` + mean) and `hc_write_bf16` (`h[s]+=inj[s]*y`) as separate kernels; `hc_write_read` folds *one* write into the next read. The r4d `mhc_*` folds **collapse + mix + norm + write** together — "RDNA4-grade fusion depth" on the defining feature of this model class.
- **Est. impact.** **Very high launch reduction:** 40 layers × ~2 connections, dropping the hc chain from 2–3 launches to 1 removes ~80–160 launches/fwd. **Memory traffic:** the 8192-wide residual stream is re-read by each of read/norm/collapse today; fusing keeps it resident in registers/LDS across the whole connection.
- **Difficulty (RDNA3 HIP).** **Medium-high.** libr3d *already* has `hc_read_e4m3` doing the grouped-norm + low-rank mix — this is **extending, not from scratch**. The hard part is the cross-stream reduction + keeping 4×2048 state resident while the WMMA (libhalo) mix matmuls run. No new math primitive needed, just deeper fusion of existing ones.

### 2. `moe_gather_inv` + `moe_scatter_inv` — **inverted-index MoE gather/scatter**

- **What it fuses.** `moe_scatter_inv` (`expert_ids → sorted_tok,expert_offset,expert_count,inverse`) builds an **inverted index** instead of a full sort; `moe_gather_inv` (`y_expert,expert_w,inverse,shared,shared_gate → y`) gathers expert outputs via that inverse map **and folds the shared-expert add + its gate** in the same launch.
- **Why it matters.** 256 routed experts, top-8. Current r3d path per MoE layer = `moe_scatter`(×41) → `moe_gemm_q`(×82) → `moe_gather`(×41) ≈ 3–4 launches. The inverted index removes the separate sort pass; the shared-expert+gate fusion removes 2 more.
- **Est. impact.** **High:** ~160 gather/scatter launches → ~80, plus the shared-expert/gate launches folded away. **Memory traffic:** inverse map avoids re-reading/re-sorting the token→expert assignment.
- **Difficulty.** **Medium.** Counting-sort + inverse-map bookkeeping with workgroup atomics/shuffle (RDNA3 has both). The shared-expert "one more column block" pattern is already proven by `router_gemm_topk_scatter` ("ONE launch for M=1..64 … the shared expert's gate is one more column block").

### 3. `gemm_nt_q_multi` / `gemm_nt_multi` — **multi-stream quantized GEMM**

- **What it fuses.** `gemm_nt_q_multi` operands `a0..a4 / b0..b4 / y0..y4` (params `N0..N4`): up to **five GEMMs sharing the same activation** `a` in one launch, over IQR weights. `gemm_nt_multi` is the bf16 analog.
- **Why it matters.** `gemm_nt_q` ~280 launches + `moe_gemm_q` ×82. The IQ4R **trellis decode** (decode a 128-K unit into int8 wave-matrix fragments) is the expensive part and is **already ported** (`gemm_nt_q_iqr_m64`/`_tiled`). moe_gemm_q's gate/up already runs `parts=2` (N=1024 K=2048) — `gemm_nt_q_multi` does gate+up (and the 4 hc streams' projections) in **one** launch, amortizing the activation load and the decode.
- **Est. impact.** **High**, and the best **matrix-core utilization** win: one weight-tile decode serves multiple output streams, so the WMMA fragments stay busy across N0..N4 instead of re-decoding per stream.
- **Difficulty.** **Medium.** The IQR/trellis decode path exists; multi-output is incremental. Watch register pressure for 5 concurrent streams on RDNA3's VGPR budget.

### 4. `rmsnorm_ihc_junction` / `ihc_pre` / `ihc_post` — **input/output hyper-connection junction + RMSNorm**

- **What it fuses.** `rmsnorm_ihc_junction` operands `a:inout b w_post post h fn scale base w_next xn y x xq xs` — a **big** fusion: RMSNorm + ihc junction + **quant tail** (`xq`/`xs`) + next-layer weights in one kernel. `ihc_pre`/`ihc_post` are the input/output halves.
- **Why it matters.** **`rmsnorm` itself falls back to libgeneric** (libr3d has no rmsnorm kernel) — so an r3d `rmsnorm_ihc_junction` kills two birds: the generic rmsnorm *and* the layer-boundary junction, ×40 layers.
- **Est. impact.** **Med-high:** removes a libgeneric fallback from the hot path + fuses the junction.
- **Difficulty.** **Med-high.** Many operands; the quant tail + ihc junction math. But the norm and quant primitives exist in libr3d (`rmsnorm_had_quant_i8g`, `quant_act_i8g`).

### 5. `qsa_norm_work_pool_tail_fp8/i8` + `idx_pool_gated_fp8/i8` — **QSA indexer norm + work-pool + tail fused**

- **What it fuses.** `qsa_norm_work_pool_tail_*` (`k,pos,cu,state,sidx,bt,wv,wg,ape,gain,rope → page,bpos,nc,cache,key_gain`): QSA norm + rope + work-pool + tail-store + paging in one launch. `idx_pool_gated_*` fuses the indexer pool + gate.
- **Why it matters.** `qsa_score` is on libr3d, but **`qsa_work`, `qsa_select`, `qsa_tail_store`, `qsa_block_key` all fall back to libgeneric** — libr3d has no kernel. QSA runs over **512 blocks × 4 per query at 2048+ context**, so 4 generic launches/layer → 1 fused r3d launch.
- **Est. impact.** **Med:** removes 3–4 libgeneric fallbacks per QSA layer; matters most at long context.
- **Difficulty.** **Med.** rope + paging + work-pool + tail store; builds on libr3d's `qsa_score` + paged-attn machinery (`attn_paged_*`).

### 6. `hc_token_gate_add` / `hc_token_gate_eval` / `hc_cast_tgate_add` — **token-gated residual writes**

- **What it fuses.** `hc_token_gate_eval` (`h,gtbl,gcfg,on → row_gates`) evaluates the token-gate table; `hc_token_gate_add` (`h,v,row_gates,gsteer → h`) adds the **gated** residual; `hc_cast_tgate_add` combines route+cast+token-gate-add. `hc_token_gate_pid` carries `pid_state`/`cu_seqlens` for persistent-id gating.
- **Why it matters.** This **is** the "low-rank gate 256 / 80 connections plus the mixer" hyper-connection design. `hc_write`×82 does `h[s]+=inj[s]*y`; the token-gate variants add per-token gating (`row_gates`) in the same launch.
- **Est. impact.** **Med:** fuses gate-eval + residual write, deepening the hc chain reduction from #1.
- **Difficulty.** **Med-high.** Gate-table lookup + persistent-id state bookkeeping is more complex than #1's pure reduction.

### 7. `dflash_conv_add_rmsnorm` / `dflash_conv_had_quant_i8g` — **DFlash2 / MTP drafter conv fused**

- **What it fuses.** `dflash_conv_add_rmsnorm` (`src,delta,base,x:inout,w → y`): conv + residual add + RMSNorm. `dflash_conv_had_quant_i8g` (`x,delta,base → q,scale`): conv + Hadamard + int8 quant.
- **Why it matters.** The **MTP drafter is serial, depth 7** ("MTP head: one gated-attention layer with 256 routed experts … 7 serial draft round(s)"). Each round's conv+norm is a launch; fusing helps speculative-decode throughput.
- **Est. impact.** **Med:** drafter is 1 of 8 rounds but 7 are serial → cumulative.
- **Difficulty.** **Med.** Conv1d + add + rmsnorm; libr3d has conv1d + the `gdn_conv_recurrent_update_had` machinery (which already fuses conv+state+quant).

### 8. `attn_paged_gate_quant` / `gate_quant_fp8` — **attention output gate + quant fused**

- **What it fuses.** `attn_paged_gate_quant` (`q,kv_cache,block_table → out,gate,q8,q8_scale`): paged attention + output gate + int8 quant in one launch. `gate_quant_fp8` (`gate,x → q,scale,out_bf16`): gate+quant.
- **Why it matters.** `attn_paged_gate_had_quant` is **already on libr3d** (×11); `attn_paged_gate_quant` adds the quant tail, removing a separate post-attention quant pass for the 11 full-attention + gated-attention layers.
- **Est. impact.** **Med:** removes the standalone quant launch after attention.
- **Difficulty.** **Med.** Incremental over the existing `attn_paged_gate_had_quant` r3d kernel.

### 9. `hc_cast_route` / `hc_cast_add` — **cast/route into the residual**

- **What it fuses.** `hc_cast_route` (`h,rtbl,on → seq_route,ood_basis,trace_out`): MoE routing decision written into the hyper-connection residual, with OOD basis/norm. `hc_cast_add` adds the routed expert output (`h,v,on,seq_route,rmap → h`).
- **Why it matters.** Routing bookkeeping for the 256-expert top-8 into the hc residual.
- **Est. impact.** **Low-med:** mostly removes route/cast helper launches.
- **Difficulty.** **Med.** Routing + OOD basis math.

### 10. `stream_gate_add` / `gate_mul` — **per-stream gating primitives**

- **What it fuses.** `stream_gate_add` (`h,k,v,w → out,mask`): the 4-stream gate + add. `gate_mul` (`a,g → y`): gated product.
- **Why it matters.** Building blocks for the hc fusions (#1/#6); useful if the higher fusions are too large to write monolithically.
- **Est. impact.** **Low-med** standalone; **enabling** for #1/#6.
- **Difficulty.** **Low-med.** Elementwise + a small matmul.

---

## Start here — top 3

1. **`mhc_post_collapse_rmsnorm`** — the hc=4 gated residual is the **hottest family (~243 launches/fwd)** and this model's defining feature. libr3d's `hc_read_e4m3`/`hc_write_read` are the foundation; porting the collapse+mix+norm+write fusion is the single biggest launch-count + memory-traffic win and directly tests the "r4d wins via deeper hc fusion" hypothesis.
2. **`moe_gather_inv` + `moe_scatter_inv`** — attacks the **MoE path (moe_gemm_q ×82 + gather/scatter ×82)** with an inverted index that removes the sort pass and folds the shared-expert+gate. The counting-sort/atomic pattern is already proven by r3d's `router_gemm_topk_scatter`.
3. **`gemm_nt_q_multi`** — the **best matrix-core-utilization win**: the IQ4R trellis decode is already ported (`gemm_nt_q_iqr_*`), so multi-stream (N0..N4, shared activation) is incremental and amortizes the expensive decode across the gate/up and 4 hc-stream projections (~280 gemm/moe launches).

> **Rationale for the order:** #1 targets the most launches (hc), #2 the most model-class-defining MoE launches, #3 the cheapest-to-port (decode path exists) with the broadest FLOP/bandwidth reach. If only one is written first, write **#1** — it is where an RDNA4 card's advantage on *this* model class concentrates.

---

## Caveats / edge cases

- `rad-schemas` exposes only `params`/`operands`, not the `computes` doc, for r4d-only ops (they aren't in the r3d-loaded graph). Descriptions are inferred from operand signatures + the libr3d analog's `computes` text. A source read of `libr4d` kernel comments would firm up #1/#2.
- Impact numbers are **launch-count + traffic estimates from graph node counts**, not measured µs — `rad-kbench` (KERNELS.md) timed libr4d at median **11.46 µs** over 72 reached rows but this container has no libr4d to benchmark; a ported-kernel kbench run on the XTX would give real deltas.
- Several r4d-only ops are **other model classes** (vision `ds41_*`/`sam_attn`/`pixtral`, diffusion `flow_*`, `mla_*` for DeepSeek-style MLA, `dspark_walk_step`) and are deliberately **not** ranked — qwen4 uses Gated DeltaNet + gated attention + hc=4, not MLA/ViT.
- `hc_write_read` already exists on libr3d, so #1's *incremental* gain over the current state is the collapse+mix+norm fusion depth, not the write-fold (already done).
- Working files: `~/r4d.txt`, `~/r3d.txt`, `~/r4d_only.txt` (116 ops), `~/r4d_ops.txt`, `~/r3d_ops.txt`, `~/graph.json` (11 MB).