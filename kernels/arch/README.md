# kernels/arch — waking the MoE inv-pair on qwen4exp (Wire::inv activation)

Slice: arch-side activation of libr3dmoe's `moe_scatter_inv` / `moe_gather_inv` rows on the
live model (qwen4-35b-a3b-uncensored-iq4r-v4.rad, 40 layers + MTP head, 256 experts top-8,
gfx1100). Date: 2026-12-15. Status: **LANDED, VERIFIED LIVE**.

The recipe from `research2/RESEARCH_draft.md` §b.4 held: the rows were installed and their
constraints matched qwen4 already — the only missing piece was an arch-side buffer. The
`replaces`-hooks-are-coverage-only rule held too: nothing here out-prioritises libr3d; the
arch simply *names different ops* (`moe_scatter_inv` vs `moe_scatter`), and the row for the
named op serves it (prio 50, `R3DX_PRIO_ONLY`, no shadowing — different op names never compete).

---

## 1. The edit (3 sites, `source/arch/qwen4exp_fp8/qwen4exp_fp8.cpp` only)

All three follow the inkling2 pattern (`source/arch/inkling2/inkling2.cpp:767-769`).

**a) struct field (line 223-225)** — a buffer handle next to its siblings:

```cpp
rad_buf b_rlogits = 0, b_eids = 0, b_ew = 0, b_sorted = 0, b_inv = 0, b_eoff = 0,
        b_ecnt = 0;
```

**b) the declaration (lines 1130-1136)** — guarded, right after `moe_sorted`, same lifetime:

```cpp
m.b_sorted  = decl_b(b, nm.f("moe_sorted"), RAD_I32,     {ER});
/* The gather's slot table, written by the sort so the gather need not rebuild it: with it
 * MoeQ resolves moe_scatter_inv + moe_gather_inv (libr3dmoe's inverted-index pair) instead
 * of the sort + scan pair. Declared only where both rows exist, so a plugin-less engine
 * keeps the old pair and a zero handle tells MoeQ the inv pair is absent (inkling2's
 * pattern). ER rows: one slot per (token, top-k slot), exactly as moe_sorted. */
if (rad_op_declared(b, "moe_scatter_inv") && rad_op_declared(b, "moe_gather_inv"))
    m.b_inv     = decl_b(b, nm.f("moe_inv"),    RAD_I32,     {ER});
```

`ER = moecfg.rows * top_k` (line ~982) = 16384 → the buffer is 65536 B i32, matching
`Wire::inv`'s documented `[rows * top_k] i32`.

**c) the wire (line 1289)**:

```cpp
mw.sorted = m.b_sorted;  mw.inv = m.b_inv; mw.eoff = m.b_eoff; mw.ecnt = m.b_ecnt;
```

The MTP head inherits it for free (`tw.mlp = mw;` — the head reuses the trunk's working
buffers), so one edit covers trunk + head. No `rad_block_moe_q.h` change was needed: `Wire::inv`,
the `moe_scatter_inv` declaration, the gather fallback loop and every issue path already exist
in the installed prefix (verified byte-identical to the repo headers).

**Known side effect (by design, `rad_block_moe_q.h:1445`):** `scatter_inv` zeroes
`topk_scatter_rows`, which suppresses `router_topk_scatter` **and** — via its `op_topk_scatter`
gate at `:2318` — `router_gemm_topk_scatter`. Neither fused router writes `inv`, so the
suppression is a correctness requirement, not a bug. At decode the fused router
(`rfused`, 1 launch) was what fired, so decode routing goes 1 → 3 launches. Measured below.

## 2. Build & deploy (reproduce)

```bash
# host (no compiler in the container); prefix verified byte-identical to source/arch/common + source/abi
cmake -S source/arch/qwen4exp_fp8 -B build/qwen4exp_fp8 -G Ninja \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_PREFIX_PATH=/tmp/radiance_prefix
cmake --build build/qwen4exp_fp8        # -> build/qwen4exp_fp8/radiance_home/architectures/qwen4exp_fp8.so

docker cp build/qwen4exp_fp8/radiance_home/architectures/qwen4exp_fp8.so \
          radiance:/opt/radiance/share/radiance/architectures/qwen4exp_fp8.so
docker restart radiance                 # ~45 s outage; the arch plugin loads at startup
```

- The arch is independently buildable (dual-mode `rad_add_plugin` idiom; `find_package(radiance)`
  bootstrap) — **no fallback needed**. Pure C++, no HIP.
- New .so: 5,430,520 B vs old 980,936 B — the delta is RelWithDebInfo debug info, not code.
- Old .so backup: `build/qwen4exp_fp8/qwen4exp_fp8.so.pre-inv.bak` (host) and
  `/tmp/qwen4exp_fp8.so.pre-inv` (container). Swap-back verified working (same A/B below).
- ABL swap test confirmed the engine picks the arch up on restart; no hot-reload.

## 3. Live verification (measured, not assumed)

### 3a. `/graph` census, before → after (same engine, same model)

| op | before | after | resolved by |
|---|---|---|---|
| `moe_scatter` | 41 positions | **gone** | (was libr3d:moe_scatter_halo, prio 60) |
| `moe_scatter_inv` | — | **41, issued** | **libr3dmoe:moe_scatter_inv_i32** (prio 50, band M≤2048, ok=true) |
| `moe_gather` | 41 positions | **gone** | (was libr3d:moe_gather_halo) |
| `moe_gather_inv` | — | **41, issued** | **libr3dmoe:moe_gather_inv_bf16** (prio 50, band M≤2048, ok=true) |
| `router_topk` | 41 | 41 | libr3d:moe_router_topk_bf16 (unchanged) |
| `router_topk_scatter` | 41 | **gone** | suppressed by `:1445` (see §1c) |
| `router_gemm_topk_scatter` | 41 | **gone** | gated by `op_topk_scatter` at `:2318` |
| **plan positions** | **1631** | **1549** | −82 |
| buffers | 278 | **279** | +`moe_inv` (65536 B) |
| arena_bytes | 1,176,879,104 | **1,166,671,872** | −9.85 MB (retired fusion positions freed their buffer spans; run-to-run variance <1 MB) |

The `moe_gather_inv` row's own doc confirms the shared arm stays fused: *"no prepass and no scan
of the sort; the optional shared arm adds shared[t,c] * act(gate[t]) in the same launch"*
(geometry `act=sigmoid` — the shared expert, as before).

`/diagnostics` → derived "kernel selection": **`libr3dmoe 82` op bands** (= 41 + 41) — the
engine itself reports the two rows serving the graph.

**Host-site side effect:** the graph's miss list gains 41+41 *host* misses ("no host kernel for
op 'moe_scatter_inv' in any plugin") — libavx covered the host site for the old pair; libr3dmoe
ships device-only kernels. The device band resolves, so this XTX deployment is unaffected; a
CPU-only engine has no libr3dmoe at all, so the `rad_op_declared` guard keeps the old pair
(zero handle → MoeQ falls back at `rad_block_moe_q.h:2151`).

### 3b. GPU smoke — `kernels/moe/r3dx_smoke.cpp` (host, gfx1100)

```bash
cd kernels/moe && MOE=../../build/moe/radiance_home/kernels && \
/opt/rocm/bin/hipcc --offload-arch=gfx1100 -std=c++17 -O2 -ffp-contract=off \
  -I. -I/tmp/radiance_prefix/include/radiance r3dx_smoke.cpp \
  -L$MOE -lr3dmoe -Wl,-rpath,$MOE -o /tmp/r3dmoe_smoke && /tmp/r3dmoe_smoke
```

```
device: AMD Radeon RX 7900 XTX (gfx1100, 48 CUs)
[1] moe_scatter_inv + moe_gather_inv (M=2, n_expert=256, top_k=8, n=64)
  bf16-weight form: 128/128 exact, worst ulp 0
  f32-weight form: 128/128 exact, worst ulp 0
[2] gemm_nt_q_multi ... 96/96 exact    [3] gemm_nt_multi ... 48/48 exact
ALL PASS (0)
```

The roundtrip runs at exactly qwen4's shape (256 experts, top-8) against the CPU reference
built from the operand-level law — the inv table is the stable sort's exact inverse, drop path
(inverse = −1) included.

### 3c. kbench reachability — honest note

`rad-kbench` (fixture/oracle replay) **cannot** reach the two rows: libref, the oracle, has no
kernel for `moe_scatter_inv`/`moe_gather_inv` (`-m` real-model mode: "no oracle exists for it"
×820, all skipped; `--record-rows` likewise records nothing for them). This matches INTEGRATION
.md's combined-kbench census ("libr3dmoe 4 not-reached"). The rows are verified by the smoke
above + the live graph instead. (The libr3dmoe library's own build-time checks — 605/605 per
the integration log — predate this activation and are unchanged by it.)

### 3d. Engine smoke

Restart → engine up in ~45 s; `POST /completions` returns coherent text; other client's
streams decode normally (in-flight list healthy throughout). At temperature 0 the old and new
arch produce *different* continuations — expected: the fused router and the separate
gemm/topk/scatter path accumulate differently, and greedy sampling amplifies the rounding
difference chaotically. Both texts are plausible; the smoke (§3b) is the bit-exact check.

## 4. Step-time A/B and the launch-count estimate (honest numbers)

Engine is shared (contended timings); A/B done by swapping the .so back and restarting, same
fixed request (128 tok, temp 0, seed 42) on each:

| arch | step_ns_decode_recent | step_ns_decode_best | decode_tps | load context |
|---|---|---|---|---|
| old (pre-work baseline, hours uptime) | 11.76 ms | 10.16 ms | 198 | 4 big requests |
| old (swap-back test) | 13.17 ms | 12.42 ms | 127 | 221 s uptime, 4 streams |
| new (swap-in test) | 13.33 ms | 12.40 ms | 333 | 554 s uptime, 6 streams |
| new (final steady state) | 13.45 ms | 11.81 ms | 217 | 183 s uptime, 4 streams |

**Verdict: no measurable decode-step change** (recent +1.2…+2.1 %, best −0.2…−4.9 % — all
inside the ±1.5 ms contention noise; the old-arch best 12.42 vs new-arch best 11.81 even
favours the new arch). The launch-count arithmetic explains why:

Per decode step (41 MoE blocks = 40 trunk + 1 head):

- routing path: **1 launch → 3** (the fused `router_gemm_topk_scatter` is suppressed;
  gemm_nt + router_topk + moe_scatter_inv issue separately) = **+82 launches/step**
- gather: moe_gather's prepass+scan of the sort (chained launches are ON for this model —
  `/diagnostics`: "chained launches: on") → moe_gather_inv with none = **−41 kernels/step**
- net ≈ **+41…+82 dispatches/step ≈ +0.1…+0.3 ms** at 2–4 µs/dispatch ≈ **+1…+2 %** on a
  ~13 ms step — consistent with the measured recent-step delta, i.e. the gather saving
  roughly offsets the lost router fusion at decode.

**Superseding the research draft's estimate** (§b.4: "−41 launches, est 3–6 %"): the draft
counted the `router_topk_scatter` suppression as a *saving*, but at decode the op that fired
was `router_gemm_topk_scatter` (rfused), whose suppression *costs* +2 launches/block. The
gather-prepass saving is real but small at decode heights (ER ≤ ~72 slots at M≤9; the scan is
cheap). Where the inv pair should still win is **prefill** (rows > 64: routing path is 3
launches either way, while the gather skips a 16384-entry scan at M=2048) — unmeasured,
estimate only.

## 5. Fires-status survey — every row of the three shipped plugins

`row | plugin | op | arch names it? | fires on qwen4 today? | what would activate it`

### libr3dmoe (kernels/moe/) — 4 rows

| row | op | arch names it? | fires? | activation |
|---|---|---|---|---|
| `moe_scatter_inv_i32` | `moe_scatter_inv` | **yes** — MoeQ declares it when `Wire::inv` is allocated; **this slice allocates it** | **YES ×41** | done |
| `moe_gather_inv_bf16` | `moe_gather_inv` | **yes** — same wire | **YES ×41** | done |
| `gemm_i8a8_multi_m16` | `gemm_nt_q_multi` | arch names it at `rad_block_attn_gated_q.h:503` + `rad_block_dflash2.h:715/769`, but the row is **parked** (`C_EQ("r3dx_parked",1)`) → `rad_op_declared` false | no | sibling un-parks the row; qwen4exp's multi-stream GEMM sites then name it |
| `gemm_bf16_nt_multi` | `gemm_nt_multi` | named by the glm_kda block only; qwen4exp never names it | no | arch-side naming wherever qwen4exp issues several bf16 `gemm_nt` (e.g. stacked shared-expert linears), or a glm-style model |

### librhc (kernels/hc/) — 9 rows (all dormant on qwen4)

| row | op | arch names it? | fires? | activation |
|---|---|---|---|---|
| `mhc_collapse_rmsnorm_bf16` | `mhc_collapse_rmsnorm` | deepseek41 names it (`deepseek41.cpp:827`); qwen4exp's `rad_block_hc.h` names no `mhc_*` | no | qwen4exp hc-path restructure to name the fused collapse+rmsnorm op (deepseek41 pattern); cost = rewriting the hc block usage |
| `mhc_post_collapse_rmsnorm_bf16` | `mhc_post_collapse_rmsnorm` | deepseek41 (`:837`) | no | same |
| `ihc_pre_bf16` / `ihc_post_bf16` | `ihc_pre` / `ihc_post` | hyv4flash names them (`hyv4flash_common.h/_attn.h/_dfly.h`) | no | arch names ihc ops — qwen4exp's hc is stream read/write instead |
| `rmsnorm_ihc_junction_bf16` | `rmsnorm_ihc_junction` | hyv4flash | no | same (the 5→1 junction fusion) |
| `gate_mul_bf16` | `gate_mul` | hyv4flash family | no | qwen4exp fuses the shared arm into the gather (`act=sigmoid` inside `moe_gather_inv`) — gate_mul fires only on an ungated-shared naming path |
| `hc_token_gate_eval_bf16` | `hc_token_gate_eval` | **`rad_block_hc.h:719` — the block qwen4exp uses** — conditionally on the model's hc config carrying token gates; qwen4-35b-a3b's does not | no | a model/container config with token gates — **zero arch-code change** (naming site exists) |
| `hc_token_gate_add_bf16` | `hc_token_gate_add` | `rad_block_hc.h:857` (same) | no | same |
| `hc_cast_tgate_add_bf16` | `hc_cast_tgate_add` | `rad_block_hc.h:935` (same) | no | same |

Context: qwen4exp *does* name `hc_read` / `hc_write` / `hc_write_read` / `hc_enter` — those
fire via **libr3d** rows (`hc_read_e4m3` ×82+2, `hc_write_bf16` ×82, `hc_write_read_e4m3`
×79, `hc_enter_bf16` ×1). librhc ships no rows for those ops; its 9 rows serve the fused
mHC/ihc/token-gate family only.

### libr3dx (kernels/libr3dx/) — 5 rows

| row | op | arch names it? | fires? | activation |
|---|---|---|---|---|
| `rmsnorm_bf16` | `rmsnorm` | yes | **YES ×11 ×3 sites** (live before this change; part of the combined 2088/2088) | already active |
| `dflash_conv_add_rmsnorm` | same | `rad_block_dflash2.h:1007` names it (RAD_OP_OPT), but the dflash2 drafter is declared only when the container meta carries `draft.dflash_config` — this .rad uses the `rad_block_mtp_hc` head (MTP coupled 2 rounds), so no dflash ops exist in the graph | no | a dflash-drafter model variant **and** the sibling's real kernels (rows are stubs today) |
| `dflash_conv_had_quant_i8g` | same | `rad_block_dflash2.h:972` (same gate) | no | same |
| `attn_paged_gate_quant` | same | `rad_block_attn_gated_q.h:721` names the **unrotated** variant; qwen4exp's attn is hadamard-rotated (`q8_rot`) → names `attn_paged_gate_had_quant`, served by libr3d (fires ×11) | no | sibling adds had-rotated rows to libr3dx, or an unrotated model uses these |
| `gate_quant_fp8` | same | `rad_block_attn_gated_q.h:699` (same pattern; rotated path names `gate_had_quant_i8g`, libr3d serves it, fires ×41+41) | no | same |

### spechub (engine-side, not this repo) — 8 rows

`mtp_couple_propose` (×2) and `mtp_trav_verify` (×1) fire via spechub rows in the live graph;
the other 6 rows are dormant (engine plugin — outside this slice's dirs).

## 6. Follow-ups (outside this slice's dirs)

1. **An inv-writing fused router** would make the pair a pure win at decode: a
   `router_gemm_topk_scatter` row that also writes `inv` + a `rad_block_moe_q.h` exemption at
   `:1445` (today `scatter_inv` unconditionally zeroes `topk_scatter_rows`, killing both router
   fusions because neither fused router writes `inv`). Needs a common-header change → sibling
   or a follow-up slice.
2. **libavx host coverage for the inv pair** (the 82 host misses, §3a) — device-only today.
3. **Prefill measurement** of the gather-scan saving (§4) — the one place the pair should win
   outright; needs a prefill-heavy window on the contended engine.
4. `gemm_nt_q_multi` un-park (sibling) — arch naming sites already exist (§5).

## Files touched by this slice

- `source/arch/qwen4exp_fp8/qwen4exp_fp8.cpp` — the 3-site edit (§1). *Only source file touched.*
- `kernels/arch/README.md` — this document.
- `build/qwen4exp_fp8/` — build tree (untracked); `qwen4exp_fp8.so.pre-inv.bak` = old .so.
- Container: `/opt/radiance/share/radiance/architectures/qwen4exp_fp8.so` replaced (backup at
  `/tmp/qwen4exp_fp8.so.pre-inv` inside the container).
- Graph snapshots: `/tmp/graph_before.json` (old arch), `/tmp/graph_after.json` +
  `/tmp/graph_final.json` (new arch, pre/post swap-back cycle).
