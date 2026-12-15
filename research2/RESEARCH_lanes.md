# RESEARCH_lanes.md — does single-stream decode waste the XTX's lanes?

Date: 2026-12-15 (CET). Card: RX 7900 XTX gfx1100 (`card1`, 0000:03:00.0, 1002:744c — engine rank 0; `card0` is a Vega 1002:687f).
Stack: radiance 2.9.0, docker `radiance`, engine http://127.0.0.1:8080. Model baseline: **qwen4 35B MoE top-8-of-256, IQ4R trellis weights** (`/models/qwen4-35b-a3b-uncensored-iq4r-v4.rad`), decode M=1, speculative verify batches ~2.24 tokens/step, draft_accept 0.70.
Repo: `/run/media/nerdrx/Lex/Hermes/rdna3-fusions` (git repo, git not run; reference tree `source/` = radiance 2.9.0).
Companions: `research/RESEARCH_hotpath.md` (bottleneck ranking), `research/RESEARCH_fusions.md` (116 RDNA4-only families).

---

## Verdict (TL;DR)

1. **The lanes are not wasted the way the kernel names suggest.** Every hot decode row in libr3d already
   carries a lane-parallel GEMV/dot arm that is selected at M=1; the `m16`/`m64` in the names is the tile
   cap, not what runs at M=1. Measured (clean, cold weights, gfx1100): the trellis row's GEMV at M=1 is
   **24–31 % faster** than the same kernel's tile path at M=2 with identical weight bytes
   (110.37 µs vs 145.93 µs at N=34816 K=5120), and the int8 GEMV absorbs 8× the rows for +11 % time
   (204.73 → 228.22 µs) — speculative-verify batches ride nearly free on one weight fetch.
2. **Decode is byte-bound, so the "wasted" lanes are mostly free.** At M=1 the trellis GEMV sustains
   ~810 GB/s of weight traffic against a 693–731 GB/s cold-DRAM calibration; the 8-bit row (1.85× the
   bytes) is exactly 1.85× slower. ALU (trellis lane-map decode, ~300 vector instr/unit/lane) hides under
   the fetch. What actually costs the step: **launch floor** (~1030–1340 device launches × 2.4–2.7 µs ≈
   2.5–3.6 ms), **host-tier expert streaming over PCIe** (~119–142 MB/step ≈ 4.8–7 ms, 55–70 % of step),
   and a **power cap that moved** (294 W live vs 399 W at engine start; clock oscillates 1.3–2.8 GHz
   under load while PPT throttlers bind in every run).
3. **~~The most generic lever is driver-side, not kernel-side~~ — SUPERSEDED by owner ruling
   (2026-12-15): the low cap is intentional (card longevity/heat), so L1 is off the lever list.**
   The drift measurements below stand as facts, not action items. The remaining program is
   kernel/arch-side: L2/L3 (inv-pair arch buffer, logits trim, fusion merge).
   The card's power cap, OD voltage offset
   and sclk ceiling have all drifted across restarts/resumes (cap 294↔399 W, offset −20↔−43 mV,
   ceiling 2482↔2928↔3027 MHz) and the engine's own boot note warns the driver "can fail to" re-upload
   OD settings on runtime resume. Two sysfs writes + a cap raise benefit every op on the card — every
   model, decode and prefill alike (§7).

---

## 0. Method, environment, calibration

Commands used (all outputs verbatim in §8):

```bash
# clean fixture replay (qwen3.8-27b-iq8r-dflash shapes, 307 timed cases)
docker exec radiance sh -c 'rad-kbench --timing-only --bench-flush 256 --report /tmp/kbench_fix.md \
  --op gemm_nt_q --op moe_gemm --op gemm_nt --op logits_gemm --op gemm'
# model-shaped runs (qwen4 declares its own rows)
docker exec radiance sh -c 'rad-kbench -m /models/qwen4-35b-a3b-uncensored-iq4r-v4.rad --timing-only \
  --bench-flush 256 --max-bytes 1792 --max-ctx 2048 --max-cases 1 --report /tmp/kbench_q4e.md \
  --op gemm_nt_q --op moe_gemm --op gemm_nt --op logits_gemm --op hc_ --op gated --op router \
  --op moe_gather --op moe_scatter'
# load sampling
docker exec radiance sh -c 'cat /sys/class/drm/card1/device/gpu_busy_percent \
  /sys/class/drm/card1/device/pp_dpm_sclk /sys/class/drm/card1/device/hwmon/hwmon2/power1_average'
# overdrive resume check
journalctl -k | grep -i overdrive        # 0 hits this boot; 319 amdgpu lines
docker logs -t radiance 2>&1 | grep -E 'power  cap|od-runtime-suspend'
```

Calibration as measured this session (rad-kbench headers):

| run | launch floor (in-batch / alone) | read BW warm/cold (64 MiB) | clock (averaged after 2 s warm) | throttlers | state |
|---|---|---|---|---|---|
| fixture replay (`kbench_fix.md`) | **2.44 / 5.28 µs** | 2191 / 693 GB/s | 2551–2984 MHz (per-batch) | PPT0+PPT1(+TEMP_HOTSPOT) | engine idle |
| first fixture run (`kbench_timing.txt`) | 2.66 / 5.64 µs | 2113 / 700 GB/s | 2401 MHz | PPT0+PPT1 | engine idle |
| model run q4e (`kbench_q4e.md`) | **2.54 / 5.48 µs** | 2066 / 697 GB/s | 1927 MHz avg; **2951–3008 MHz per timed batch** | TEMP_HOTSPOT (at idle) | engine idle, clean |
| model run q4b | **27.19 / 28.00 µs** | 405 / 421 GB/s | 2751 MHz | PPT0+TEMP_HOTSPOT | **engine decoding (contended)** |
| model runs q4c/q4d | 2.41 / 5.16 µs | — | 2925 / 2634 MHz | TEMP_HOTSPOT / PPT1 | device rows *withheld* (clock moved / rotation served from cache during calibration) |

Cross-run comparisons are noisy (clock state differs); **within-run comparisons are valid** and are what
this document relies on. `decode_tps` observed live: 261–367 tok/s; `step_ns_decode_best` 10.16 ms,
`recent` 11.08–11.50 ms (once 20.71 ms under contention); `draft_accept` 0.695–0.701; `prefix_hit_rate`
0.88–0.91.

---

## 1. What a decode step actually issues

Launch census from `/home/nerdrx/graph.json` (`sum(count)` over 233 nodes = **1636 launches/forward**,
all bands included; device-band kernel launches per `RESEARCH_hotpath.md`: **~1030–1340/step**):

| family | launches/step | M=1 cost (q4e, clean) | family estimate |
|---|---|---|---|
| `hc_*` (read 82 + write 82 + write_read 79) | 243 | hc_read 17.87 / 15.11 µs, hc_write_read 18.48 µs, hc_write 2.97 µs | **≈ 3.2 ms** |
| `moe_gemm_q` → `moe_gemm_iqr` | 82 | **unmeasured** (see §2.5) | ≈ 5–5.5 ms (derived, traffic math) |
| `gemm_nt_q` (i8a8-halo 6 shapes + trellis shapes) | 189 | 4.47–22.71 µs (i8a8 shapes) | ≈ 1.5–2.5 ms |
| `gated_had_quant_i8g` | 82 | 2.71 µs | ≈ 0.22 ms |
| router family (`router_topk_scatter` 41 + `router_topk` 41 + `moe_router_gemm_topk_scatter` 41) | 123 | 5.14 / 3.92 µs | ≈ 0.6 ms |
| `moe_scatter` + `moe_gather` | 82 | 2.89 / 4.23 µs | ≈ 0.3 ms |
| `gemm_nt` bf16 (4 shapes) + `layernorm` + misc | ~300 | 3.43–6.21 µs | ≈ 1 ms |
| **launch floor alone** | 1030–1340 × 2.41–2.66 µs | — | **2.5–3.6 ms** (hotpath says 2–4 ms) |

Sum ≈ 12–14 ms — consistent with the measured 10.2–13.5 ms step (estimates overlap; the floor is partly
inside the per-launch times). The `gemm_nt_bias_tiled` rows timed in q4e (11.80–101.56 µs at M=1) are
**vision-tower shapes** (1152/4304/4608 dims) — not on the text-decode critical path.

Band → kernel map (live `/graph`, unchanged this session): `moe_gemm_q` (M ≤ 2048) → `moe_gemm_iqr`;
`gemm_nt_q` M ≤ 16 and 16–64 → `gemm_nt_q_iqr_m64`, M > 64 → `gemm_nt_q_iqr_tiled`; the six r4d-layout
ops → `gemm_nt_q_i8a8_halo_m16` (M ≤ 16); `gemm_nt` → `gemm_nt_bf16_m16_halo` (M ≤ 16) / `_m64_halo` /
`_tiled_halo`. Weight tiers (`graph.json`): 41 984 conditional entries, **16.65 GB total — vram
8 676 009 984 B (52.1 %) / pinned-host 7 977 867 264 B (47.9 %)**; gate_up 11.06 GB, down 5.60 GB,
41 expert layers. Engine cumulative: `h2d_bytes` 14.05 TB, `staged_bytes` 13.55 TB, `stream_bytes`
11.18 TB; `dispatched` 158 631 425 of which **`unordered` 29 724 908 (18.7 %)** — dispatches issued
without the hazard barrier bit (`core/runtime/ctx.h:474`).

---

## 2. Q1 — WMMA tile utilization at M=1: is there a GEMV / dot path, and does it win?

### 2.1 Every hot width already has a lane-parallel arm (grep evidence)

`grep -rn 'gemv|dot2|v_dot' source/` → 80 matches; the dispatch inventory:

| width family | row(s) live | M=1 arm | tile/WMMA arm | small-M rule (source) |
|---|---|---|---|---|
| IQR trellis (iq4r) | `gemm_nt_q_iqr_m64` | `iqr_gemv_kernel` (`r3dh_gemm_iqr.hip:80`) | `iqr_m16`-style tile | `gemv_max() = F::B<=3 && SC==kRowF32 ? 2 : 1` → **M=1 always GEMV** |
| MoE over trellis | `moe_gemm_q` → `moe_gemm_iqr` | `dot_run` inside `r3dh_moe_gemm_iqr.hip` | LDS transpose + **8 WMMA steps** per 16-row token tile | runs of 1–2 rows "take no tile at all"; "a decode step's runs are almost all of this kind" |
| int8 / iq8r | `gemm_nt_q_i8a8_halo_m16` | `r3dh_gemm_i8v_kernel` (`sudot4`, activations staged in LDS once, `I8V_D=2` lookahead) | `r3dh_gemm_i8a8_kernel` (`__launch_bounds__(BW*32)`) | `I8V_MAX_M 8`, `I8V_WAVES 320` split law; declines ≥ 64 KiB LDS → falls to tile |
| w4nl MoE | `moe_gemm_w4nl` | `moe_w4nl_gemv_kernel` (`r3dh_moe_gemv.hip:218`) | WMMA form | agrees 23 039/23 040 outputs with the WMMA form |
| bf16 | `gemm_nt_bf16_m16_halo` | `gemm_m16_kernel` dot arm (`dot4_f16x4`, `r3d_gemm_dt16_nt_m16.hip:141`) | `impl==1` → `r3d_gemm_dt16_nt_m16_wmma.hip` | M ≤ 16 stays with m16; `impl` is a tunable axis |
| logits i8 | `logits_gemm_i8` | dot arm in `r3d_logits_gemm_i8.hip` | `logits_wmma_kernel<bool I8,MT,NT,TB>` | "one group a stage is ~3 % slower at M ≤ 48" (WMMA still chosen there) |
| **w2a8 head** | `gemm_nt_q_w2a8_halo` (N=248320 K=2048, 1 launch/step) | **none** | `r3dh_gemm_w2a8_kernel_body<MT,NPW>` — grid.y tiles M, rows clamped | `R3DH_W2A8_BOUNDS` ladder 256/512/1024; **the one family without a GEMV arm** |

gfx11 has no gfx12-style lane instructions to miss — `libr3d/CMakeLists.txt`: *"the lane map, not a
missing instruction."* The GEMV arms are lane-map rewrites: 32 lanes = 16 weight columns × 2 row-halves,
one `sudot4`/`dot4_f16x4` per lane per K-group, DPP16 `red16` reduction tree + `__shfl_xor(v,16,32)`
across halves (`r3dh_gemm_iqr.hip`).

### 2.2 Measured: M sweeps on gfx1100 (clean fixture replay, cold 256-MiB weight rotation)

`gemm_nt_q_iqr_m64`, N=34816 K=5120 group=128 (u4 trellis weights ≈ 85 MiB + scales):

| M | 1 | 2 | 4 | 8 | 9 | 18 | 32 | 33 | 64 |
|---|---|---|---|---|---|---|---|---|---|
| µs | **110.37** | 145.93 | 148.50 | 148.73 | 148.88 | 173.33 | 172.03 | 243.02 | 327.29 |

Same kernel, other shapes (M=1 vs M=2): N=5120 K=25600 → 83.15 vs 118.27 (−29.7 %); N=5120 K=17408 →
57.48 vs 83.59 (−31.2 %); N=5120 K=4096 → 17.07 vs 24.01 (−28.9 %). (N=1024 K=5120 M=1 is bimodal —
median 67.17, min 6.70, ±52.5 % — small-shape GEMV is queue-sensitive; M=2/4/8 there are all ≈ 9.1 µs.)

`gemm_nt_q_iq8r_halo_m16` (i8v GEMV covers M ≤ 8), N=34816 K=5120 (u8 codes ≈ 170 MiB):

| M | 1 | 2 | 4 | 8 | 9 | 18 | 32 | 64 |
|---|---|---|---|---|---|---|---|---|
| µs | **204.73** | 225.77 | 218.83 | 228.22 | 212.42 | 228.00 | 230.06 | 431.01 |

`gemm_nt_bf16_m16_halo` (dot arm), N=1280 K=5120 bf16:

| M | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| µs | **18.63** | 18.73 | 19.48 | 22.26 | 36.87 |

Read-outs:

- **GEMV beats the tile path at M=1 by 24–31 %** on the trellis row and is already selected — the win is
  banked, not prospective. Source-measured confirmation (`r3dh_gemm_i8a8.hip` comments, gfx1151, M=4):
  WMMA→GEMV 2560×6144 95.9→75.4 µs, 1280×2560 20.1→17.1, 2560×640 12.8→9.9, 512×2560 12.1→8.9,
  2560×2560 38.5→31.0, 10240×2560 135→124; "M 1 and 8 ahead at every shape, M 16 stays with the tile."
- **M amortization is nearly free**: trellis row M=2→8 costs +1.9 % (145.93→148.73) for 4× the rows;
  int8 row M=1→8 costs +11.5 % for 8× the rows. At draft_accept 0.70 (~2.24 tokens/step) the verify
  batch pays ~M=2 prices — the lane-parallel arm is what makes speculative decode cheap.
- **Byte-bound proof**: trellis (u4, ~85 MiB) M=1 = 110.37 µs → ~810 GB/s of weights; iq8r (u8, ~170 MiB)
  M=1 = 204.73 µs → ~870 GB/s — same effective bandwidth, 1.85× the bytes, 1.85× the time. The bf16 m16
  row at M=1: 12.51 MiB / 18.63 µs = 704 GB/s ≈ the 693–731 GB/s cold calibration. At M=1 the kernels
  run at memory speed; the 15/16 unused WMMA rows cost nothing that bytes weren't already paying for.
- Why GEMV still wins 24–31 % at equal bytes: the tile path stages B-fragments through LDS and
  duplicates them across the wave (the i8v header: the tile "wastes half of what a wave holds" at small
  M); the GEMV path reads codes straight to registers with `cur`/`nxt` prefetch issued *before* the
  chain-wait (`r3dh_gemm_iqr.hip` — "the weights are read-only"), one `sudot4` per lane, DPP tree out.
  Fewer LDS round-trips, simpler lane map — exactly the hypothesis in the task.

### 2.3 Measured: qwen4's own decode shapes (q4e, clean, ~2950–3010 MHz per batch)

`gemm_nt_q_i8a8_halo_m16` at M=1 (int8-halo row, the six r4d-layout ops):

| shape | µs | weights | eff. GB/s |
|---|---|---|---|
| N=8192 K=2048 | 22.71 | 16.8 MB | 739 |
| N=2048 K=4096 | 12.91 | 8.4 MB | 650 |
| N=2048 K=2048 | 7.88 | 4.2 MB | 533 |
| N=1024 K=2048 | 5.76 | 2.1 MB | 365 |
| N=512 K=2048 | 4.57 | 1.05 MB | 230 |
| N=2048 K=512 | 4.47 | 1.05 MB | 235 |

Small shapes converge on the launch floor (2.54 µs) + bytes — at N ≤ 1024 the kernel is dispatch-bound,
not lane-bound. The hc family at M=1 (n=2048 hc=4): hc_read 17.87/15.11 µs, hc_write_read 18.48 µs,
hc_write 2.97 µs, hc_enter 2.72 µs — ~250 GB/s effective on ~4.3 MiB operands: **latency/occupancy-bound,
not bandwidth-bound**; this is what fusion candidate #1 in `RESEARCH_fusions.md` attacks (243 launches).

### 2.4 The one remaining tile-only family: the w2a8 logits head

`gemm_nt_q_w2a8_halo` (N=248320 K=2048, 1 launch/step, M range 1..32) has **no GEMV arm** —
`r3dh_gemm_w2a8_kernel_body` tiles M in grid.y with clamped rows. At M=1 that is 1/MT useful rows in
the M dimension, but the launch streams ~127–155 MB of 2-bit weights, so bytes dominate and the lane
waste is second-order: estimated ≤ 1–3 % of the step even if a GEMV arm recovered the full 24–31 %
seen on the trellis row. **Unmeasured**: its kbench cases need 2.84–2.93 GiB (model runs) / 7.11–7.28 GiB
(fixture runs, default budget) — over budget in every run this session. A `--max-bytes 3200` run with an
idle card would settle it.

### 2.5 Answer to Q1

Yes — a lane-parallel GEMV/dot path exists for **every** hot family except w2a8, it is selected at M=1,
and it beats WMMA tiles by 24–31 % on measured bytes. The residual "waste" at M=1 is: (a) the w2a8 head
(tile-only, ~1 launch, bytes-dominated), (b) the logits WMMA arm at M ≤ 48 by design (~3 % per source),
(c) small-N shapes pinned to the launch floor — fixable only by fewer/bigger launches (fusion), not by
lane maps.

---

## 3. Q2 — Trellis decode cost: lane-map ALU vs memory wait

### 3.1 The lane map, instruction by instruction (`kernelcommon/rad_gpu_iqr_dec.h`)

Per value, the computed-trellis (TrellisMad, IQR-V3, L=16) path is:

```
state_r = (state_{r-1} << B | code_r) mod 2^L        // tail-biting; bit-window ops
h       = (__umul24(st[i], A) + Bc) & 0x3F3F3F3F     // 3 ALU: hash fold
v       = sudot4(false, h, false, 0x01010101, ...)   // 1 ALU: 4-way dot into f32
```

plus, per row: LRB rounding `__builtin_fmaf((float)t, rq, 12582912.0f)` (1 ALU) and `unzero()` = 3
bytewise ops ("codes and zero are below 128, so bytewise subtraction borrows nothing once 0x80 is
added"). The decoder batches deliberately: *"All 64 states, then all 64 lookups, then the values: the
LDS reads go out together instead of each waiting on the last's use"* — state generation and table
lookups are software-pipelined across the row so LDS latency overlaps ALU.

- **No LDS in the GEMV mad path at all**: `s_tab` (the 65536-entry codebook staging) serves the table
  and tile forms; the computed-trellis GEMV derives values from `A`/`Bc` constants in registers. The
  LDS tile path uses `kTrPitch = 144` dwords/row (576 B; 16×144×4 B = 9 KiB per wave stage) — a pitch
  chosen for `ds_read_b128` conflict-freedom.
- Unit geometry: 16 rows × 128 K = one scale block = 32 lane segments; lane *l* holds columns
  4*l*..4*l+3 → **one `sudot4` per row per lane**. `r3dh_moe_gemm_iqr.hip` header: decode costs
  **"≈ 300 vector instructions a unit and lane whatever the code width"** — width changes the byte
  count, not the instruction count. That is the lane-map story in one line.
- Register pressure: the GEMV keeps `cur`/`nxt` weight dwords + state + accumulators in registers;
  the waves-per-EU attribute section (§4.1) shows the trellis GEMV lands at 115–120 VGPR — inside the
  12-waves-a-SIMD envelope gfx11 allows (1536 VGPRs/SIMD ÷ 128 = 12).

### 3.2 How much of the step is decode ALU vs memory wait?

Three independent measurements agree that **memory wait dominates and ALU hides under it**:

1. **Width sweep**: u4 trellis vs u8 iq8r at identical N,K — 1.85× the bytes, 1.85× the time (§2.2).
   Instruction count is identical ("whatever the code width"); time scales with bytes alone.
2. **M amortization**: M=2→8 on the trellis row = +1.9 % time for 4× the dot work — the extra rows'
   ALU (and the tile path's LDS transposes) fit entirely inside the existing memory wait.
3. **Bandwidth ceiling**: M=1 effective ~810–870 GB/s vs 693–731 GB/s cold-DRAM calibration — the
   kernels are *at* the memory system's speed, with L2/Infinity-Cache hits on the remainder.

Step-level budget (derived, §1): host-tier expert streaming ≈ 4.8–7 ms of a 10.2–13.5 ms step; the
trellis ALU for ~247 MB/step at ~300 instr/unit/lane is a few hundred µs of issue spread across 80 CUs
and fully overlapped. **The one regime where decode ALU stops hiding: when the power cap pulls clocks
down (§5) — instruction issue stretches with sclk while DRAM/PCIe bytes do not.** That is the honest
link between lever L1 and the lane-map cost.

### 3.3 moe_gemm_iqr — the one hot row with no kbench number

Never timed on this box: the model's trellis operands are declined by the reference ("it takes 3 of its
encoding's 5 planes, which decode to nothing on their own"), the moe cases need 1.52–1.55 GiB (over the
1-GiB budget in q4b; q4c/q4d's device rows were withheld), and the fixture replay lists
`model_moe_iqr_*_strict` under "Rows nothing ran". Derived estimate: 247 MB/step ÷ 82 launches ≈ 3 MB
per launch; 47.9 % host-tier → ~1.44 MB over PCIe at ~22 GB/s ≈ 65 µs + ~1.5 MB VRAM at ~700 GB/s
≈ 2 µs + ALU ≈ **~60–67 µs/launch → 5.0–5.5 ms/step (≈ 40–50 % of the step), ~90 % of it PCIe wait**.
This is the single biggest family and the reason lever L3 (placement/prefetch) ranks where it does.

---

## 4. Q3 — AMD-utilization angles

### 4.1 Occupancy / wave tuning (already instrumented as tunable axes)

- `r3dh_gemm_iqr.hip:90`: `__launch_bounds__(KW*kWave) __attribute__((amdgpu_waves_per_eu(VG==128 ? 12 :
  (VG==192 ? 8 : R3DH_IQR_DEF_WAVES))))`. gfx11 = 1536 VGPRs a SIMD at granule 8 → 12 waves ≤ 128 VGPR,
  8 waves ≤ 192. The 8-wave floor "moves the down-proj GEMV from 115 to 120 VGPR and reschedules it,
  measured on gfx1100 — the allocator reads the floor as a target, not just a cap."
- The kw axis: 4 waves for wide rows (N ≥ 2048), 8 for narrow; a T8 sweep measured **all within ~1 %**
  and was *not* kept as a floor for kw ≥ 4 rows ("what limits these rows is trellis decode, not wave
  count"). Honest verdict: occupancy tuning is a 0–2 % lever here, already harvested where it mattered.
- Launch-bounds inventory: i8a8 tile `BW*32`; i8v `512`; tiled GEMM `256`; dt16-m16 kernel and its
  split-reduce `kBlockThreads, R3D_WAVES(8)`; moe gate_up `32` (`__launch_bounds__(32)` scalar kernel);
  prefetch `256`.

### 4.2 LDS / carveout

64 KiB is the most a CU holds (i8v comment). Consequences already encoded: i8v **declines** staging
≥ 64 KiB and falls through to the tile kernel (real failure `hipErrorInvalidValue` on N 2816 K 8192
M 8); narrow rows clamp `nt` to 4 because 8 waves × 8 tiles × 36 dwords = 84 KiB > 64 KiB; the trellis
tile path stages 9 KiB/wave at kTrPitch 144. No carveout knob is exposed per-launch on RDNA3 (LDS is
uniform); the swizzle/pitch choice *is* the knob and it is already conflict-analysis-driven.

### 4.3 Buffer migration / async copies / prefetch

- **`prefetch` row exists and is wired**: `r3d_rows.cpp:1929` `ROW_DEV("prefetch","prefetch","misc", …
  r3d_rad_prefetch … r3d_rad_layout_any)` — "read a weight's leading bytes, 16 a lane over 64
  workgroups, so the next kernel streaming the weight finds them in the 64 MB on-die cache; meant for a
  second lane beside a collective." Tunable `nb` ∈ {16,24,32,48,64,128,256}, default 64. Because it
  takes `RAD_LAYOUT_ANY` it reads relaid heads **and IQR trellis planes and i8 planes** — one kernel,
  every width.
- Measured on the R9700 fleet (`r3d_prefetch.hip` header): the all-reduce between two GEMMs leaves
  memory idle; a 16 MB read on a second lane "took a layer from 84.0 us to 70.1" (−17 %); same stream
  gained nothing; the writes are nothing (XOR-folded loads into an empty `asm volatile`).
- Engine side already streams host-tier weights: `stream_bytes` 11.18 TB, `staged_bytes` 13.55 TB,
  heat-scheduler promotions 311 521 / demotions 310 523, `units` 10496 (vram 8107 / pinned 2389).
  No gfx12 `global_load_tr_b128` on RDNA3 — the prefetch-row trick is the available substitute.

### 4.4 PCIe relaxed ordering

- **No knob in libr3d**: `grep -rn 'relaxed' source/{libr3d,kernelcommon,libgeneric,libhalo}` returns
  only `memory_order_relaxed` atomics (`rad_ar_entry.h`, `rad_gpu_ar_wide.h`) — host-pinned reads are
  engine/PCIe-side, not kernel-side.
- The engine already exploits ordering slack: 18.7 % of 158.6 M dispatches issued `unordered` (no
  hazard-barrier bit). Relaxed-order PCIe reads for the pinned tier would be an engine/hipMalloc-host
  flag (`hipDeviceAttr`/mapping), measurable before any kernel work. Speculative 0–3 %: large
  sequential BAR reads are already near the link's efficiency; the win would be in removing fence
  stalls between dependent host reads, which the unordered-dispatch machinery partly covers.

### 4.5 Swizzle / DRAM interleave

Group-rotation (ROT) law from `r3dh_gemm_i8a8.hip`: rotating which copy of the weight set a launch
reads (DRAM channel interleave) **alone** took M=1 2560×2560 from 38.5 → 31.0 µs (−19 %); deeper rings
(3, 4 groups) and finer splits both measured slower. kbench's `--bench-flush` rotation is the same law
applied to measurement (cold weights, no cache luck).

---

## 5. Q4 — Driver/system state under load

### 5.1 Sampling during a 2000-token generation (24 samples, 3 s apart)

`gpu_busy_percent` 100 % (one 36 %), `mem_busy_percent` 37, sclk (`freq1_input`) **2141–2720 MHz**,
mclk pinned top (1249), `power1_average` **270–357 W vs the 294 W cap**, temp 83–86 °C, junction
**91–100 °C**. During kbench runs the same nodes oscillate 1328–2803 MHz on DPM level 1 with
`power1_average` 97–304 W and edge 65–71 °C.

Throttler state across every run this session: **PPT0+PPT1 binding throughout** (fixture runs),
TEMP_HOTSPOT on at idle in the later runs, PPT1 binding in q4d. Junction 91–100 °C is below the
throttle point — **the card is power-capped, not thermally capped**; the sclk oscillation *is* the
power cap doing DPM work inside a run.

### 5.2 The overdrive/cap timeline (the resume problem, confirmed)

```
$ docker logs -t radiance 2>&1 | grep -E 'power  cap|od-runtime-suspend'
2026-12-10T20:44:29Z  power cap 294 W (default 327 W, max 402 W) | voltage offset -20 mV | sclk 500-2928 MHz | …
2026-12-11T13:13:38Z … same, sclk 500-2482 MHz          ← ceiling dropped 2928→2482
2026-12-14T21:44:48Z  power cap 399 W | voltage offset -43 mV | sclk 500-2482 MHz
2026-12-14T21:47:03Z  power cap 399 W | voltage offset -43 mV | sclk 500-3027 MHz   ← ceiling raised again
LIVE (card1 sysfs):   power1_cap 294 000 000 µW | OD_VDDGFX_OFFSET -20mV | pp_od SCLK max 2943 MHz
                      power/control=auto, autosuspend_delay_ms=5000, runtime_status=active
```

The engine's own note (verbatim): *"od-runtime-suspend: card 0000:03:00.0 (rank 0): a voltage offset
of -43 mV is set and the card runtime-suspends when idle (power/control auto) — the driver re-uploads
overdrive settings on every resume and can fail to ("Failed to upload customized OD settings" in the
kernel log); a card that resumed without its offset clocks lower at the same power cap, and in a
tensor-parallel world sets the pace for every card. Fix: echo on | sudo tee
/sys/bus/pci/devices/0000:03:00.0/power/control keeps it resumed; check journalctl -k | grep -i
overdrive for failed uploads."*

`journalctl -k | grep -i overdrive` → **0 matches this boot** (boot 2026-12-13 22:28; 319 amdgpu
lines; dmesg otherwise sudo-gated). So no *failed* upload is logged now — but the live cap (294 W)
and offset (−20 mV) are the **Dec-10/11 values**, not the Dec-14 startup values (399 W / −43 mV):
the state still moves across restarts/resumes even without logged failures. `pp_dpm_sclk` exposes
only three levels (500 / 1328–2537 dynamic / 2482–2943) and level-1 clock oscillates 1.3–2.8 GHz
under load — the oscillation in §5.1 is this cap working, not a driver artifact.

### 5.3 Verdict for Q4

Headroom exists and is free: the card ran every benchmark with PPT binding at a 294 W cap whose max
is 402 W and whose logged-good state was 399 W / −43 mV / 3027 MHz ceiling. Under decode load it
absorbs 294–357 W and swings clocks 1.3–2.8 GHz as a result. Restoring the cap + pinning
`power/control=on` (or re-applying OD after each resume) attacks the one component of the step where
bytes *don't* hide the clock: issue-bound ALU, dispatch, and the launch floor itself.

---

## 6. Ranked levers (launch/traffic math, not vibes)

| # | Lever | Where | Estimated step effect | Basis |
|---|---|---|---|---|
| **L1** | **Power cap 294→399 W + pin OD across resumes** (`power/control=on`, re-apply −43 mV; verify `journalctl -k \| grep -i overdrive`) | driver/sysfs, zero kernel work | **−3…8 %** (3–8 % of the 30–45 % non-byte-bound share, at up to +20 % sustained clock) | §5: PPT-bound at 294 W with 402 W max; clock swings 1.3–2.8 GHz under load; Dec-14 log shows 399 W/−43 mV/3027 MHz was achievable |
| **L2** | **Fewer launches** (fusion per `RESEARCH_fusions.md`: hc family 243 launches ≈ 3.2 ms measured; router family 123; gemm_nt_q 189) | kernel + engine | **−12…17 %** per ~halving of device launches (−1.2…1.8 ms of the 2.5–3.6 ms floor+dispatch) | §1 census × q4e per-launch costs; floor 2.41–2.66 µs measured |
| **L3** | **Expert placement/prefetch** (grow vram share of the 16.65 GB expert set; fire the `prefetch` row beside collectives; heat-scheduler tuning) | engine + existing kernel | **−10…25 %** ceiling on the 4.8–7 ms PCIe wait; R9700 precedent −17 %/layer | §1 tiers (47.9 % pinned); §3.3 moe math; §4.3 prefetch row |
| **L4** | **Occupancy/vgpr tuning per decode shape** (tunable axes exist: `vgpr`, `kw`, `wv/sk/nt/impl`) | per-row tuning | **0…2 %** | §4.1: T8 sweep within ~1 %; the 115→120 VGPR reschedule was the one measured win |
| **L5** | **w2a8-head GEMV arm** (logits head, N=248320 K=2048, 1 launch/step) | kernel | **≤ 1…3 %**, unmeasured (cases over kbench budget) | §2.4 |
| **L6** | **PCIe relaxed ordering for host-pinned reads** | engine/hip mapping | **0…3 %**, speculative | §4.4: no libr3d knob; 18.7 % of dispatches already unordered |

Ordering rationale: L1 is free and touches everything; L2/L3 are the measured big families (hc ≈ 3.2 ms
and MoE ≈ 5 ms of a 10–13.5 ms step); L4–L6 are small or unproven and should not preempt L2/L3 work.
The GEMV-vs-WMMA question (the task's headline) is **already resolved in the code** — it appears here
as L5's only remaining instance, not as a lever.

> **OWNER RULING (2026-12-15): L1 is intentional, not drift.** The low cap (294 W vs 402 max) is a
> deliberate card-longevity/heat choice — **off the lever list**. The drift measurements stand as
> facts but are not action items. Remaining program is kernel/arch-side (L2/L3): the inv-pair arch
> buffer, logits trim, and the fusion merge.

---

## 7. Generality (owner's ask: is it iq4r-only?)

Baseline measurement model: qwen4-35B iq4r. Other models on this box: `inkling-2-mini-abliterated-iq4r-v4.rad`
(same trellis format), `qwen4-35b-a3b-iq8r.rad` / `-uncensored-iq8r.rad` (8-bit — the byte-bound regime
of §2.2), plus any dense bf16/i8 model.

| Lever | qwen4 iq4r (baseline) | inkling-2-mini iq4r | other MoEs (future) | dense bf16/i8 | prefill / large-M |
|---|---|---|---|---|---|
| **L1 clocks/power/OD-resume** | yes | yes | yes | yes | yes — **most general: every op, every model, decode+prefill; zero kernel code** |
| **L2 launch floor / fusion** | yes (1636 nodes) | yes (same hc/router/moe structure) | yes — MoE amplifies it (expert routing ops scale with layers) | partial — fewer launches/step, smaller prize | yes (prefill is dispatch-heavy too) |
| **L3 expert prefetch/placement** | yes (47.9 % pinned) | yes if it has host-tier experts; a *mini* model may fit fully in vram → lever shrinks | yes for any MoE that overflows vram; the `prefetch` row is `RAD_LAYOUT_ANY` (any weight form) | little — dense 35B-class fits vram; no host streaming | matters less (compute-bound) |
| **L4 occupancy/vgpr tuning** | yes | yes | yes | yes — axes are per-row, width-agnostic | yes (tile kernels are occupancy-tuned the same way) |
| **L5 w2a8-head GEMV** | yes (head exists) | yes if it carries a w2a8 head | yes | yes (logit head always runs) | yes (M ≤ 32 band is shared) |
| **L6 PCIe relaxed ordering** | yes (host tier) | conditional on host tier | yes for host-tier MoEs | little (vram-resident) | partial (H2D staging of activations) |
| **Trellis lane-map cost (§3)** | **iq4r-specific arithmetic** — but inkling-2-mini is the same format, so on *this box* it generalizes to every model loaded | same | any trellis width (u3/u4/u5 all appear in qwen4's own tensors: `codes=u3/u4/u5` per tensor) | n/a (no trellis) — the *lesson* (batch LDS lookups, prefetch before chain-wait) generalizes; the 300-instr count does not | n/a at large M (tile path takes over) |
| **WMMA-vs-GEMV at M=1 (§2)** | measured on the iq4r row | same rows serve it | per-width arms exist for i8a8/iq8r/w4nl/bf16 — **structure generalizes; the 24–31 % number is trellis-row-specific** | bf16 m16 dot arm + i8v GEMV cover dense models' M=1 | M > 8/16 → tile path by design (amortization measured: +1.9 % M2→8) |

**The driver/clock findings are the most general** — they are the only lever that needs no model, no
kernel, and no weight format: the same 294 W cap, the same resume-time OD re-upload, and the same
PPT-bound clock oscillation apply to inkling-2-mini, to a dense model, to prefill, and to the logits
head alike. Everything below L1 in §6 buys speed for *some* models; L1 buys it for all of them.

---

## 8. Evidence appendix (exact commands → key outputs)

### 8.1 Fixture replay speed rows (clean; `rad-kbench --timing-only --bench-flush 256 --report …`)

```
| `gemm_nt_q` | `gemm_nt_q_iqr_m64` | `N=34816 K=5120 group=128 dtype=i8a8h M=1`  | 110.37 µs | 2955 MHz | 172.73 MiB operands |
| … M=2 145.93 | M=4 148.50 | M=8 148.73 | M=9 148.88 | M=18 173.33 | M=32 172.03 | M=33 243.02 | M=64 327.29 |
| `gemm_nt_q` | `gemm_nt_q_iq8r_halo_m16` | `N=34816 K=5120 group=256 M=1` | 204.73 µs | 2874 MHz |
| … M=2 225.77 | M=4 218.83 | M=8 228.22 | M=18 228.00 | M=32 230.06 | M=64 431.01 |
| `gemm_nt`   | `gemm_nt_bf16_m16_halo`  | `N=1280 K=5120 dtype=bf16 M=1` |  18.63 µs | 2978 MHz |
| … M=2 18.73 | M=4 19.48 | M=8 22.26 | M=16 36.87 |
```

### 8.2 qwen4 model rows at M=1 (q4e, clean; `--max-bytes 1792 --bench-flush 256`)

```
launch floor: 2.54 us in-batch / 5.48 us alone;  clock: 2951–3008 MHz on timed batches
| `hc_write_read` | hc_write_read_e4m3 | n=2048 hc=4 … M=1 | 18.48 µs |
| `hc_read`       | hc_read_e4m3       | n=2048 hc=4 … M=1 | 17.87 / 15.11 µs |
| `hc_write`      | hc_write_bf16      | n=2048 hc=4 M=1   |  2.97 µs |  | `hc_enter` | hc_enter_bf16 | n=2048 hc=4 M=1 |  2.72 µs |
| `gemm_nt_q` | gemm_nt_q_i8a8_halo_m16 | N=8192 K=2048 M=1 | 22.71 µs | … N=2048 K=4096 12.91 | N=2048 K=2048 7.88 | N=1024 K=2048 5.76 | N=512 K=2048 4.57 | N=2048 K=512 4.47 |
| `router_topk_scatter` | … M=1 | 5.14 µs | | `router_topk` 3.92 | | `moe_gather` 4.23 | | `moe_scatter` 2.89 | | `gated_had_quant_i8g` 2.71 |
| `gemm_nt` | gemm_nt_bf16_m16_halo | N=1/64/256/640 K=2048 M=1 | 3.43 / 3.83 / 4.03 / 6.21 µs |
```

### 8.3 Skips that bounded the evidence (honest gaps)

```
moe_gemm_q   (reference: trellis operand 'b' = 3 of 5 planes) → model_moe_iqr_* never ran   [q4b/q4e]
moe_gemm_q   (one case needs 1.52–1.55 GiB, over the 1.00 GiB budget)                        [q4b]
gemm_nt_q    (trellis planes: ssm_inz u5, attn_qg u5, attn_k u3, attn_output u4/bf16-scale,
              ffn_gate_up_shexp u3 — "decode to nothing on their own")                        [q4b/q4e]
logits_gemm  (one case needs 2.84–2.93 GiB / 7.11–7.28 GiB, over budget)                      [q4b/q4e/fixture]
mtp.draft_head.weight (u2*f16[1x128]-u8[1x128]: plane holds 508 559 360 elems, reader wants 127 139 840)
q4c/q4d      (device timings withheld: clock moved / rotation served from cache during calibration)
q4b          (ran while engine decoded: floor 27.19 µs, cold BW 421 GB/s — absolute values inflated)
```

### 8.4 Driver/system state

```
$ cat /sys/class/drm/card1/device/hwmon/hwmon2/power1_cap        → 294000000   (max 402000000, default 327000000)
$ cat /sys/class/drm/card1/device/pp_od_clk_voltage | tail -2    → OD_VDDGFX_OFFSET -20mV (range -450..0)
$ cat /sys/class/drm/card1/device/power/control                  → auto   (autosuspend_delay_ms 5000)
$ journalctl -k | grep -ci overdrive                             → 0      (319 amdgpu lines this boot)
generation-load samples: busy 100 %, sclk 2141–2720 MHz, power1_average 270–357 W, temp 83–86 °C, junction 91–100 °C
kbench-run samples:      busy 20–100 %, sclk level-1 oscillation 1328–2803 MHz, power 97–304 W, temp 65–71 °C
docker logs (od-runtime-suspend + power-cap timeline): see §5.2
/stats: decode_tps 261–367, step best 10.16 ms / recent 11.08–11.50 ms, draft_accept 0.695–0.701
graph.json: 1636 launches/forward; vram 8 676 009 984 B (52.1 %) / pinned 7 977 867 264 B (47.9 %) of 16.65 GB experts
engine passes: dispatched 158 631 425, unordered 29 724 908 (18.7 %); h2d 14.05 TB, staged 13.55 TB
```

### 8.5 Source anchors (file:line)

```
source/libr3d/r3dh_gemm_iqr.hip:80        iqr_gemv_kernel; :90 waves_per_eu attribute; gemv_max(); red16 DPP tree
source/libr3d/r3dh_gemm_i8a8.hip:268-340  I8V_MAX_M 8 / I8V_D 2 / I8V_WAVES 320; r3dh_gemm_i8v_body; ROT law; WMMA→GEMV µs table
source/libr3d/r3dh_moe_gemm_iqr.hip:1-60  dot_run vs 8-WMMA-steps; "~300 vector instructions a unit and lane"; no LDS staging in K loop
source/libr3d/r3dh_moe_gemv.hip:218       moe_w4nl_gemv_kernel (23 039/23 040 agreement)
source/libr3d/r3dh_gemm_w2a8_nt.hip       R3DH_W2A8_BOUNDS; grid.y M-tiling, rows clamped; no GEMV arm
source/libr3d/r3d_gemm_dt16_nt_m16.hip    gemm_m16_kernel dot arm (:141 dot4_f16x4); impl==1 → WMMA arm
source/libr3d/r3d_logits_gemm_i8.hip      logits_wmma_kernel; "~3 % slower at M <= 48"
source/libr3d/r3d_prefetch.hip + r3d_rows.cpp:1929  prefetch row, RAD_LAYOUT_ANY, nb tunable; 84.0→70.1 µs/layer
source/kernelcommon/rad_gpu_iqr_dec.h     rows()/hashes()/stage()/fetch()/unzero(); kTrPitch 144; tail-biting; LRB fmaf
source/libr3d/CMakeLists.txt              "^gfx11"; "the lane map, not a missing instruction"
source/core/runtime/ctx.h:474             unordered = dispatches without the barrier bit (haz_mark)
```

---

## Caveats

- Fixture shapes ≠ qwen4 shapes (the replay fixture is qwen3.8-27b-iq8r-dflash: K=5120/17408/25600 vs
  qwen4's K=512–4096). Kernel-level *rankings* transfer; absolute µs do not — q4e supplies qwen4's own
  shapes for everything except the trellis rows.
- `moe_gemm_iqr` (the biggest family) has **no measured µs on this box**; its 5–5.5 ms is derived from
  the 247 MB/step traffic figure and the tier split, not timed.
- q4b ran contended (engine decoding): usable only for relative ordering.
- Clock state differed across runs (averaged 1927–2925 MHz; per-batch 2951–3008 in q4e) — compare
  within-run only.
- `decode_tps` varies 261–367 across sessions (prefix-hit rate, KV util, contention); step estimates
  inherit that spread.
- The power-cap discrepancy (294 W live vs 399 W at engine start) is observed, not explained: no
  overdrive failure is logged this boot, yet the cap/offset/ceiling all sit at their older values.
  Treat "restore 399 W / −43 mV / pin control" as a hypothesis with a measured motivation, to be
  A/B'd with a quiet-window generation before/after.
