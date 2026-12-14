# RESEARCH_bytes — where the per-decode-step bytes actually come from

Repo: `rdna3-fusions` · Engine: radiance 2.9.0 (docker `radiance`, http://127.0.0.1:8080) ·
Model: `qwen4-35b-a3b-uncensored-iq4r-v4.rad` (35B MoE, 41 routed-expert layers ×256 experts,
top-8, hidden 2048, expert unit = **1,586,688 B = 1.513 MiB**; 10,496 units = 16.65 GB total).
Measured 2026-12-15 on live engine, ~1.5 h uptime, 91,940 steps, 2 concurrent decode streams.
All numbers below are from `/stats`, `/diagnostics`, `docker logs`, `docker exec … dd`, `/proc`
— exact commands shown. Modeled estimates are flagged.

---

## TL;DR verdict

1. **Decode is no longer PCIe-byte-bound at steady state.** The heat engine has converged:
   80.2 % of expert units are VRAM-resident and they serve **95.8 % of all routed expert reads**
   (117,904,304 / 123,055,309 cumulative). Steady decode crosses PCIe for only **~2–3 MB/step**
   of experts (≈0.1 ms at 28 GB/s), versus the 247 MB/step the old static-placement model in
   `research/RESEARCH_hotpath.md` assumed. Residency is *read-weighted*, not unit-weighted:
   hot experts get promoted, so the miss rate (4.2 %) is far below the pinned fraction (19.8 %).
2. **NVMe contributes 0 B/step at steady state.** Disk tier is off (`ssd` tier 0 units,
   `ssd_reads` 0, "container on disk 0 B"); the 42.7 GB container + 19.07 GiB n-gram table +
   expert pool are all pinned/resident in host RAM. NVMe only mattered at load (3.1 GB/s).
3. **The VRAM side is now the bigger memory term:** ~893 resident expert reads/step ×
   1.587 MB ≈ **1.4–1.5 GB/step from VRAM** (~1.5 ms at 960 GB/s) before dense trunk,
   KV, logits. That matches hotpath's "VRAM BW 25–30 %" share; the "host streaming 55–70 %"
   share was a static-placement artifact and overstates current decode.
4. **Where PCIe still matters:** prefill/mixed steps and staging bursts. Cumulative
   `staged_bytes` 9.96 TB / `h2d_bytes` 10.26 TB over 91,940 steps — ~97 % of H2D is the
   prefill staging ring and promotion copies, concentrated in the 4.8 % of steps that are
   prefill/mixed. Busy-window decode measured 100 MB/step host reads (~3.6 ms at 28 GB/s
   if serialized) and prefill staging streams ~2.3 GB per prefill step.
5. **Placement knobs can move a little more bytes closer:** the two real levers are
   `embedding-placement: ram` (+970 MiB VRAM → +~640 expert units, −~30 % expected misses) and
   `gpu-headroom-mib: 1024→512` (+512 MiB → +~338 units). Both are worth ~0.5–1.0 ms/step in
   *busy* windows and ~0.02–0.05 ms in quiet decode. `expert-pin-top` is near-worthless now
   (readmit churn costs ≤0.1 ms; the engine's own A/B history says heat beats pin). The
   "PCIe link at 16 of 32 GT/s" lever is **DEAD on this hardware**: `/diagnostics`
   `link_chain` shows the mid-hop `01:00.0` maxing at 16.0 GT/s (a gen4 switch/bridge between
   the gen5 root port and the card) and the XFX 7900 XTX (Navi 31) is itself PCIe 4.0 — a
   reboot never trained it higher (owner-confirmed). The link-below-max WARN compares the
   trained rate against the *root port's* cap without checking per-hop ceilings.
6. **RAM reality:** the process pins 40.29 GiB of 62.3 GiB and is *not* thrashing (VmSwap
   304 MB, majflt Δ9/10 s); the 17 GiB host pool is ~80 % empty (2,079 of 11,216 slots used),
   so `host-pool-mib` can come down for stability headroom at zero byte cost.

---

## 1. Measurement setup

```sh
# tier / placement / mover counters (the whole experts block)
docker exec radiance curl -s http://127.0.0.1:8080/stats | python3 -m json.tool   # experts, link, passes
docker exec radiance curl -s http://127.0.0.1:8080/diagnostics                    # loopback-only (403 from host)
# delta windows during live decode (two grabs 10–15 s apart, per-step division)
#   -> see §2 numbers; script in §9
# startup report (current boot begins at log line 120124)
docker logs radiance 2>&1 | sed -n '120124,120354p'
# NVMe under the same file the engine reads
dd if=…/qwen4-35b-a3b-uncensored-iq4r-v4.rad of=/dev/null bs=4M count=2048 iflag=direct
dd if=… bs=4k count=262144 iflag=direct,nonblock skip=$((RANDOM%9000000))
# RAM pressure
grep -E 'MemTotal|MemAvailable|SwapFree' /proc/meminfo; docker stats radiance --no-stream
awk '/VmRSS|VmSwap/' /proc/3865481/status; awk '/pgmajfault|pswpin|pswpout/' /proc/vmstat
```

Two decode windows were sampled: a **quiet** window (pure decode, `pre=0 mixed=0 held=0`,
267–275 tok/s engine-wide, 11.5 ms steps) and a **busy** window (interleaved prefill/mixed
steps, 55–65 tok/s, 17–19 ms steps). Both matter; they are reported separately.

---

## 2. Per-step byte budget (measured)

Expert unit = 1,586,688 B (16,653,877,248 B / 10,496 units, `/stats` experts.bytes / n_units).

| Source | Quiet decode (MB/step) | Busy window (MB/step) | Evidence |
|---|---|---|---|
| **VRAM-resident experts** | ~893 reads × 1.587 MB ≈ **1,417 MB** | ~953 reads ≈ **1,512 MB** | Δrouted_res/step; 15 s window: routed_res Δ907,407 / 332 steps |
| **Host pool over PCIe (expert misses)** | 1.2–1.9 reads ≈ **2–3 MB** | 63.1 reads ≈ **100.1 MB** | Δ(routed−routed_res)/step: 1.9/1.4/1.2 (win0–2) vs 63.1 (12 s busy window) |
| **Host pool: staging/promotion H2D** | 0.2–2.4 MB | ~7.4 MB staging (+22.6k stage copies in 332 steps ≈ 68/step) | Δh2d_bytes/Δstaged_bytes; `stage_copies` Δ22,651 busy vs Δ3,456 quiet |
| **NVMe disk tier** | **0** | **0** | `ssd` tier 0 units, `ssd_reads` 0, `ssd_bytes` 0; nvme1n1 0 MB/s over 10 s live |
| **KV cache** | 0 streamed (`kv_stream_bytes` 0) | 0 | i4r KV fits VRAM pool; overflow goes to *host* KV tier (`vram_to_host` reserve 9,868,776 tokens) |
| Non-expert VRAM reads (dense trunk, embeddings, logits, MTP head) | not counted by experts block; hotpath model: ~25–30 % of step | — | `research/RESEARCH_hotpath.md` §chain |

Cumulative cross-checks (`/stats` link + ranks[0], 91,940 steps):

```text
routed 123,055,309   routed_resident 117,904,304  -> 95.81 % of expert reads served from VRAM
h2d_bytes 10.26 TB   d2h 0   ssd_reads 0   prefetched 0   kv_stream_bytes 0
staged_bytes 9.96 TB (stage_copies 5,078,690 × ~2.02 MB, stage_overflow 18,838)
stream_bytes 8.17 TB (= host-pool expert reads; ≈ 90.3 MB/step averaged over ALL steps,
                      dominated by the 1,118 prefill + 3,306 mixed steps = 4.8 % of steps)
```

So the honest per-step picture: **quiet decode ≈ 1.35 GB from VRAM + 2–3 MB from PCIe + 0 from
NVMe**; **busy decode ≈ 1.5 GB VRAM + ~100 MB PCIe expert reads + ~7 MB staging**; **prefill
steps stream ~2.3 GB of pooled experts through the 236.5 MiB staging ring each**.

Time translation (28 GB/s effective PCIe gen4 x16 @16 GT/s; 960 GB/s GDDR6):

- Quiet-decode PCIe expert traffic 2–3 MB ≈ **0.07–0.11 ms** of an 11.2 ms step (≈1 %).
- Busy-window PCIe expert traffic 100 MB ≈ **3.6 ms** if fully serialized (prefetch/overlap
  hides part of it; steps were 17–19 ms then, consistent with a real but not dominant cost).
- VRAM expert reads 1.35–1.42 GB ≈ **1.4–1.5 ms** — the floor that placement knobs cannot
  remove (they only move bytes *into* VRAM, where this cost already lives).
- Prefill staging ~2.3 GB/step ≈ **82 ms** at 28 GB/s per big prefill step — the link-speed
  lever matters here (see §7, lever 1).

### Why misses ≪ pinned fraction (the key insight)

Pinned units: 2,079/10,496 = 19.8 % of the expert mass, yet only 4.2 % of *reads* miss.
The heat engine (`--placement expert_tiered`, heat.cpp: "10496 movable units, 64 moves a step,
decay 0.985 hysteresis 1.50 …") promotes on use, so read-weighted residency is 95.8 %.
Churn is real but small: promotions 195,130 ≈ demotions 193,822, readmits 191,747 (98.3 % of
promotions re-promote a previously demoted unit — oscillation around the residency boundary),
`starved_slab` 8,552, `starved_pool` 0, `quarantined` 365,619, `refused` 91,509 of 3.77 M
dispatches. In quiet windows that is 0.13–1.5 moves/step ≈ 0.2–2.4 MB/step of churn traffic.

Per-layer residency (`layer_resident`): mean 205.3/256, min 130, max 240 — the MTP/draft layer
is the most starved (130–151 resident, up to 126 experts read from host per pass through it).

---

## 3. Placement / prefetch policy (source + docs)

- `core/place/heat.{h,cpp}`: decay-then-credit heat ranking, bit-exact `h*d + c*w`;
  `moves_per_step` budget per slab class; pinned units (`expert-pin-top`) are never demoted.
- `core/place/mover.{h,cpp}`: slot pools (7,141 slab slots + 32 shadow + turnover; 11,216
  pinned-pool slots at 17 GiB), flex lending from KV (2.06/2.13 GB currently lent) and arena
  (966.97 MiB); `starved_slab` = swap had no slot, `quarantined` = evicted-unit bookkeeping.
- `core/runtime/xprefetch.cpp` (`xp_bind`/`xp_judge`): next-layer expert prefetch, ring
  9.09 MiB / 12 MiB budget, "2 copies a routed layer by DMA". Currently **self-resting**:
  "the steps used 23 % of its last 608 copies, under the 30 % that pays for them" — with only
  2–3 MB/step of misses there is nothing left for prefetch to hide. Adaptive, leave it.
- `core/place/planner.cpp:1250-1284`, `config.cpp:1720`: `--expert-pin-top F` pins the hottest
  fraction by profile; heat never demotes pinned units.
- Prefill staging (`docs`/startup): "a 236.50 MiB ring at the top of the arena; a step of more
  than 1024 tokens copies the pooled experts of 40 routed layers onto the card up to 3 layers
  ahead" — this is the 9.96 TB `staged_bytes`, i.e. prefill (not decode) is the PCIe-heavy phase.
- `docs/GUIDE.md:219-220`: amdgpu pins ≲ RAM − RAM/64 − 1.5 GiB (≈60.3 GiB here; we pin 40.29);
  cap `checkpoint-slots` (320 slots = 19.8 GiB stalled decode on R9700; 32 = 1.97 GiB better;
  29K-prefix TTFT 3.4 s @0 vs 0.07 s @32). `docs/QWEN4-35B.md`: "Set num-speculative-tokens: 2"
  (R9700 tp1: 0→138, **2→215**, 3→204, 4→192, 5→173 tok/s — depth 2 is the sweet spot; we run 2).

---

## 4. VRAM breakdown (startup `vram split`, current boot, log line ≥120124)

```text
vram split    weights 14.43 GiB (experts 10.57 GiB of it), KV cache 3.95 GiB, a card
card          23.98 GiB VRAM (RX 7900 XTX gfx1100); driver drift 16 MiB
elastic       14.75 GiB  -> experts 10.57 GiB (72 %), kv cache 3.95 GiB (27 %)
weights by tier: VRAM 14.36 GiB, host pool 5.01 GiB, container on disk 0 B, mapped 19.07 GiB
fixed pools:  activation arena 985.90 MiB | step staging 77.86 MiB | hw queues 440.02 MiB
              expert prefetch 12.00 MiB | prefill staging ring 236.50 MiB (lent back when small)
KV pool:      3.95 GiB = 600,080 tokens (3 × 200,000 worst case); up to 3.58 GiB lent to experts
pinned host:  40.29 GiB (this process) | ttm.pages_limit 31.17 GiB
```

Since boot the heat engine has **grown the VRAM expert slab from 10.57 GiB to 12.44 GiB**
(8,417 units) by promoting from the pool and flex-lending KV (2.06/2.13 GB lent now; KV itself
only 17–32 % used). That is the engine doing the "move bytes closer to compute" work
autonomically — the static 10.57 GiB figure in the startup ledger is the *floor*, not the ceiling.
Embeddings (~970 MiB, `embedding-placement: vram`) and the MTP draft head are inside the
static/expert weights; the n-gram table (19.07 GiB) is `mapped` host RAM, read in place.

---

## 5. RAM pressure reality check

```text
MemTotal 66,935,463,936 (62.34 GiB)   MemAvailable 8,926,031,872 (8.3 GiB, /diagnostics)
SwapFree 256,504,537,088 of 266,287,964,160  -> ~9.2 GiB swap in use system-wide
engine:   VmRSS 43.3 GB   VmSwap 304 MB   pinned 40.29 GiB   majflt Δ9 / 10 s
docker:   41.23 GiB / 62.34 GiB
host pool: 11,216 slots budgeted (17 GiB), 2,079 used (3.07 GiB expert units;
           "host pool 5.01 GiB" incl. other host-resident weights) -> ~80 % empty, starved_pool 0
```

**The 17 GiB pool is not the constraint and is not thrashing.** The engine's own swap is 304 MB;
the ~9 GiB system swap belongs to other processes. Major faults are negligible (Δ9/10 s). The
binding resources are (a) VRAM for the expert slab and (b) the PCIe link rate for burst phases.
Lowering `host-pool-mib` trades nothing on the byte side (pool slots idle) and buys KFD/swap
headroom — a stability lever, not a speed lever.

---

## 6. NVMe and PCIe behavior

NVMe (Lexar EQ790 2 TB, 93 % full, same file the engine reads):

```text
dd bs=4M  count=2048 iflag=direct   -> 8.0 GiB in 3.23 s = 2.7 GB/s sequential
dd bs=4k  count=262144 iflag=direct -> 318 MB/s random 4k
boot load line: "20.71 GiB read in 35.8 s (0.6 GB/s); 7.2 s of that was the disk (3.1 GB/s)"
live decode:    nvme1n1 0 MB/s read + 0 MB/s write over 10 s; ssd tier 0 units
```

Disk tier is **off** in the running config (yaml `#weights-disk-tier: true` commented out) and
the whole container is resident, so NVMe = 0 B/step. Even if re-enabled, 2.7–3.1 GB/s vs 28 GB/s
PCIe means disk-tier experts would cost ~10× the link — only viable for cold/rare experts.

PCIe link (startup + `/diagnostics`):

```text
link 00:01.1  16.0 GT/s x16 (max 32.0 GT/s x16) -> … -> 03:00.0 16.0 GT/s x16   [100 % busy]
WARN link-below-max: … runs 16.0 GT/s x16 of its 32.0 GT/s x16 while the card is 100 % busy
fix: a link stuck one level down after long uptime has been cleared by a reboot; … reseat or move
```

The root port is gen5-capable; the link trained at gen4 (16 GT/s ≈ 31.5 GB/s raw, ~26–30 GB/s
effective). Utilization: quiet decode ~2–3 MB/11.5 ms ≈ **0.2–0.3 GB/s (≈1 % of link)** —
latency/issue-bound, nowhere near saturated. Busy decode ~100 MB/step ≈ 8.7 GB/s (~30 %).
Prefill staging ~2.3 GB/step is the only phase that can approach the link. So the link warning
is worth fixing (free 2× for bursts) but is not what limits quiet decode.

**Correction (2026-12-15 00:45, owner + `/diagnostics` link_chain):** the warning's "free 2×"
does not exist. Per-hop ceilings: root port `00:01.1` max 32.0 GT/s, but the mid-hop `01:00.0`
(max **16.0 GT/s** — a gen4 switch/bridge in the path) and the Navi 31 card (PCIe 4.0 by
silicon) both cap at gen4. Every hop already runs at ITS ceiling; a reboot cannot move it
(owner: "Link never gets to 32 even after rebooting"). The WARN is a root-port-cap heuristic.
16 GT/s x16 (~31.5 GB/s raw, 26–30 GB/s effective) is this machine's ceiling — burst phases
get what gen4 gives them.

---

## 7. Levers, ranked (honest estimates from the measured bytes)

Baseline step: 11.2 ms recent / 10.16 ms best (2-stream decode, ~260–275 tok/s engine-wide,
draft_accept 0.69, positions 85.4 % / 45.4 %). Savings assume 28 GB/s effective PCIe for host
bytes and note that quiet-decode headroom is tiny because host traffic is already ~0.1 ms.

| # | Lever | Byte effect | Predicted saving | Confidence | Generality |
|---|---|---|---|---|---|
| 1 | ~~Fix PCIe link 16→32 GT/s~~ — **DEAD on this hardware**: gen4 switch hop at `01:00.0` (max 16.0 GT/s) + Navi 31 card (PCIe 4.0); reboot confirmed no help | — | would have been ~1.8 ms/busy step + ~40 ms/prefill if the link could double; now 0 | — | needs a gen5 card **and** a gen5 path end-to-end; engine/driver-wide when it happens |
| 2 | **`embedding-placement: ram`** (engine's own fix-list suggestion) | frees ~970 MiB VRAM → +641 expert units (+6.1 %); pinned 2,079→~1,438 | Miss reads −31 %: busy 100→69 MB (**~1.1 ms/busy step**); quiet 2.5→1.7 MB (~0.03 ms). Risk: embedding/logits gather moves to PCIe (1 row/step ≈ KB — negligible unless logits reads the full tied matrix; A/B to confirm) | Medium (needs A/B; unit math solid) | Knob generic; payoff scales with expert mass (bigger for 35B than inkling-2-mini) |
| 3 | **`gpu-headroom-mib: 1024→512`** (the commented 512 variant) | +512 MiB VRAM → +338 units (+3.2 %) | Busy 100→84 MB (**~0.6 ms/busy step**); quiet ~0.02 ms; old boot ran at 96 MiB headroom without OOM | Medium | Engine-wide |
| 4 | **`expert-pin-top` (uncomment)** | pins hottest F by profile; kills oscillation for the pinned set | Ceiling = readmit churn only: 1.2 readmits/step × 1.513 MiB ≈ 1.9 MB ≈ **≤0.07 ms**; prior A/B (#906): "heat engine beats static pinning; was leaving ~5700 hot experts slotless" | Low (likely ~0, possible regression) | Knob generic; profile model-specific |
| 5 | **`host-pool-mib: 17000→8000`** | frees ~9 GiB pinned RAM (pool 80 % empty, starved_pool 0) | **0 decode bytes**; removes KFD-eviction/swap risk (GUIDE:219 pin limit) | High (stability, not speed) | Engine-wide |
| 6 | **`checkpoint-slots: 8→4`** | frees 250 MiB pinned (8 × 62.53 MiB) | ~0 decode; costs TTFT on the 11 % prefix-miss path (hit rate 0.891; GUIDE: 0.07 s @32 vs 3.4 s @0 on 29K prefix) | Low | Engine-wide |
| 7 | **`weight_prefetch` depth / ring** | prefetch already self-resting (23 % < 30 % threshold) | ~0 — nothing left to hide at 2–3 MB/step misses; keep adaptive | High | Engine-wide |
| 8 | **`prefix-cache-mib: 4096`** | host-side, TTFT-only | 0 decode bytes | High | Engine-wide |

**Total realistic gain:** quiet decode ~0.05–0.15 ms/step (~1 %, levers 2+3 combined at best);
busy/interleaved windows ~1–1.5 ms/step; prefill/TTFT: no remaining lever (the link is at its
hardware ceiling — lever 1 dead). The placement knobs are *near-exhausted* — the heat engine
already moved 80 % of expert mass and 96 % of expert reads onto the card. What remains is
dominated by VRAM-side reads (1.4–1.5 GB of expert weights/step ≈ 1.5 ms floor) plus dense/KV/
logits traffic and launch dispatch (hotpath's 5–10 % post-fusion), not by host↔device bytes.

Ranked answer to "can more bytes live closer to compute?": **yes, but the remaining headroom is
~980 expert units (~9 % of the mass)** via levers 2+3, worth ~1 ms in busy windows and ~0.05 ms
in quiet decode — and with lever 1 dead, that IS the whole placement budget.

---

## 8. Generality (owner note: "everything gets faster in general")

- **Lever 1 (PCIe link gen5)** — engine/driver/hardware-wide. Every tiered-MoE model on this
  box (inkling-2-mini included) and every prefill benefits; nothing qwen4-specific.
- **Lever 2 (embedding→ram)** — knob is engine-wide; the *payoff* scales with expert mass and
  the host/VRAM squeeze: large for qwen4-35B (10.6 GiB expert slab vs 14.4 GiB pool), smaller
  for inkling-2-mini (15.5 GB container, less pressure), and relevant for any future >24 GiB
  expert set. The gather-risk A/B is per-model (tied vs untied embeddings).
- **Lever 3 (headroom 512)** — engine-wide, model-agnostic (pure VRAM arithmetic).
- **Lever 4 (expert-pin-top)** — knob generic, but the heat-vs-pin verdict is workload/profile
  specific; re-run the A/B per model (`expert-profile`).
- **Lever 5 (host-pool-mib down)** — engine/driver-wide (amdgpu pin limit, KFD eviction risk).
- **Lever 6 (checkpoint-slots)** — engine-wide; slot size (62.53 MiB) is qwen4-specific
  (linear-attention state), the "cap it" rule is generic (GUIDE:220).
- **Lever 7 (prefetch resting)** — engine-wide adaptive policy; generic.
- **Lever 8 (prefix-cache-mib)** — engine-wide; hit rate (0.891) is workload-specific.
- **Structural findings that generalize:** read-weighted residency ≫ unit-weighted residency
  (§2 insight); NVMe ≈ 0 when the container fits in pinned RAM; prefill staging (not decode)
  is the PCIe-heavy phase; heat-engine promotion already does most of what manual placement
  knobs promise. These hold for any `expert_tiered` model on this box.

---

## 9. Caveats / open items

- Windows were sampled while other clients shared the engine (`running=2`, prompts 89k–146k,
  prefix hit 0.891); the "busy" window's 100 MB/step includes prefill-interleaved steps
  (`mixed_step_target_misses` path), so it is an upper bound for pure decode under concurrency.
- `radiance_fleet_host_read_bytes` still reads 0 (hotpath caveat stands) — host bytes here come
  from `stream_bytes`/Δ(routed−routed_res), cross-checked against h2d and staged deltas.
- Layer-resident min 130/256 (MTP layer): a per-layer pin or larger layer-floor could be tested,
  but churn is only ~1.2 moves/step, so expected gain ≤0.1 ms. Not briefed further.
- Lever 2's logits-gather risk is unverified: if `logits_gemm` reads the full tied embedding
  matrix per step, embedding→ram adds ~254 MB/step of PCIe (≈9 ms!) — must A/B before adopting.
  (Startup says `logits_gemm_i8` selected; the hotpath chain counts logits reads once/step.)
- Link-below-max **re-checked** (2026-12-15 00:45): `/diagnostics` `link_chain` gives per-hop
  `max_speed` — `01:00.0` maxes at 16.0 GT/s, root port at 32.0, card is Navi 31 (gen4).
  Ceiling confirmed at every hop; the WARN is a root-port heuristic. "Re-check under a long
  prefill" is moot.
- Draft depth: positions 85.4 %/45.4 % at depth 2 matches QWEN4-35B.md's R9700 table
  (2→215 tok/s best); depth 3+ costs more than it gains there — unchanged recommendation.

### Delta-window script (repro)

```python
# grab /stats twice, divide deltas by Δsteps; B = experts.bytes/experts.n_units = 1,586,688
# key fields: steps, experts.{routed,routed_res,promotions,demotions,readmits,stage_copies,
#   staged_bytes,tiers}, link.{h2d_bytes,stream_bytes,staged_bytes,ssd_reads,kv_stream_bytes},
#   step_ns_decode_recent, decode_tps, steps_prefill/mixed/held
# quiet window result:  miss/step 1.2–1.9 (2–3 MB)   h2d/step 0.2–2.4 MB   step 11.5 ms
# busy  window result:  miss/step 63.1 (100.1 MB)    stage 68/step        step 17–19 ms
```
