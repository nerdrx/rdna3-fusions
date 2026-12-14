# kernels/moe — the RDNA3 MoE + multi-GEMM slice (`libr3dmoe`)

Out-of-tree plugin slice for radiance 2.9.0 on gfx1100 (RX 7900 XTX): the **MoE
inverted-index pair** (`moe_scatter_inv` + `moe_gather_inv`) and the **multi-GEMM
rows** (`gemm_nt_q_multi` int8, `gemm_nt_multi` bf16) — the largest launch family
in the qwen4-35b-a3b decode graph. Ranked #2 and #3 in
[`research/RESEARCH_fusions.md`](../../research/RESEARCH_fusions.md); the slice is
the MoE/GEMM path of the per-step op chain in
[`research/RESEARCH_hotpath.md`](../../research/RESEARCH_hotpath.md).

Builds to `$RADIANCE_HOME/kernels/libr3dmoe.so`: four rows, all `ROW_DEV_NOTUNE`
(no tunables — the engine appends no tuned keys and every config is the row's
constant), all `R3DX_PRIO_ONLY` (50), declaring **ops no libr3d row names** — so
nothing here shadows a libr3d row and the hierarchy order between the two plugins
is free (alphabetical load puts `libr3dmoe.so` after `libr3d.so` regardless).

## Files

| File | Role |
|---|---|
| `r3dx.h`, `r3dx_plugin.h` | umbrella + plugin header: `R3DX_PRIO_ONLY`, the shim declarations |
| `r3dx_moe_scatter.hip` | vendored `r3d_moe_scatter.hip` + `r3dx_rad_moe_scatter_inv` (the exposed INV arm) |
| `r3dx_moe_gather.hip` | vendored `r3d_moe_gather.hip` + `r3dx_rad_moe_gather_inv` |
| `r3dx_gemm_i8a8_multi.hip` | `gemm_nt_q_multi`: slice-table multi over libr3d's i8a8 kernel body |
| `r3dx_gemm_nt_bf16_multi.hip` | vendored m16 skinny-GEMM unit (WMMA arm dropped) + composite `r3dx_rad_gemm_nt_multi` |
| `r3dx_rows.cpp` | the four rows + the twelve ABI exports (host C++, no ROCm) |
| `CMakeLists.txt` | dual-mode plugin build (`rad_add_plugin`, `^gfx11`) |
| `r3dx_smoke.cpp` | the GPU smoke below — **not** part of the plugin build |
| `r3d_args.h`, `r3d_common.h`, `r3d_codecs.h`, `r3d_launch.h`, `rad_row_macros.h` | vendored headers, verbatim from `source/libr3d/` + `source/kernelcommon/` (`source/` is a read-only reference clone; the slice includes nothing outside its own directory) |

## The rows — operand-level semantics

### 1. `moe_scatter_inv_i32` → op `moe_scatter_inv` (family `moe`)

The stable counting sort, **also writing every slot's row in the sort** (the
inverted index), so `moe_gather_inv` reads that table straight — no prepass, no
scan of the sort.

- **Params:** `M` (declared band), `n_expert` (1..512), `top_k`, `expert_base`
  (default 0), `protect` (optional comma list of local expert indices, strictly
  ascending, ≤ 8; protected experts sort before unprotected ones).
- **Operands** (`kRadSo_170`): 0 `expert_ids` [T] i32 (in) · 1 `sorted_tok`
  [≥T] i32 (out) · 2 `expert_offset` [n_expert+1] i32 (out) · 3 `expert_count`
  [n_expert] i32 (out) · 4 `inverse` [≥T] i32 (out — **this row's addition**).
- **Law:** `e = ids[i] − expert_base`; out of range (or unprotected-and-elsewhere)
  → dropped: `inverse[i] = −1`, and `sorted` rows past the live count are −1.
  Otherwise `sorted[off[e] + rank] = i` and `inverse[i] = off[e] + rank`, where
  `rank` counts earlier slots with the same expert — ties break by slot order, so
  the sort is deterministic and `off[n_expert] = T_live`.
- **Forms:** `T ≤ 1024` → **one launch** (`scatter_small_kernel`, 256 threads,
  ~15 KB LDS: histogram, LDS prefix scan, placement). Above → three launches
  (hist → scan → place) over scratch `n_tile × n_expert × 4` B; the hook
  `r3d_rad_moe_scatter_scratch` answers the declare-time query (0 for the small
  form).

### 2. `moe_gather_inv_bf16` → op `moe_gather_inv` (family `moe`)

The gather over that table, **with the shared-expert add and its gate folded into
the same launch**.

- **Params:** `M` (band), `n` (hidden width), `top_k` (≤ 64 — `kGatherSlots`, the
  LDS-cached slot table's cap), `dtype` = bf16, `act` ∈ {"none", "sigmoid"}.
- **Operands** (`kRadSo_165`): 0 `y_expert` [T, n] bf16 (in) · 1 `expert_w`
  [M, top_k] bf16 **or f32** (routing weights) · 2 `inverse` [T] i32 (in — the
  table row 1 wrote) · 3 `shared` [M, n] bf16 (optional) · 4 `shared_gate` [M]
  bf16 (optional, present with 3) · 5 `y` [M, n] bf16 (out, writable).
- **Law**, per (t, c): `g = Σ_j expert_w[t,j] · y_expert[inverse[t·top_k+j], c]`,
  j ascending in f32, dropped slots (inverse = −1) skipped; shared arm:
  `y = bf16(bf16(shared[t,c] · gate) + bf16(g))` with `gate = sigmoid(shared_gate[t])`
  when `act = sigmoid` — the kernel's two bf16 roundings, byte-identical to the
  unfused form (the smoke checks this bit for bit).
- **Launch:** one 256-thread block per token (`dim3(M, ceil(n/256))`); the slot
  table is cached in LDS per block. Refuses `T > M·top_k`, `T > n_expert`,
  `top_k > 64`.

### 3. `gemm_i8a8_multi_m16` → op `gemm_nt_q_multi` (family `gemm`)

Up to **five int8 linears at one M (≤ 16) and K in ONE launch**.

- **Params:** `M` (1..16), `K` (multiple of 128), `group` (= 128, a constraint —
  the kernel stages one 128 group), `dtype` ∈ {i8a8, i8a8h}, `N0..N4` (each a
  multiple of 16; `N_i ≤ 0` ends the list), `src0..src4` (0..2 — which activation
  the slice reads).
- **Operands** (`kRadSo_105`, 21 slots): per activation s ∈ {0,1,2}: `a_s` i8
  [M,K] at `2s`, `a_s_scale` f32 [M, K/128] at `2s+1`; per slice i: `b_i` i8
  [N_i,K] at `6+2i`, `b_i_scale` bf16 [N_i, K/128] at `7+2i`, `y_i` bf16 [M,N_i]
  at `16+i`. Slice i reads operand tuple `{2·src_i, 2·src_i+1, 6+2i, 7+2i, 16+i}`.
- **Law:** `y_i = a_{src_i} @ dequant(b_i)^T` with `gemm_nt_q_i8a8`'s group law,
  **bit for bit**: per 128-group, `sub = Σ a·b` (i8 dot2, i32), then
  `term = round_f32(round_f32(sub · a_scale) · b_scale)` — a `v_mul` and a `v_add`
  inside one asm block, never a fused multiply-add (`-ffp-contract=off` and the
  asm's own reach), groups accumulated ascending in f32.
- **Launch:** an `I8MSlices` table (per slice: 5 pointers + 5 pitches + N, plus the
  cumulative block-count table — 348 B of kernel-argument buffer, passed by value)
  and a 1-D grid of
  `Σ ceil(N_i/128)` blocks × 256 threads (8 waves × 16 columns). Each block finds
  its slice (`while (b ≥ end[s]) ++s`) and covers tile `b − end[s−1]` of it; waves
  past a slice's N re-read its last row and drop their stores. No scratch, no
  counters, no block barrier in the K loop (r4d's K-parallel rule).

### 4. `gemm_bf16_nt_multi` → op `gemm_nt_multi` (family `gemm`)

Up to **three bf16 `gemm_nt` at one M and K in one engine call**.

- **Params:** `M`, `K` (multiple of 16), `N0..N2` (`N_i ≤ 0` ends the list),
  `dtype` = bf16, `src0..src2` ∈ {0,1}.
- **Operands** (`kRadSo_286`, 8 slots): 0 `a0` [M,K] bf16 · `1+i` weight `b_i`
  [N_i,K] bf16 · `4+i` output `y_i` [M,N_i] bf16 · 7 `a1` (optional second
  activation); `src_i` picks `a0`/`a1`.
- **Law:** per slice, **the row a single `gemm_nt_bf16` would select for its N at
  this M** — so each slice's bytes are that gemm_nt's bytes:
  - rows ≤ 16 → the vendored m16 skinny kernel (split-K ladder `pick_sk`, f32
    partials reduced through scratch; the scratch hook answers
    `16·min(M,64)·maxN·4 + 1024` B, 0 when no split is possible);
  - rows > 64 with N ≥ 128 and K % 64 == 0 → libr3d's `gemm_nt_bf16_tiled` row;
  - otherwise → libr3d's `gemm_nt_bf16_m64` row.
  The last two are **weak symbols**: resolved from `libr3d.so` when it is in the
  global scope, `RAD_E_UNSUPPORTED` for that slice when not. The decode band
  (M ≤ 8, verify ≤ 16) never needs them.
- The rows this call carries come from the activation's shape, not the `M`
  parameter (the band's bound) — choosing on the bound would hand a decode step
  the tiled kernel.

## Launch + traffic impact (graph counts)

Graph-confirmed counts for this slice's family (task context; `RESEARCH_hotpath.md`
§2–4): `moe_gemm_q`×82 + `gated_had_quant_i8g`×82 + gather/scatter/router ×41×5 +
`gemm_nt_q` ~280 ≈ **730 launches/forward — the largest family**. The step issues
~1030–1340 launches at 2–3 µs each; dispatch is 15–25% of the step and the
engine-wide launch-fusion lever is worth ~0.5–1 ms (5–10%).

- **Inverse pair** (`RESEARCH_fusions.md` #2: "~160 gather/scatter launches → ~80,
  plus the shared-expert/gate launches folded away"): the graph issues
  `moe_scatter`×41 + `moe_gather`×41 plus the shared-add/gate ops. With the pair,
  the sort is paid **once** and the gather reads the table directly; the
  shared-expert add and its gate ride inside the gather's launch (operands 3/4).
  Honest arithmetic: ~80–160 launches removed ≈ **0.2–0.4 ms/step** at 2–3 µs —
  real but inside the 5–10% fusion budget, **not** a step-time lever on its own.
  Traffic: the inverse map removes the re-read/re-sort of the token→expert
  assignment, and each expert-output row is read once through the table.
- **Multi-GEMM** (#3: "`gemm_nt_q` ~280 launches + `moe_gemm_q` ×82 … gate+up …
  in **one** launch, amortizing the activation load and the decode"): gate+up
  pairing alone halves `moe_gemm_q` 82 → 41; the ~280-`gemm_nt_q` pool shrinks by
  however many linears the engine groups (up to 5 per launch, one activation
  plane — the first blocks' wavefronts leave it in L2 for the rest). **Caveat,
  stated honestly:** the rows sit *dormant* until the graph names these ops — the
  current plan issues singles (see open questions).
- **Neither touches the PCIe term** (55–70% of the step): expert byte counts are
  unchanged. These are dispatch + intermediate-traffic wins, consistent with the
  ranking rule that traffic-cutting fusions outrank pure launch-count wins.
- **Determinism:** scatter positions are `off[e] + rank` (stable, slot-ordered);
  the gather sums j ascending; the i8a8 group law is `quant_dot`'s bit for bit
  (smoke: 96/96 exact, 0 ulp).

## Port sources + RDNA3 adaptations

| Unit | Ported from | RDNA3 / gfx11 adaptations |
|---|---|---|
| `r3dx_moe_scatter.hip` | `source/libr3d/r3d_moe_scatter.hip` (verbatim) + the INV entry point `r3dx_rad_moe_scatter_inv = scatter_body(a, s, true)`; design from r4d's `r4d_rad_moe_scatter_inv` | **None new** — the device side already carried the INV arms (`scatter_small_place<NW,INV>`, `scatter_place_kernel<INV>`); libr3d's shim simply never exposed them. The vendored sort already carries the gfx1102 workaround (LDS prefix scan instead of the DPP row-shift, which miscompiles there) and wave32 constants (`kSortWave 32`). |
| `r3dx_moe_gather.hip` | `source/libr3d/r3d_moe_gather.hip` + a 67-line `r3dx_rad_moe_gather_inv` | Same story: the `Gk::bf16_inv` / `Gk::f32_inv` template arms (GIVEN mode) existed unexposed; the port adds the shim + dispatch, not new kernels. |
| `r3dx_gemm_i8a8_multi.hip` | `source/libr4d/r4d_gemm_i8a8.hip`'s `gemm_i8_kpar_multi_kernel` (slice-owns-blocks rule) re-implemented over libr3d's `gemm_i8a8_wmma_kernel<false,1,128>` body (`source/libr3d/r3d_gemm_i8a8.hip`) | The group law, LDS staging (pitch 33 — 33 mod 32 = 1, bank-free), the asm fold (v20/v21 clobbers) and the store are that kernel's body **verbatim**; only the slice indirection and the 1-D grid changed. r4d gives a block 16 columns and spreads waves across K; this keeps libr3d's N-split (a wave owns 16 columns, full-K loop) and adds only the slice table. `NT = false` (the dot2 path — the WMMA arm buys nothing over paired `v_dot2acc_f32_f16` on gfx11, `r3d_common.h`), `MT = 1` (the M ≤ 16 band), `SB = 128`. |
| `r3dx_gemm_nt_bf16_multi.hip` | `source/libr3d/r3d_gemm_dt16_nt_m16.hip` (the canonical 3-layer skinny-GEMM exemplar) + the composite `r3dx_rad_gemm_nt_multi` | **WMMA arm dropped** (same gfx11 rationale; `impl` pinned to 0, both `call_wmma` sites and the WMMA extern-C decls removed — one device unit fewer and two tunable-table entries never needed). The composite reuses the vendored m16 kernel for rows ≤ 16 and delegates above that to libr3d's tiled/m64 rows through weak symbols. |

Every row is `ROW_DEV_NOTUNE`: no tunables, no tuned-config table; `r3d_cfg_gemm`
is defined host-side in `r3dx_rows.cpp` returning the row's constants (wv 0, sk 0
→ `pick_sk`'s ladder, kb 0, nt 0, impl 0).

## Build + verification (exact commands, results)

Toolchain: hipcc 7.17.0 (AMD clang 24.0.0git), ROCm 7.x, cmake + ninja; device
`AMD Radeon RX 7900 XTX (gfx1100)`. The engine container has no compiler, so the
prefix is mirrored first:

```console
$ docker cp radiance:/opt/radiance /tmp/radiance_prefix
```

**1. Per-unit compile — every `.hip` against gfx1100, all exit 0:**

```console
$ cd kernels/moe
$ for u in r3dx_moe_scatter r3dx_moe_gather r3dx_gemm_i8a8_multi r3dx_gemm_nt_bf16_multi; do
    /opt/rocm/bin/hipcc --offload-arch=gfx1100 -std=c++17 -ffp-contract=off \
      -O2 -DNDEBUG -g0 -I. -I/tmp/radiance_prefix/include/radiance \
      -c $u.hip -o /tmp/r3dx_obj/$u.o || echo "FAIL $u"; done
```

**2. Host declaration TU — exit 0:**

```console
$ g++ -std=c++20 -fsyntax-only -I. -I/tmp/radiance_prefix/include/radiance r3dx_rows.cpp
```

**3. Full plugin build (the dual-mode `CMakeLists.txt`; also works in-tree when
`rad_add_plugin` is already defined) — `[6/6]`, links `libr3dmoe.so`:**

```console
$ cmake -S . -B /tmp/r3dx_build -G Ninja -DCMAKE_PREFIX_PATH=/tmp/radiance_prefix \
      -DRAD_GPU_TARGETS="gfx1100;gfx11-generic;gfx1151"
$ cmake --build /tmp/r3dx_build
# -> /tmp/r3dx_build/radiance_home/kernels/libr3dmoe.so
```

**4. Load + identity (ctypes dlopen of the built `.so`):**
`rad_plugin_abi_version() = 50` · `rad_plugin_abi_layout() = 0xf522516bd1b5d30b` ·
`rad_plugin_open() = 0` (KFD walk finds a gfx11 node) · `rad_plugin_uses_generic() = 0` ·
`rad_kernel_count() = 4` · `rad_kernel_schema_count() = 4` (all four ops resolve
against the installed canonical schema table — the plugin declares no schemas of
its own) · kind `RAD_PLUGIN_KERNEL`, name `libr3dmoe`, build target
`gfx1100 gfx11-generic gfx1151`. `nm -D` shows the twelve ABI exports, the five
`r3dx_*` shims, and the two weak `r3d_rad_gemm_nt_bf16_{m64,tiled}` references.

**5. GPU smoke (`r3dx_smoke.cpp`, CPU references for all three checks) — ALL PASS:**

```console
$ /opt/rocm/bin/hipcc --offload-arch=gfx1100 -std=c++17 -O2 -ffp-contract=off \
    -I. -I/tmp/radiance_prefix/include/radiance r3dx_smoke.cpp \
    -L/tmp/r3dx_build/radiance_home/kernels -lr3dx \
    -Wl,-rpath,/tmp/r3dx_build/radiance_home/kernels -o /tmp/r3dx_smoke
$ /tmp/r3dx_smoke
device: AMD Radeon RX 7900 XTX (gfx1100, 48 CUs)
[1] moe_scatter_inv + moe_gather_inv (M=2, n_expert=256, top_k=8, n=64)
  bf16-weight form: 128/128 exact, worst ulp 0
  f32-weight form:  128/128 exact, worst ulp 0
[2] gemm_nt_q_multi (M=2, K=256, group 128, N0=32 + N1=16 on one activation)
  group law: 96/96 exact, worst ulp 0
[3] gemm_nt_multi (M=2, K=32, N0=16 + N1=8 on one activation)
  bf16 dots: 48/48 exact, worst ulp 0
ALL PASS (0)
```

Check [1] additionally verifies `sorted_tok`/`expert_offset`/`expert_count`/
`inverse` against a CPU stable count sort — including the dropped out-of-range
id (`inverse = −1`) — and the gather's shared arm with the kernel's two bf16
roundings, in both routing-weight dtypes. Check [2] runs two slices over one
activation (the multi form's actual claim) and compares the i8a8 group law bit
for bit. Check [3] exercises the split-K path (sk = 4 at K = 32) through the
scratch hook. Note the smoke passes **device** buffers: this ROCm stack faults
("page not present") on a bare host pointer handed to a kernel.

## Open questions for integration

1. **Weak symbols.** `r3d_rad_gemm_nt_bf16_m64/_tiled` resolve only if
   `libr3d.so`'s symbols are in the global scope at load. The decode band never
   needs them (rows ≤ 16 run the vendored m16 kernel); worth one check under the
   engine's dlopen flags before trusting the rows > 64 path.
2. **Graph binding.** The current `/graph` plan issues the singles
   (`moe_scatter`, `moe_gather`, `gemm_nt_q` ×~280). These rows go live when the
   engine's fusion/binding pass — or a `kernels.rkb` entry — names
   `moe_scatter_inv`, `moe_gather_inv`, `gemm_nt_q_multi`, `gemm_nt_multi`.
   Nothing is shadowed, so activating them is additive.
3. **kbench replay.** `tests/oot_plugins.sh` / `rad-kbench` fixture replay has
   not been run against these rows (the smoke is a CPU-reference check outside
   the engine); the oot harness is what proves out-of-tree == in-tree when the
   winners merge into libr3d proper.
4. **gfx1102.** The vendored sort's LDS prefix scan is the DPP-miscompile
   workaround, so the family build (`gfx11-generic`) should be safe there —
   untested on a real 1102 card.
5. **`i8a8h` at group 256.** The row accepts the dtype but constrains
   `group = 128` (the 256 arm has no slice-table form here); such a call falls
   through to the single-op rows.