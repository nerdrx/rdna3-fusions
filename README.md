# rdna3-fusions

**Drop-in fused HIP kernels that close the RDNA3 ↔ RDNA4 kernel-library gap for Radiance.**

Radiance's RDNA4 kernel library (`libr4d`) ships **178 op families**; the RDNA3 library
(`libr3d`, the only device lib on gfx110x) ships **69** — and per `docs/KERNELS.md`, libr3d is
*"libhalo's [RDNA3.5 WMMA lib], ported."* That port is thinner: **116 op families exist for RDNA4
but not RDNA3**, and they are not exotic extras — they are single-launch *fusions* written for
exactly the hyper-connection / gated-residual MoE model class (qwen4, GLM, Flash-Next, …).

The result: a **weaker RDNA4 card outruns a 7900 XTX** on these models — not because of silicon
(bandwidth, CUs, TFLOPS) but because **kernel-library depth per architecture** differs. The fused
ops *are* issued on RDNA3, just at RDNA3-grade fusion depth (more launches, less fusion) where
RDNA4 fuses harder.

## The model

`qwen4-35b-a3b-uncensored-iq4r-v4` — 35B MoE (256 routed experts, top-8, 3B active), 40 layers,
hidden 2048, expert width 512. Hybrid **Gated DeltaNet (linear) + gated attention** with a
**4-stream gated residual / hyper-connection (hc=4)** design, a QSA sparse-attention indexer, a PLE
n-gram table, and an MTP draft head. Served by the `qwen4exp_fp8` architecture plugin. IQ4R =
4-bit trellis/UTN weights. Measured decode: **~311 tok/s** sustained.

## Goal

Port the highest-value RDNA4-only fusions to RDNA3 as **drop-in `.so` kernel plugins** that
Radiance loads on gfx1100 without rebuilding the engine (stable C ABI, `docs/PLUGIN.md`). Later,
merge the winners into `libr3d` proper.

## Layout

```
rdna3-fusions/
  research/          # the 3 research briefs (fusion ranking, hot-path trace, ABI recipe)
  kernels/           # the new fused HIP kernels + plugin scaffold (one dir per kernel family)
  abi/               # notes on the radiance C ABI a kernel plugin must export
  docs/              # design notes, benchmark reports
  source/            # upstream radiance clone (gitignored; reference for headers + block defs)
```

## Status

- [ ] Research trio: fusion ranking, hot-path trace, ABI recipe
- [ ] Coding trio: write + verify the top-ranked fused kernels
- [ ] `rad-kbench` correctness + bench report against the model container
- [ ] Drop-in `.so` that Radiance loads on gfx1100

## Hardware

AMD RX 7900 XTX (gfx1100, RDNA3), ~960 GB/s VRAM, 24 GiB. Radiance 2.9.0, container
`stilldeadcode/radiance:latest`. Decode is largely memory/PCIe-bound (expert tiering), not
compute-bound — so fusions that cut **launch count and memory traffic** beat fusions that only add
matrix-core ops.

## References

- Upstream: https://codeberg.org/StillDeadcode/radiance
- `docs/PLUGIN.md` (kernel-library ABI), `docs/KERNELS.md` (lib table + rad-kbench), `docs/OPS.md`
  (op schema contract), `docs/TOOLS.md` (rad-kbench flags), `docs/QWEN4-35B.md` (the model).