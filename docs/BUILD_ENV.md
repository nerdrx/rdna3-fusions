# Build environment (verified 2026-12-14)

## Host (where kernels get compiled)
- `hipcc` 7.17.0 (AMD clang 24.0.0git) at /opt/rocm/bin/hipcc — ROCm 7.x
- `cmake`, `ninja`, `rocminfo` present
- Target: gfx1100 (RX 7900 XTX). libr3d family pattern: `^gfx11`
- Container `radiance` has NO compiler — build out-of-tree on host, ship the .so.

## Source tree (cloned at ../source, gitignored)
- `libr3d/` — 58 .hip files. CMakeLists comment (the confession):
  "they decode every quantised weight in software: the lane map, not a missing
  instruction, is the reason." FP8/INT8 GEMM rows already exist here
  (r3d_gemm_fp8a8_*.hip, r3d_gemm_i8a8.hip, r3d_gemm_mxfp4a8.hip) — the
  precision kernels are present; the FUSIONS are what's missing.
- `libr4d/` — 104 .hip files, 178 op families. Port-from sources for the
  mhc/ihc fusions: r4d_ar_mhc_pcn.hip, r4d_ihc_bf16.hip, r4d_ihc.h,
  r4d_ar_ln_had_quant_i8.hip.
- `libhalo/` — 83 .hip files (RDNA3.5 WMMA lib that libr3d was ported from).
- `abi/` — rad_abi.h, rad_abi_layout.h, rad_op_schemas.h, rad_builder.h, ...
  (what plugins compile against; stable C ABI).
- `cmake/RadAddPlugin.cmake` — rad_add_plugin(); standalone build:
  `cmake -S libr3d -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`
- `data/kernels.rkb`, `data/kernels_moe.rkb` — rad-kbench fixtures for
  correctness verification against libref.

## Build strategy for new fused kernels
Option A (preferred if it works): extend a COPY of libr3d in-tree style —
add r3d_<fusion>.hip, register in its schema table, build the whole lib.
Option B: ship a NEW small .so plugin (libr3dx?) exporting only the new fused
ops; loads alphabetically after libr3d so it can shadow/extend rows.
The ABI research brief decides which (depends on whether schema rows can be
added from a second plugin — PLUGIN.md §13/§14 + load-order rules).

## Verification
rad-kbench --fixture data/kernels.rkb --model <container.rad> --bench --report out.md
(correctness vs libref, hipEventElapsedTime timing, 64KiB red-zone OOB guards)