# kernels/moe/CMakeLists.txt -- libr3dmoe: the RDNA3 MoE inverted-index and multi-GEMM slice.
#
# Dual-mode, in the shape of research/RESEARCH_plugin_abi.md's standalone skeleton:
#   - standalone (host has hipcc):
#       cmake -S kernels/moe -B build/moe -DCMAKE_PREFIX_PATH=/tmp/radiance_prefix \
#             -DRAD_GPU_TARGETS="gfx1100;gfx11-generic;gfx1151"
#   - inside the engine tree: add_subdirectory(kernels/moe) after find_package(radiance);
#     rad_add_plugin is already a command and the guard below is skipped.
#
# rad_add_plugin compiles each HIP_SOURCES entry to its own -cuid'd object, links radiance::abi,
# and outputs libr3dmoe.so to ${RAD_PLUGIN_OUT}/kernels (installed to
# ${RAD_PLUGIN_INSTALL_HOME}/kernels unless RAD_PLUGIN_INSTALL=OFF). The engine dlopens it from
# there beside libr3d; this plugin declares no row libr3d also declares, so hierarchy order is
# free. rad_hipify adds -ffp-contract=off and the per-config flags; the definitions below are the
# plugin's own.
if(NOT COMMAND rad_add_plugin)                     # not inside the engine tree
  cmake_minimum_required(VERSION 3.21)
  project(libr3dmoe LANGUAGES CXX)
  find_package(radiance REQUIRED)                  # the host has hipcc; the container does not
  if(RAD_HIP_FOUND)
    enable_language(HIP)
  endif()
  rad_plugin_defaults()                            # C++20 + RelWithDebInfo
endif()

rad_plugin_gpu_targets(R3DX_GPU_TARGETS "^gfx11")  # narrows RAD_GPU_TARGETS to the gfx11 family
if(NOT R3DX_GPU_TARGETS)
  message(STATUS "libr3dmoe: RDNA3 (gfx11) only, and this build targets ${RAD_GPU_TARGETS} -- not built")
  return()
endif()

set(R3DX_HIP_UNITS
  r3dx_moe_scatter.hip          # moe_scatter_inv: the stable counting sort + the inverse table
  r3dx_moe_gather.hip           # moe_gather_inv: the gather over that table, shared arm included
  r3dx_gemm_i8a8_multi.hip      # gemm_nt_q_multi: up to five int8 linears in ONE launch
  r3dx_gemm_nt_bf16_multi.hip   # gemm_nt_multi: up to three bf16 gemm_nt, one engine call
)

rad_add_plugin(libr3dmoe kernels
  SOURCES    r3dx_rows.cpp                      # pure host C++: rows, schemas, exports
  HIP_SOURCES ${R3DX_HIP_UNITS}
  GPU_TARGETS ${R3DX_GPU_TARGETS}
  INCLUDES   ${CMAKE_CURRENT_SOURCE_DIR})

string(REPLACE ";" " " R3DX_BUILD_TARGET "${R3DX_GPU_TARGETS}")
target_compile_definitions(libr3dmoe PRIVATE R3DX_BUILD_TARGET="${R3DX_BUILD_TARGET}")
target_compile_options(libr3dmoe PRIVATE -ffp-contract=off)
set_target_properties(libr3dmoe PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
