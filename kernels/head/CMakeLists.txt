# kernels/head/CMakeLists.txt -- libr3ahead: the RDNA3 w2a8 vocabulary-head slice.
#
# Dual mode, exactly as kernels/moe and kernels/libr3dx: inside the engine tree (rad_add_plugin
# already defined) or standalone against an installed prefix (find_package(radiance)). The
# gfx11 narrowing keeps the plugin from being built into a non-RDNA3 RAD_GPU_TARGETS build.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libr3ahead LANGUAGES CXX)
  find_package(radiance REQUIRED)
  if(RAD_HIP_FOUND)
    enable_language(HIP)
  endif()
  rad_plugin_defaults()
endif()

rad_plugin_gpu_targets(R3DH_GPU_TARGETS "^gfx11")
if(NOT R3DH_GPU_TARGETS)
  message(STATUS "libr3ahead: RDNA3 (gfx11) only, and this build targets ${RAD_GPU_TARGETS}"
                 " -- not built")
  return()
endif()

# r3dh_rows.cpp + r3dh_layout.cpp are pure host C++; rdh_gemv_w2a8.hip is the kernel.
# INCLUDES adds source/kernelcommon so r3dh_layout.cpp can instantiate rad_gpu_layout.h and
# rad_gpu_enc.h from the source tree -- the same authority libhalo's row uses, which is what
# makes the two arms' stored bytes identical by construction.
rad_add_plugin(libr3ahead kernels
  SOURCES     r3dh_rows.cpp r3dh_layout.cpp
  HIP_SOURCES rdh_gemv_w2a8.hip
  GPU_TARGETS ${R3DH_GPU_TARGETS}
  INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../../source/kernelcommon)

string(REPLACE ";" " " R3DH_BUILD_TARGET "${R3DH_GPU_TARGETS}")
target_compile_definitions(libr3ahead PRIVATE R3DH_BUILD_TARGET="${R3DH_BUILD_TARGET}")
# f32 fmaf chains must not contract into FMAs the host reference does not have: the bit-identity
# check against the WMMA arm and the host reference depend on the rounding being explicit.
target_compile_options(libr3ahead PRIVATE -ffp-contract=off)
set_target_properties(libr3ahead PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)

# The measurement harness: the head's byte budget (N = 248320, ~143 MB per launch) exceeds
# rad-kbench's default case budget in every prior run, so the GEMV-vs-tile comparison is
# measured here instead -- both arms dlopen'd, identical weight bytes, one process, one stream.
option(R3DH_SMOKE "Build rdh_head_smoke" ON)
if(R3DH_SMOKE AND RAD_HIP_FOUND)
  add_executable(rdh_head_smoke rdh_head_smoke.cpp)
  target_include_directories(rdh_head_smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(rdh_head_smoke PRIVATE radiance::abi ${CMAKE_DL_LIBS} ${RAD_HIP_RUNTIME})
  target_compile_options(rdh_head_smoke PRIVATE -ffp-contract=off)
  # The host reference replays M x N x K inner iterations (4.6e9 at the head's M = 9); rows and
  # vocab are independent, so it runs parallel-over-collapse(2). Not a correctness input: every
  # element is computed by the same scalar body either way.
  find_package(OpenMP QUIET)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(rdh_head_smoke PRIVATE OpenMP::OpenMP_CXX)
  else()
    message(STATUS "libr3ahead: no OpenMP -- rdh_head_smoke's host reference runs single-threaded")
  endif()
  set_target_properties(rdh_head_smoke PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
endif()
