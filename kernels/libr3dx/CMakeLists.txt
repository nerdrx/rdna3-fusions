# kernels/libr3dx/CMakeLists.txt -- the RDNA3 (gfx1100) drop-in fusion plugin.
#
# Dual mode, the same idiom source/libr3d/CMakeLists.txt uses:
#   standalone:  cmake -S kernels/libr3dx -B build -G Ninja \
#                    -DCMAKE_PREFIX_PATH=/tmp/radiance-prefix -DRAD_GPU_TARGETS=gfx1100
#   in-tree:     radiance's top level add_subdirectory()s this; rad_add_plugin is already
#                defined and this file skips the bootstrap.
#
# The .so lands in ${RAD_PLUGIN_OUT}/kernels/libr3dx.so: standalone that is
# build/radiance_home/kernels/libr3dx.so (a working home rad-kbench --home can point at),
# in-tree it is the engine's own plugin directory. `cmake --install` puts it beside the
# engine's other kernel libraries, and build.sh runs the whole flow.

if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libr3dx LANGUAGES CXX HIP)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()          # C++20 host, RelWithDebInfo default
endif()

# RDNA3 only. NOTE: radiance-config's default RAD_GPU_TARGETS is
# "gfx1201;gfx12-generic;gfx11-generic;gfx1151" -- gfx1100 is NOT in it, so the configure
# MUST pass -DRAD_GPU_TARGETS=gfx1100 (build.sh does). An empty filter skips the plugin
# instead of failing the build (RadAddPlugin.cmake's contract): a gfx12-only machine builds
# everything else and not this, with a message rather than an error.
rad_plugin_gpu_targets(R3DX_GPU_TARGETS "^gfx11")
if(NOT R3DX_GPU_TARGETS)
  message(STATUS "libr3dx: RDNA3 (gfx11) plugin, this build targets ${RAD_GPU_TARGETS} -- not built")
  return()
endif()

# Siblings: one entry per .hip unit (a plain path, or "path|extra flags" as libr3d's R3D_UNITS
# allow). The row that names the unit's shim lives in r3dx_rows.cpp; add the unit HERE and the
# prototype to r3dx.h. See docs/BUILD_REPORT.md, "How a sibling slots a kernel in".
set(R3DX_HIP_SOURCES
  r3dx_rmsnorm.hip)

rad_add_plugin(libr3dx kernels
  SOURCES     r3dx_rows.cpp
  HIP_SOURCES ${R3DX_HIP_SOURCES}
  GPU_TARGETS ${R3DX_GPU_TARGETS}
  INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR})

# rad_plugin_info's build_target is this build's own target list, spelled as the device reports
# its arch, because the loader warns when a plugin claims a card the list does not cover
# (core/plugin/loader.cpp, target_covers). The fallback in r3dx_rows.cpp is the whole family.
string(REPLACE ";" " " R3DX_BUILD_TARGET "${R3DX_GPU_TARGETS}")
target_compile_definitions(libr3dx PRIVATE R3DX_BUILD_TARGET="${R3DX_BUILD_TARGET}")

# C++17, the standard all radiance plugins build device code with.
set_target_properties(libr3dx PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)

# Optional selftest (off by default; build.sh's SELFTEST=1 turns it on):
#   bin/r3dx_selftest <path>/libr3dx.so [--case <row>]
# Dlopens the built .so, cross-checks the row table, bit-checks the codecs against rad_plugin.h,
# and launches every real row on the card. Same shape as libr3d's r3d_selftest target.
option(R3DX_SELFTEST "Build r3dx_selftest" OFF)
if(R3DX_SELFTEST)
  add_executable(r3dx_selftest ${CMAKE_CURRENT_SOURCE_DIR}/r3dx_selftest.cpp)
  target_link_libraries(r3dx_selftest PRIVATE radiance::abi ${CMAKE_DL_LIBS} ${RAD_HIP_RUNTIME})
  target_include_directories(r3dx_selftest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  # The by-value checks mirror libref's arithmetic on the host and compare bit for bit, so the
  # mirrors must round where libref rounds: no fused multiply-add from this compiler either.
  target_compile_options(r3dx_selftest PRIVATE -ffp-contract=off)
  # The device phase needs the HIP runtime, which this build has.
  target_compile_definitions(r3dx_selftest PRIVATE RAD_HAVE_HIP)
  set_target_properties(r3dx_selftest PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  install(TARGETS r3dx_selftest RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()