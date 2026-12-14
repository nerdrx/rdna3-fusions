# kernels/hc/CMakeLists.txt -- the RDNA3 (gfx1100) hyper-connection fusion plugin.
#
# Dual mode, the same idiom source/libr3d/CMakeLists.txt and kernels/libr3dx/CMakeLists.txt
# use:
#   standalone:  cmake -S kernels/hc -B build -G Ninja \
#                    -DCMAKE_PREFIX_PATH=/tmp/radiance-prefix -DRAD_GPU_TARGETS=gfx1100
#   in-tree:     radiance's top level add_subdirectory()s this; rad_add_plugin is already
#                defined and this file skips the bootstrap.
#
# The .so lands in ${RAD_PLUGIN_OUT}/kernels/librhc.so: standalone that is
# build/librhc/radiance_home/kernels/librhc.so (a working home rad-kbench --home can point at),
# in-tree it is the engine's own plugin directory. `cmake --install` puts it beside the
# engine's other kernel libraries, and build.sh runs the whole flow.

if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(librhc LANGUAGES CXX HIP)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()          # C++20 host, RelWithDebInfo default
endif()

# RDNA3 only. NOTE: radiance-config's default RAD_GPU_TARGETS is
# "gfx1201;gfx12-generic;gfx11-generic;gfx1151" -- gfx1100 is NOT in it, so the configure
# MUST pass -DRAD_GPU_TARGETS=gfx1100 (build.sh does). An empty filter skips the plugin
# instead of failing the build (RadAddPlugin.cmake's contract): a gfx12-only machine builds
# everything else and not this, with a message rather than an error.
rad_plugin_gpu_targets(HCH_GPU_TARGETS "^gfx11")
if(NOT HCH_GPU_TARGETS)
  message(STATUS "librhc: RDNA3 (gfx11) plugin, this build targets ${RAD_GPU_TARGETS} -- not built")
  return()
endif()

# One entry per .hip unit (a plain path, or "path|extra flags" as libr3d's R3D_UNITS allow).
# The row that names each unit's shim lives in hch_rows.cpp; add the unit HERE and the
# prototype to hch.h. See docs/BUILD_ENV.md.
set(HCH_HIP_SOURCES
  hch_mhc.hip
  hch_ihc_bf16.hip
  hch_stretch.hip)

rad_add_plugin(librhc kernels
  SOURCES     hch_rows.cpp hch_fuse.cpp
  HIP_SOURCES ${HCH_HIP_SOURCES}
  GPU_TARGETS ${HCH_GPU_TARGETS}
  INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR})

# rad_plugin_info's build_target is this build's own target list, spelled as the device reports
# its arch, because the loader warns when a plugin claims a card the list does not cover
# (core/plugin/loader.cpp, target_covers). The fallback in hch_rows.cpp is the whole family.
string(REPLACE ";" " " HCH_BUILD_TARGET "${HCH_GPU_TARGETS}")
target_compile_definitions(librhc PRIVATE HCH_BUILD_TARGET="${HCH_BUILD_TARGET}")

# C++17, the standard all radiance plugins build device code with.
set_target_properties(librhc PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)

# No selftest target: unlike kernels/libr3dx (which ships r3dx_selftest.cpp) this slice has no
# selftest unit yet -- the acceptance gate is hipcc -fsyntax-only per .hip plus the full
# rad_add_plugin build (README.md, "Compile status"). A selftest would dlopen the .so,
# cross-check the row table and bit-check the two collapse/norm bodies against a host mirror;
# that is the natural next step once the card is available to run it.
