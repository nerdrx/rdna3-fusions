#!/bin/sh
# build.sh -- libr3dx's exact build commands, from configure to .so (and optionally the kbench
# run). The commands this script runs are the ones docs/BUILD_REPORT.md documents.
#
# Usage:
#   ./build.sh                  configure + build for gfx1100; print the .so path
#   SELFTEST=1 ./build.sh        also build bin/r3dx_selftest AND run it against the .so
#   KBENCH=1   ./build.sh        also docker cp the .so + fixtures into the 'radiance' container
#                               and run rad-kbench with libr3dx ranked ahead of libref
#   GPU_TARGETS="gfx1100;gfx11-generic" ./build.sh    widen the target list
#   PREFIX=/tmp/radiance-prefix BUILD_DIR=$PWD/build/libr3dx ./build.sh   move the locations
#
# Environment (host, NOT the container -- the container has no compiler):
#   hipcc 7.17 (AMD clang 24) at /opt/rocm/bin/hipcc, cmake >= 3.21, ninja.
#   The radiance prefix (engine headers + cmake package, no compiler):
#       docker cp radiance:/opt/radiance /tmp/radiance-prefix
#   The live engine shares the XTX with any benchmark -- expect contention, note it.
set -eu

REPO=$(cd "$(dirname "$0")/../.." && pwd)
PREFIX=${PREFIX:-/tmp/radiance-prefix}
BUILD=${BUILD_DIR:-$REPO/build/libr3dx}
GPU_TARGETS=${GPU_TARGETS:-gfx1100}
SELFTEST=${SELFTEST:-0}
KBENCH=${KBENCH:-0}

if [ ! -f "$PREFIX/lib/cmake/radiance/radiance-config.cmake" ]; then
    echo "build.sh: no radiance prefix at $PREFIX." >&2
    echo "          docker cp radiance:/opt/radiance $PREFIX   (or set PREFIX=...)" >&2
    exit 1
fi
if ! command -v hipcc >/dev/null 2>&1 && [ ! -x /opt/rocm/bin/hipcc ]; then
    echo "build.sh: hipcc not found (need /opt/rocm/bin on PATH)" >&2
    exit 1
fi

EXTRA=""
if [ "$SELFTEST" = 1 ]; then EXTRA="$EXTRA -DR3DX_SELFTEST=ON"; fi

# ---- configure + build (the rad_add_plugin flow; docs/BUILD_REPORT.md lists the gotchas) ----
cmake -S "$REPO/kernels/libr3dx" -B "$BUILD" -G Ninja \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DCMAKE_PREFIX_PATH="$PREFIX" \
      -DRAD_GPU_TARGETS="$GPU_TARGETS" \
      $EXTRA
cmake --build "$BUILD"

SO="$BUILD/radiance_home/kernels/libr3dx.so"
if [ ! -f "$SO" ]; then
    echo "build.sh: $SO was not produced -- did rad_plugin_gpu_targets filter everything out?" >&2
    exit 1
fi
echo "built: $SO"
if [ "$SELFTEST" = 1 ] && [ -x "$BUILD/bin/r3dx_selftest" ]; then
    echo "--- selftest: r3dx_selftest $SO ---"
    "$BUILD/bin/r3dx_selftest" "$SO"
fi

# ---- optional: the kbench run inside the engine's container ----
if [ "$KBENCH" = 1 ]; then
    command -v docker >/dev/null 2>&1 || { echo "build.sh: KBENCH=1 needs docker" >&2; exit 1; }
    docker exec radiance sh -c 'mkdir -p /tmp/r3dx'   # the image is busybox: applets need a shell
    docker cp "$SO" radiance:/tmp/r3dx/libr3dx.so
    docker cp "$REPO/source/data/kernels.rkb"     radiance:/tmp/r3dx/kernels.rkb
    docker cp "$REPO/source/data/kernels_moe.rkb" radiance:/tmp/r3dx/kernels_moe.rkb
    # libr3dx ranked FIRST: its rmsnorm row shadows libgeneric's and libref's oracle row for
    # every dtype=bf16 band, which is the point of the skeleton. (File-name order alone would
    # rank libr3d ahead: 'libr3d.so' < 'libr3dx.so' -- hence the explicit --kernels.)
    docker exec radiance /opt/radiance/bin/rad-kbench \
        --home /opt/radiance/share/radiance \
        --kernels /tmp/r3dx/libr3dx.so:libref \
        --fixture /tmp/r3dx/kernels.rkb \
        --fixture /tmp/r3dx/kernels_moe.rkb
fi