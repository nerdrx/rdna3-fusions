#!/bin/sh
# build.sh -- the hc slice's exact build commands, from configure to .so (and optionally the
# kbench run). Mirrors kernels/libr3dx/build.sh; the commands this script runs are the ones
# docs/BUILD_ENV.md documents.
#
# Usage:
#   ./build.sh                  configure + build for gfx1100; print the .so path
#   KBENCH=1   ./build.sh        also docker cp the .so + fixtures into the 'radiance' container
#                               and run rad-kbench with librhc ranked ahead of libref
#   GPU_TARGETS="gfx1100;gfx11-generic" ./build.sh    widen the target list
#   PREFIX=/tmp/radiance-prefix BUILD_DIR=$PWD/build/librhc ./build.sh   move the locations
#
# Environment (host, NOT the container -- the container has no compiler):
#   hipcc 7.17 (AMD clang 24) at /opt/rocm/bin/hipcc, cmake >= 3.21, ninja.
#   The radiance prefix (engine headers + cmake package, no compiler):
#       docker cp radiance:/opt/radiance /tmp/radiance-prefix
#   The live engine shares the XTX with any benchmark -- expect contention, note it.
set -eu

REPO=$(cd "$(dirname "$0")/../.." && pwd)
PREFIX=${PREFIX:-/tmp/radiance-prefix}
BUILD=${BUILD_DIR:-$REPO/build/librhc}
GPU_TARGETS=${GPU_TARGETS:-gfx1100}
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

# ---- configure + build (the rad_add_plugin flow; docs/BUILD_ENV.md lists the gotchas) ----
cmake -S "$REPO/kernels/hc" -B "$BUILD" -G Ninja \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DCMAKE_PREFIX_PATH="$PREFIX" \
      -DRAD_GPU_TARGETS="$GPU_TARGETS"
cmake --build "$BUILD"

SO="$BUILD/radiance_home/kernels/librhc.so"
if [ ! -f "$SO" ]; then
    echo "build.sh: $SO was not produced -- did rad_plugin_gpu_targets filter everything out?" >&2
    exit 1
fi
echo "built: $SO"

# ---- optional: the kbench run inside the engine's container ----
if [ "$KBENCH" = 1 ]; then
    command -v docker >/dev/null 2>&1 || { echo "build.sh: KBENCH=1 needs docker" >&2; exit 1; }
    # The container is busybox-based: `mkdir`/`ls` are applets that only resolve inside `sh`,
    # so every docker exec here goes through `sh -c` (a direct exec of mkdir fails with
    # "executable file not found in $PATH").
    # --kernels names libraries by NAME, resolved against $RADIANCE_HOME/kernels -- a bare path
    # under /tmp warns "no kernel library in .../kernels, so nothing loads in its place" and the
    # run silently tests libref alone. Hence: docker cp the .so INTO the home's kernels
    # directory, then name it. (The container's fs, not a volume: this adds a file to the
    # running engine's home for the benchmark and nowhere else.)
    docker exec radiance sh -c 'mkdir -p /tmp/rhc'
    docker cp "$SO" radiance:/opt/radiance/share/radiance/kernels/librhc.so
    docker cp "$REPO/source/data/kernels.rkb"     radiance:/tmp/rhc/kernels.rkb
    docker cp "$REPO/source/data/kernels_moe.rkb" radiance:/tmp/rhc/kernels_moe.rkb
    # librhc ranked FIRST: its nine rows shadow libgeneric's rmsnorm/junction fallback and
    # libref's oracle row on the hyper-connection path, which is the point of the slice.
    # (File-name order alone would rank libr3d ahead: 'libr3d.so' < 'librhc.so' -- hence the
    # explicit --kernels.)
    docker exec radiance sh -c '/opt/radiance/bin/rad-kbench \
        --home /opt/radiance/share/radiance \
        --kernels librhc:libref \
        --fixture /tmp/rhc/kernels.rkb \
        --fixture /tmp/rhc/kernels_moe.rkb' 2>&1 | tail -40
fi
