#!/bin/sh
# build.sh -- kernels/head (libr3ahead): configure + build the .so, run the measurement
# harness, optionally deploy to the container. Pattern: kernels/libr3dx/build.sh (the moe
# slice has none of its own).
#
#   bash kernels/head/build.sh              # build + smoke
#   SMOKE=0 bash kernels/head/build.sh      # build only
#   DEPLOY=1 bash kernels/head/build.sh     # build + smoke + docker cp + restart + health wait
#
# Env: PREFIX (default /tmp/radiance-prefix), BUILD_DIR (default <repo>/build/head),
#      GPU_TARGETS (gfx1100), CONTAINER (radiance), SMOKE, DEPLOY.
# The container is busybox with no compiler -- everything builds on the host against the
# installed prefix; the loader is startup-only, so deploy = docker cp + docker restart.
set -eu
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PREFIX=${PREFIX:-/tmp/radiance-prefix}
BUILD=${BUILD_DIR:-$REPO/build/head}
GPU_TARGETS=${GPU_TARGETS:-gfx1100}
SMOKE=${SMOKE:-1}
DEPLOY=${DEPLOY:-0}
CONTAINER=${CONTAINER:-radiance}

cmake -S "$REPO/kernels/head" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_PREFIX_PATH="$PREFIX" \
  -DRAD_GPU_TARGETS="$GPU_TARGETS"
cmake --build "$BUILD"

SO="$BUILD/radiance_home/kernels/libr3ahead.so"
echo "== libr3ahead: $SO ($(stat -c %s "$SO") bytes)"

if [ "$SMOKE" = 1 ]; then
  "$BUILD/bin/rdh_head_smoke" "$SO" "$PREFIX/share/radiance/kernels/libr3d.so"
fi

if [ "$DEPLOY" = 1 ]; then
  docker cp "$SO" "$CONTAINER:/opt/radiance/share/radiance/kernels/libr3ahead.so"
  docker restart "$CONTAINER" >/dev/null
  i=0
  until curl -sf http://127.0.0.1:8080/stats >/dev/null 2>&1; do
    i=$((i + 1))
    if [ "$i" -gt 90 ]; then echo "engine not healthy after 90 polls"; exit 1; fi
    sleep 1
  done
  echo "== deployed to $CONTAINER + engine healthy (poll $i)"
fi
