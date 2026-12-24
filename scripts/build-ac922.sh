#!/usr/bin/env bash
# Build strata-dsv41 for IBM AC922 / POWER9 + Tesla V100 (sm_70), CUDA 12.4.
# Usage: CUDA_HOME=/usr/local/cuda-12.4 scripts/build-ac922.sh /path/to/strata
set -euo pipefail

ROOT="${1:-.}"
SRC="$ROOT/engine/src/dsv41"
BUILD="${BUILD_DIR:-$ROOT/build-dsv41}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"
JOBS="${JOBS:-$(nproc)}"

export PATH="$CUDA_HOME/bin:$PATH"
if [ ! -x "$CUDA_HOME/bin/nvcc" ]; then
  echo "nvcc not found at $CUDA_HOME/bin/nvcc (set CUDA_HOME)" >&2
  exit 1
fi

cmake -S "$SRC" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc"

cmake --build "$BUILD" -j "$JOBS" --target strata-dsv41

echo
echo "Built: $BUILD/strata-dsv41"
echo "Note: on POWER9 the modified CMakeLists.txt adds -mcpu=power9 -maltivec -mvsx to"
echo "      strata_quant and strata_dsv41_host; without that the VSX branches compile out."
