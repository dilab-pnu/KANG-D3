#!/bin/bash
# Build the standalone library libkangd3.so (for Python: python/kangd3). Quick (one file).
#   bash contrib/slurm/build/build-lib.sh ARCH        e.g. sm89
# The library is copied into python/kangd3/; use it with  PYTHONPATH=$repo/python
set -eo pipefail
arch=${1:?usage: build-lib.sh ARCH (e.g. sm89)}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
source "${KANGD3_SITE:-$here/../site.sh}"
kangd3_load_env "$KANGD3_CONDA_MLIAP"         # recent CMake
export CUDA_HOME="$KANGD3_CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
build="$repo/build-lib-$arch"
cmake -S "$repo/lib" -B "$build" -DCMAKE_CUDA_ARCHITECTURES="${arch#sm}" \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$KANGD3_HOST_CXX" \
  -DCMAKE_CXX_COMPILER="$KANGD3_HOST_CXX"
cmake --build "$build" --parallel "${JOBS:-8}"
ls -l "$repo/python/kangd3/libkangd3.so"
echo "Built: $repo/python/kangd3/libkangd3.so  (PYTHONPATH=$repo/python python3 -c 'import kangd3')"
