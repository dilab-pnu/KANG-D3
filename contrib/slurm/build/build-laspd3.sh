#!/bin/bash
# Fetch and build LASP-D3 (https://github.com/LipidL/LASP-D3, MIT License; Luo, Shang, Liu,
# J. Chem. Theory Comput. 22, 4149 (2026)) as a shared library for the Python comparison
# (contrib/bench_v010/suite_b_python_2body.py, implementation "lasp_d3").
#   bash contrib/slurm/build/build-laspd3.sh ARCH        e.g. sm89
# Only the three CUDA sources of the library are compiled (no Fortran/C++ example programs).
# Result: $KANGD3_LMP_BASE/external/LASP-D3/libd3.so  -> export LASPD3_LIB=<that path>
set -eo pipefail
arch=${1:?usage: build-laspd3.sh ARCH (e.g. sm89)}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
source "${KANGD3_SITE:-$here/../site.sh}"
kangd3_load_env ""
export CUDA_HOME="$KANGD3_CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
dst="${KANGD3_LASPD3_DIR:-${KANGD3_LMP_BASE:-${KANGD3_IF:-$KANGD3_LMP}}/external/LASP-D3}"
if [ ! -d "$dst/.git" ]; then
  mkdir -p "$(dirname "$dst")"
  git clone https://github.com/LipidL/LASP-D3 "$dst"
fi
git -C "$dst" log -1 --format='LASP-D3 commit %h (%cd)'
# same CUDA options as LASP-D3's own CMakeLists.txt (-O2 -lineinfo --maxrregcount=64)
nvcc -O2 -lineinfo --maxrregcount=64 -std=c++17 -arch="sm_${arch#sm}" -shared -Xcompiler -fPIC -ccbin "$KANGD3_HOST_CXX" \
  "$dst/src/d3.cu" "$dst/src/d3_buffer.cu" "$dst/src/d3_kernel.cu" -o "$dst/libd3.so"
echo "Built: $dst/libd3.so"
echo "export LASPD3_LIB=$dst/libd3.so"
