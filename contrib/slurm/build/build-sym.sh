#!/bin/bash
# Symmetrix-XL LAMMPS with pair d3/kang (symmetrix_build.py "lammps" stage), installed into
# $(kangd3_sym_dir ARCH)/lammps-install. Called by build-cpu.sbatch; can also be run directly:
#   build-sym.sh ARCH WORK        WORK contains symmetrix-src/ and the patched lammps-src/
ARCH=${1:?ARCH}
WORK=${2:?directory with symmetrix-src and lammps-src}
JOBS=${JOBS:-2}
export ARCH CC_NUM=${ARCH#sm} JOBS
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
source "${KANGD3_SITE:-$here/../site.sh}"
(
set -euo pipefail
kangd3_load_env "$KANGD3_CONDA_SYM"
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS CMAKE_ARGS PYTHONPATH LD_PRELOAD
unset CC CXX FC
export CUDA_HOME="$KANGD3_CUDA_HOME"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export CUDAHOSTCXX=$KANGD3_HOST_CXX
export NVCC_WRAPPER_DEFAULT_COMPILER=$KANGD3_HOST_CXX
export CUDAARCHS=$CC_NUM
CMAKE_BIN="$(python -c 'import cmake; print(cmake.CMAKE_BIN_DIR)')"
export PATH="$CMAKE_BIN:$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$CONDA_PREFIX/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
out=$(kangd3_sym_dir "$ARCH")
install_root="$out/lammps-install"
[ -d "$WORK/symmetrix-src" ] && [ -d "$WORK/lammps-src" ] || { echo "sources missing in $WORK"; exit 1; }
grep -q 'pair_d3_kang.cu' "$WORK/lammps-src/cmake/CMakeLists.txt" || { echo "d3/kang is not registered (run install.sh first)"; exit 1; }
echo "== $(date)  WORK=$WORK  ARCH=$ARCH  JOBS=$JOBS  host=$(hostname)"
cd "$WORK/symmetrix-src"
python tools/symmetrix_build.py lammps \
  --source "$WORK/lammps-src" --prefix "$install_root" \
  --backend cuda --arch $ARCH --cuda-root "$CUDA_HOME" \
  --host-cxx $KANGD3_HOST_CXX --mpi on --mpi-cxx "$(command -v mpicxx)" \
  --jobs "$JOBS" --lammps-package MOLECULE \
  --lammps-cmake-define LAMMPS_INSTALL_RPATH=ON \
  2>&1 | while IFS= read -r l; do printf '%(%H:%M:%S)T %s\n' -1 "$l"; done | tee "$out/build-lammps.log"
if [ "${KANGD3_CUDA_LOCAL_ACTIVE:-0}" = 1 ]; then
  case "$(readelf -d "$install_root/bin/lmp" | grep -E 'RPATH|RUNPATH' || true)" in
    *"$CUDA_HOME"*) echo "ERROR: lmp has the node-local CUDA path $CUDA_HOME in its RPATH; rebuild with KANGD3_CUDA_LOCAL=0"; exit 1 ;;
  esac
fi
"$install_root/bin/lmp" -help > "$out/lammps-help.txt"
grep -E 'symmetrix/mace' "$out/lammps-help.txt"
grep -wq 'd3' "$out/lammps-help.txt" && echo "SevenNet pair d3 also present (used as reference by validate/)" || true
grep -wF 'd3/kang' "$out/lammps-help.txt"
echo "Installed and checked: $install_root/bin/lmp"
)
