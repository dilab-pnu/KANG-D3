#!/bin/bash
#SBATCH --job-name=KD_build_v010
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err
set -eo pipefail

REPO="${KANGD3_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}"
BASE="${KANGD3_BENCH_BASE:-$PWD/v010_bench}"
LIBS="$BASE/libs"
mkdir -p "$LIBS" "$BASE/logs" "$BASE/results"

source "${KANGD3_SITE:-$REPO/contrib/slurm/site.sh}"
kangd3_load_env "$KANGD3_CONDA_MLIAP"

WORK="${SLURM_TMPDIR:-/tmp}/kd_build_v010_${SLURM_JOB_ID:-local}"
trap 'rm -rf -- "$WORK"' EXIT
mkdir -p "$WORK"

if [ "${KANGD3_CUDA_LOCAL:-0}" = 1 ]; then
  ctar=$(kangd3_cuda_tar)
  tar -xf "$ctar" -C "$WORK"
  export CUDA_HOME="$WORK/$(basename "$KANGD3_CUDA_HOME")"
else
  export CUDA_HOME="$KANGD3_CUDA_HOME"
fi
export PATH="$CUDA_HOME/bin:$PATH"
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS PYTHONPATH CMAKE_ARGS LD_PRELOAD

ARCHS="${KANGD3_BENCH_ARCHS:-86;89;120}"
LMP_ARCH="${KANGD3_LMP_ARCH:-89}"

# 1. Multi-arch libkangd3_v010.so and VdwMinBlocks=1 ablation library
cp -a "$REPO" "$WORK/repo_std"
cmake -S "$WORK/repo_std/lib" -B "$WORK/b_std" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCHS" \
  -DKANGD3_COPY_TO_PYTHON=OFF
cmake --build "$WORK/b_std" -j "${SLURM_CPUS_PER_TASK:-8}"
cp "$WORK/b_std/libkangd3.so" "$LIBS/libkangd3_v010.so"

cp -a "$REPO" "$WORK/repo_minblk1"
python3 - "$WORK/repo_minblk1/src/d3_kang_gpu.cuh" << 'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
txt = p.read_text()
old = 'static constexpr int value = std::is_same<R, float>::value ? ((OPT & kangd3::VDW_OPT_NOEV) ? 10 : 8) : 1;'
new = 'static constexpr int value = 1;'
assert old in txt, "VdwMinBlocks line not found"
p.write_text(txt.replace(old, new, 1))
PY
cmake -S "$WORK/repo_minblk1/lib" -B "$WORK/b_minblk1" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCHS" \
  -DKANGD3_COPY_TO_PYTHON=OFF
cmake --build "$WORK/b_minblk1" -j "${SLURM_CPUS_PER_TASK:-8}"
cp "$WORK/b_minblk1/libkangd3.so" "$LIBS/libkangd3_v010_minblk1.so"

# 2. Standalone LAMMPS binary (d3/kang + dispersion/d3 + optional SevenNet d3)
D3_TAR="${KANGD3_D3ONLY_TAR:-$KANGD3_LMP/builds/d3only-sm${LMP_ARCH}/src.tar}"
if [ -f "$D3_TAR" ]; then
  tar -xf "$D3_TAR" -C "$WORK"
  LMP_D3_SRC="$WORK/src"
  bash "$REPO/install.sh" "$LMP_D3_SRC"
  D3_INST="$KANGD3_LMP/builds/d3only-v010-sm${LMP_ARCH}/install"
  mkdir -p "$D3_INST"
  cmake -S "$LMP_D3_SRC/cmake" -B "$WORK/b_d3only" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$D3_INST" \
    -DCMAKE_C_COMPILER="$KANGD3_HOST_CC" -DCMAKE_CXX_COMPILER="$KANGD3_HOST_CXX" \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$KANGD3_HOST_CXX" \
    -DCMAKE_CUDA_ARCHITECTURES="$LMP_ARCH" \
    -DBUILD_MPI=ON -DMPI_CXX_COMPILER="$(command -v mpicxx)" \
    -DCMAKE_CXX_STANDARD=20 \
    -DBUILD_SHARED_LIBS=OFF -DPKG_MOLECULE=ON -DPKG_EXTRA-PAIR=ON
  cmake --build "$WORK/b_d3only" -j "${SLURM_CPUS_PER_TASK:-8}" --target lmp
  cmake --install "$WORK/b_d3only" >/dev/null
  "$D3_INST/bin/lmp" -help > "$KANGD3_LMP/builds/d3only-v010-sm${LMP_ARCH}/lammps-help.txt"
  grep -wF 'd3/kang' "$KANGD3_LMP/builds/d3only-v010-sm${LMP_ARCH}/lammps-help.txt"
fi

# 3. Symmetrix-XL + d3/kang LAMMPS binary (if source archive is present)
SYM_TAR="${KANGD3_SYM_TAR:-$KANGD3_LMP/src/src.tar}"
if [ -f "$SYM_TAR" ]; then
  rm -rf "$WORK/src"
  mkdir -p "$WORK/sym_work"
  tar -xf "$SYM_TAR" -C "$WORK/sym_work"
  bash "$REPO/install.sh" "$WORK/sym_work/lammps-src"
  export KANGD3_SYM_DIR="$KANGD3_LMP/builds/sym-0.1.2-v010-sm${LMP_ARCH}"
  mkdir -p "$KANGD3_SYM_DIR"
  export KANGD3_CUDA_HOME="$CUDA_HOME"
  export KANGD3_CUDA_LOCAL_ACTIVE=1
  export JOBS="${SLURM_CPUS_PER_TASK:-8}"
  bash "$REPO/contrib/slurm/build/build-sym.sh" "sm${LMP_ARCH}" "$WORK/sym_work"
fi

sha256sum "$LIBS/libkangd3_v010.so" "$LIBS/libkangd3_v010_minblk1.so" > "$LIBS/build.sha256"
cat "$LIBS/build.sha256"
