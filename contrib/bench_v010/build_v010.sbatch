#!/bin/bash
#SBATCH --job-name=KD_build_v010
#SBATCH --partition=g1,g2
#SBATCH --exclude=n008
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:30:00
#SBATCH --output=/home/polar2251/1_KANG_D3/v010/logs/%x.%j.out
#SBATCH --error=/home/polar2251/1_KANG_D3/v010/logs/%x.%j.err
set -eo pipefail

echo "=== KD_build_v010 $SLURM_JOB_ID on $(hostname) at $(date) ==="
BASE="$HOME/1_KANG_D3/v010"
REPO="$BASE/repo"
LIBS="$BASE/libs"
mkdir -p "$LIBS" "$BASE/logs" "$BASE/results"

source "$REPO/contrib/slurm/site.sh"
kangd3_load_env "$KANGD3_CONDA_MLIAP"

WORK="${SLURM_TMPDIR:-/tmp}/kd_build_v010_${SLURM_JOB_ID}"
trap 'rm -rf -- "$WORK"' EXIT
mkdir -p "$WORK"

ctar=$(kangd3_cuda_tar)
t0=$(date +%s)
tar -xf "$ctar" -C "$WORK"
export CUDA_HOME="$WORK/$(basename "$KANGD3_CUDA_HOME")"
export PATH="$CUDA_HOME/bin:$PATH"
echo "Unpacked CUDA to $CUDA_HOME in $(( $(date +%s) - t0 )) s"
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS PYTHONPATH CMAKE_ARGS LD_PRELOAD

# 1. Build multi-arch libkangd3_v010.so (sm_86;89;120) and minBlocks=1 variant
echo "=== 1. Building libkangd3_v010.so (86;89;120) ==="
cp -a "$REPO" "$WORK/repo_std"
cmake -S "$WORK/repo_std/lib" -B "$WORK/b_std" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="86;89;120" \
  -DKANGD3_COPY_TO_PYTHON=OFF
cmake --build "$WORK/b_std" -j "${SLURM_CPUS_PER_TASK:-8}"
cp "$WORK/b_std/libkangd3.so" "$LIBS/libkangd3_v010.so"
cp "$LIBS/libkangd3_v010.so" "$REPO/python/kangd3/libkangd3.so"

echo "=== 2. Building libkangd3_v010_minblk1.so (86;89;120) ==="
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
  -DCMAKE_CUDA_ARCHITECTURES="86;89;120" \
  -DKANGD3_COPY_TO_PYTHON=OFF
cmake --build "$WORK/b_minblk1" -j "${SLURM_CPUS_PER_TASK:-8}"
cp "$WORK/b_minblk1/libkangd3.so" "$LIBS/libkangd3_v010_minblk1.so"

# 3. Build d3only-v010-sm89 from cached clean src.tar
echo "=== 3. Building d3only-v010-sm89 ==="
D3_TAR="$HOME/lammps/builds/d3only-sm89/src.tar"
[ -f "$D3_TAR" ] || { echo "Missing $D3_TAR"; exit 1; }
tar -xf "$D3_TAR" -C "$WORK"
# d3only-sm89/src.tar extracts as src/
LMP_D3_SRC="$WORK/src"
bash "$REPO/install.sh" "$LMP_D3_SRC"
D3_INST="$HOME/lammps/builds/d3only-v010-sm89/install"
mkdir -p "$D3_INST"
cmake -S "$LMP_D3_SRC/cmake" -B "$WORK/b_d3only" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$D3_INST" \
  -DCMAKE_C_COMPILER="$KANGD3_HOST_CC" -DCMAKE_CXX_COMPILER="$KANGD3_HOST_CXX" \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$KANGD3_HOST_CXX" \
  -DCMAKE_CUDA_ARCHITECTURES="89" \
  -DBUILD_MPI=ON -DMPI_CXX_COMPILER="$(command -v mpicxx)" \
  -DCMAKE_CXX_STANDARD=20 \
  -DBUILD_SHARED_LIBS=OFF -DPKG_MOLECULE=ON -DPKG_EXTRA-PAIR=ON
cmake --build "$WORK/b_d3only" -j "${SLURM_CPUS_PER_TASK:-8}" --target lmp
cmake --install "$WORK/b_d3only" >/dev/null
"$D3_INST/bin/lmp" -help > "$HOME/lammps/builds/d3only-v010-sm89/lammps-help.txt"
grep -wF 'd3/kang' "$HOME/lammps/builds/d3only-v010-sm89/lammps-help.txt"
grep -wq 'd3' "$HOME/lammps/builds/d3only-v010-sm89/lammps-help.txt"
grep -q 'dispersion/d3' "$HOME/lammps/builds/d3only-v010-sm89/lammps-help.txt"

# 4. Build sym-0.1.2-v010-sm89
echo "=== 4. Building sym-0.1.2-v010-sm89 ==="
SYM_TAR="$HOME/lammps/src/src.tar"
[ -f "$SYM_TAR" ] || { echo "Missing $SYM_TAR"; exit 1; }
rm -rf "$WORK/src"
mkdir -p "$WORK/sym_work"
tar -xf "$SYM_TAR" -C "$WORK/sym_work"
SYM_DIR_TAR_SRC="$WORK/sym_work/lammps-src"
[ -d "$WORK/sym_work/symmetrix-src" ] || { echo "Missing symmetrix-src in $SYM_TAR"; exit 1; }
bash "$REPO/install.sh" "$SYM_DIR_TAR_SRC"
export KANGD3_SYM_DIR="$HOME/lammps/builds/sym-0.1.2-v010-sm89"
mkdir -p "$KANGD3_SYM_DIR"
export KANGD3_CUDA_HOME="$CUDA_HOME"
export KANGD3_CUDA_LOCAL_ACTIVE=1
export JOBS="${SLURM_CPUS_PER_TASK:-8}"
bash "$REPO/contrib/slurm/build/build-sym.sh" sm89 "$WORK/sym_work"

echo "=== 5. Recording SHA256 build manifest ==="
sha256sum "$LIBS/libkangd3_v010.so" "$LIBS/libkangd3_v010_minblk1.so" \
  "$D3_INST/bin/lmp" "$KANGD3_SYM_DIR/lammps-install/bin/lmp" > "$LIBS/build.sha256"
cat "$LIBS/build.sha256"
echo "=== KD_build_v010 COMPLETED ==="
