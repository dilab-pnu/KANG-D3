#!/bin/bash
#SBATCH --job-name=K11_t07
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --exclude=n008,n026
#SBATCH --time=08:00:00
#SBATCH --output=/home/polar2251/D3_development/KANG-D3/v020/logs/%x.%j.out
#SBATCH --error=/home/polar2251/D3_development/KANG-D3/v020/logs/%x.%j.err
set -euo pipefail

BASE="$HOME/D3_development/KANG-D3/v020"
REPO="$BASE/repo"
OUT_DIR="$BASE/bench_results/k11_t07_${SLURM_JOB_ID}"
mkdir -p "$BASE/logs" "$BASE/builds" "$OUT_DIR"

WORK_TMP="$(mktemp -d "/tmp/k11_t07_${SLURM_JOB_ID}.XXXXXX")"
STAMP="$WORK_TMP/freeze_stamp"
cleanup() {
  if [[ -n "${WORK_TMP:-}" && "$WORK_TMP" == /tmp/k11_t07_* ]]; then
    rm -rf -- "$WORK_TMP"
  fi
}
trap cleanup EXIT
touch "$STAMP"

echo "== $(date) K11_t07 start on $(hostname) job=${SLURM_JOB_ID} =="
NGPU="$(nvidia-smi -L | wc -l)"
test "$NGPU" -eq 1 || { echo "ERROR: expected 1 visible GPU, got $NGPU"; exit 1; }
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.memory --format=csv,noheader

LIB_V013="$BASE/builds/libkangd3_v013.so"
LIB_V020="$BASE/builds/libkangd3_v020.so"
LMP_SYM_V012="$HOME/lammps/builds/sym-0.1.2-sm89/lammps-install/bin/lmp"
LMP_SYM_V020="$BASE/builds/sym-v020-sm89/lammps-install/bin/lmp"
MODEL="$HOME/lammps/models/mace-mpa-0-medium.json"

# Always unpack CUDA 12.8 on compute node so both build and JIT helper have nvcc on PATH
tar -xf "$HOME/CUDA-toolkit/cuda-12.8-build.tar" -C "$WORK_TMP"
CUDA_TMP="$WORK_TMP/cuda-12.8"
test -x "$CUDA_TMP/bin/nvcc"

# Step 0: Build isolated v0.1.3 baseline with -fno-gnu-unique to prevent STB_GNU_UNIQUE merging
if [ ! -f "$LIB_V013" ]; then
  echo "== Building baseline libkangd3_v013.so (sm_89, CUDA 12.8, -fno-gnu-unique) =="
  test -f "$BASE/repo_v013.tar.gz"
  mkdir -p "$WORK_TMP/v013_src"
  tar -xzf "$BASE/repo_v013.tar.gz" -C "$WORK_TMP/v013_src"
  (
    set +u
    # shellcheck source=/dev/null
    source "$HOME/lammps/site.sh"
    kangd3_load_env mace
    set -u
    export CUDA_HOME="$CUDA_TMP"
    export PATH="$CUDA_TMP/bin:$PATH"
    cmake -S "$WORK_TMP/v013_src/lib" -B "$WORK_TMP/build_v013" \
      -D CMAKE_BUILD_TYPE=Release \
      -D CMAKE_CUDA_ARCHITECTURES=89 \
      -D CMAKE_CUDA_COMPILER="$CUDA_TMP/bin/nvcc" \
      -D CMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
      -D CMAKE_CXX_COMPILER=/usr/bin/g++ \
      -D CMAKE_CUDA_FLAGS="-Xcompiler=-fno-gnu-unique"
    cmake --build "$WORK_TMP/build_v013" -j 6
  )
  cp "$WORK_TMP/v013_src/python/kangd3/libkangd3.so" "${LIB_V013}.tmp.${SLURM_JOB_ID}"
  chmod 755 "${LIB_V013}.tmp.${SLURM_JOB_ID}"
  mv -f "${LIB_V013}.tmp.${SLURM_JOB_ID}" "$LIB_V013"
fi

test -f "$LIB_V013"
test -f "$LIB_V020"
test -x "$LMP_SYM_V012"
test -x "$LMP_SYM_V020"
test -f "$MODEL"

# Verify zero shared STB_GNU_UNIQUE ('u') symbols between v0.1.3 and v0.2.0 shared libraries
nm -D "$LIB_V013" > "$WORK_TMP/nm_v013.txt"
nm -D "$LIB_V020" > "$WORK_TMP/nm_v020.txt"
awk '$2=="u"{print $3}' "$WORK_TMP/nm_v013.txt" | sort -u > "$WORK_TMP/u_v013.txt"
awk '$2=="u"{print $3}' "$WORK_TMP/nm_v020.txt" | sort -u > "$WORK_TMP/u_v020.txt"
SHARED_U="$(comm -12 "$WORK_TMP/u_v013.txt" "$WORK_TMP/u_v020.txt")"
if [ -n "$SHARED_U" ]; then
  echo "ERROR: shared STB_GNU_UNIQUE symbols between v0.1.3 and v0.2.0:"
  echo "$SHARED_U"
  exit 1
fi
echo "== STB_GNU_UNIQUE symbol overlap check: CLEAN =="

# Verify complete 12-file locked SHA256 manifest
if [ -f "$BASE/k11_t07_locked.sha256" ]; then
  LOCK_LINES="$(wc -l < "$BASE/k11_t07_locked.sha256")"
  test "$LOCK_LINES" -eq 12 || { echo "ERROR: expected 12 lines in lock file, got $LOCK_LINES"; exit 1; }
  sha256sum -c "$BASE/k11_t07_locked.sha256"
  echo "== Locked SHA256 check (12/12): PASS =="
else
  echo "ERROR: missing $BASE/k11_t07_locked.sha256"
  exit 1
fi

# Step 1: Load mace environment with ISOLATED Symmetrix-XL JIT cache (never write ~/lammps/builds/*)
export SYMMETRIX_JIT_CACHE="$BASE/builds/sym-v020-sm89/jit-cache"
mkdir -p "$SYMMETRIX_JIT_CACHE"
set +u
# shellcheck source=/dev/null
source "$HOME/lammps/site.sh"
kangd3_load_env mace
set -u
unset PYTHONPATH
export CUDA_HOME="$CUDA_TMP"
export PATH="$CUDA_TMP/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_TMP/lib64:${LD_LIBRARY_PATH:-}"
export SYMMETRIX_BACKEND=cuda12-sm89
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export KANGD3_BENCH_VERSION="v0.2.0-dev+2dad9d0"

JIT_ARGUMENTS="$(symmetrix_prepare_jit_device_artifact --model "$MODEL" --precision float32 --lammps-arguments)"
echo "== JIT_ARGUMENTS: $JIT_ARGUMENTS =="
echo "== SYMMETRIX_JIT_CACHE: $SYMMETRIX_JIT_CACHE =="
sha256sum "$REPO/contrib/bench_v020/bench_v020_rtx4090.py" "$LIB_V013" "$LIB_V020" "$LMP_SYM_V012" "$LMP_SYM_V020"

# Step 2: Run each suite in its own Python process so one failure cannot discard later suites
FAIL=0
for SUITE in torch kokkos autotuner b5b6; do
  echo "== $(date) START suite=$SUITE =="
  if python3 "$REPO/contrib/bench_v020/bench_v020_rtx4090.py" \
    --out-dir "$OUT_DIR" \
    --lib-v013 "$LIB_V013" \
    --lib-v020 "$LIB_V020" \
    --lmp-sym-v012 "$LMP_SYM_V012" \
    --lmp-sym-v020 "$LMP_SYM_V020" \
    --model "$MODEL" \
    --jit-args "$JIT_ARGUMENTS" \
    --suites "$SUITE"; then
    echo "== $(date) PASS suite=$SUITE =="
  else
    echo "== $(date) FAIL suite=$SUITE =="
    FAIL=$((FAIL + 1))
  fi
done

# Step 3: Verify frozen ~/lammps/builds/* was never modified
TOUCHED="$(find "$HOME/lammps/builds" -newer "$STAMP" 2>/dev/null | head -n 20 || true)"
if [ -n "$TOUCHED" ]; then
  echo "ERROR: frozen ~/lammps/builds was modified during K11_t07:"
  echo "$TOUCHED"
  exit 1
fi
echo "== Freeze check (~/lammps/builds untouched): PASS =="

if [ "$FAIL" -ne 0 ]; then
  echo "== $(date) K11_T07_FAILED (failed_suites=$FAIL) =="
  exit 1
fi
echo "== $(date) K11_T07_OK =="
