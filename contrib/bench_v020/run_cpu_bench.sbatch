#!/bin/bash
#SBATCH --job-name=kangd3_cpu_bench
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --hint=nomultithread
#SBATCH --no-requeue
#SBATCH --time=24:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
set -euo pipefail

# Generic Slurm template for contrib/bench_v020/bench_v020_cpu.py.
# Submit from the repository root (or set KANGD3_REPO_ROOT). Configure paths via
# environment variables or copy contrib/slurm/site.sh and set KANGD3_SITE.
REPO_ROOT="${KANGD3_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
[ -f "$REPO_ROOT/contrib/bench_v020/bench_v020_cpu.py" ] || {
  echo "ERROR: bench_v020_cpu.py not found under REPO_ROOT=$REPO_ROOT (submit from repo root or set KANGD3_REPO_ROOT)" >&2
  exit 1
}
OUT="${KANGD3_OUT_DIR:-$REPO_ROOT/cpu_bench_${SLURM_JOB_ID:-local}}"
mkdir -p "$OUT" "$OUT/smoke"

if [ -n "${KANGD3_SITE:-}" ] && [ -f "$KANGD3_SITE" ]; then
  set +u
  # shellcheck disable=SC1090
  source "$KANGD3_SITE"
  if command -v kangd3_load_env >/dev/null 2>&1; then
    kangd3_load_env "${KANGD3_CONDA_COMPARE:-d3cmp}"
  fi
  set -u
fi

: "${KANGD3_CPU_LIB:?Set KANGD3_CPU_LIB to libkangd3_cpu.so}"
: "${KANGD3_GPU_LIB:?Set KANGD3_GPU_LIB to libkangd3.so (CUDA build)}"
: "${KANGD3_LMP_CPU:?Set KANGD3_LMP_CPU to CPU-only LAMMPS binary}"
: "${KANGD3_D3_LMP:?Set KANGD3_D3_LMP to MPI LAMMPS binary with dispersion/d3}"
: "${KANGD3_SIMPLE_DFTD3_SITE:?Set KANGD3_SIMPLE_DFTD3_SITE to OpenMP simple-dftd3 site-packages}"
: "${KANGD3_MPIRUN:=$(command -v mpirun || true)}"
[ -x "$KANGD3_MPIRUN" ] || { echo "ERROR: mpirun not found: $KANGD3_MPIRUN" >&2; exit 1; }

export KANGD3_CPU_LIB KANGD3_GPU_LIB KANGD3_LMP_CPU KANGD3_D3_LMP KANGD3_SIMPLE_DFTD3_SITE KANGD3_MPIRUN
export PYTHONPATH="$KANGD3_SIMPLE_DFTD3_SITE:$REPO_ROOT/python:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export I_MPI_HYDRA_BOOTSTRAP="${I_MPI_HYDRA_BOOTSTRAP:-fork}"

SUITE="${KANGD3_BENCH_SUITE:-all}"
STRUCTS="${KANGD3_BENCH_STRUCTS:-al_alkane,water,hea}"
TIMEOUT_S="${KANGD3_BENCH_TIMEOUT:-900}"
CPUS="${SLURM_CPUS_PER_TASK:-6}"
EXTRA_ARGS=()
if [ "${KANGD3_ONLY_KANG:-0}" = "1" ]; then
  EXTRA_ARGS+=(--only-kang)
fi

BENCH_PY="$REPO_ROOT/contrib/bench_v020/bench_v020_cpu.py"

echo "Host: $(hostname) | CPUs: $CPUS | Suite: $SUITE | Structs: $STRUCTS | MPI: $KANGD3_MPIRUN"
lscpu | grep -E "Model name|CPU\(s\):|Thread\(s\)|Core\(s\)|Socket\(s\)" || true

python3 -B "$BENCH_PY" \
  --suite "$SUITE" --structs "$STRUCTS" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
  --smoke --cpus "$CPUS" --timeout 120 \
  --cpu-lib "$KANGD3_CPU_LIB" --gpu-lib "$KANGD3_GPU_LIB" \
  --lmp-cpu "$KANGD3_LMP_CPU" --lmp-d3only "$KANGD3_D3_LMP" \
  --mpirun "$KANGD3_MPIRUN" --simple-dftd3-site "$KANGD3_SIMPLE_DFTD3_SITE" \
  --out-dir "$OUT/smoke"

python3 -B "$BENCH_PY" \
  --suite "$SUITE" --structs "$STRUCTS" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
  --cpus "$CPUS" --timeout "$TIMEOUT_S" \
  --cpu-lib "$KANGD3_CPU_LIB" --gpu-lib "$KANGD3_GPU_LIB" \
  --lmp-cpu "$KANGD3_LMP_CPU" --lmp-d3only "$KANGD3_D3_LMP" \
  --mpirun "$KANGD3_MPIRUN" --simple-dftd3-site "$KANGD3_SIMPLE_DFTD3_SITE" \
  --out-dir "$OUT"
