#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err
set -eo pipefail

TAG="${1:?usage: run_suite_e.sbatch 4090|a6000|bw600}"
REPO="${KANGD3_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}"
BASE="${KANGD3_BENCH_BASE:-$PWD/v010_bench}"
OUT="$BASE/results/suite_e_${TAG}_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"

source "${KANGD3_SITE:-$REPO/contrib/slurm/site.sh}"
kangd3_load_env "$KANGD3_CONDA_MLIAP"
export LD_LIBRARY_PATH="${KANGD3_CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

python3 "$REPO/contrib/bench_v010/suite_e_crossgpu.py" \
  --tag "$TAG" \
  --out-dir "$OUT" \
  --lib-std "${KANGD3_LIB:-$BASE/libs/libkangd3_v010.so}" \
  --lib-minblk1 "${KANGD3_LIB_MINBLK1:-$BASE/libs/libkangd3_v010_minblk1.so}"
