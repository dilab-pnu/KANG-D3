#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err
set -eo pipefail

STRUCT="${1:?usage: run_suite_a.sbatch al_alkane|water|hea}"
REPO="${KANGD3_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}"
BASE="${KANGD3_BENCH_BASE:-$PWD/v010_bench}"
OUT="$BASE/results/suite_a_${STRUCT}_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"

source "${KANGD3_SITE:-$REPO/contrib/slurm/site.sh}"
kangd3_load_env "$KANGD3_CONDA_COMPARE"
export LD_LIBRARY_PATH="${KANGD3_CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1

python3 "$REPO/contrib/bench_v010/suite_a_lammps_2body.py" --struct "$STRUCT" --out-dir "$OUT" --timeout 900
