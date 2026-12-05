#!/bin/bash
#SBATCH --job-name=KD_suiteC_atm
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err
set -eo pipefail

REPO="${KANGD3_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}"
BASE="${KANGD3_BENCH_BASE:-$PWD/v010_bench}"
OUT="$BASE/results/suite_c_atm_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"

source "${KANGD3_SITE:-$REPO/contrib/slurm/site.sh}"
kangd3_load_env "$KANGD3_CONDA_COMPARE"
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_HOME="$KANGD3_CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$REPO/python:${PYTHONPATH:-}"
export KANGD3_LIB="${KANGD3_LIB:-$BASE/libs/libkangd3_v010.so}"
export LASPD3_LIB="${LASPD3_LIB:-$KANGD3_LMP/external/LASP-D3/libd3.so}"
export LASPD3_LIB_FP64="${LASPD3_LIB_FP64:-$KANGD3_LMP/external/LASP-D3_fp64/libd3.so}"

python3 "$REPO/contrib/bench_v010/suite_c_atm.py" --out-dir "$OUT" --timeout 900
