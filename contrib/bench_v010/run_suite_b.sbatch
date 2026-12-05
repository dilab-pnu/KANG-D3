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

GROUP="${1:?usage: run_suite_b.sbatch d3cmp|symx}"
REPO="${KANGD3_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}"
BASE="${KANGD3_BENCH_BASE:-$PWD/v010_bench}"
OUT="$BASE/results/suite_b_${GROUP}_${SLURM_JOB_ID:-local}"
REF_DIR="$BASE/results/ref_fp64_2body"
mkdir -p "$OUT" "$REF_DIR"

source "${KANGD3_SITE:-$REPO/contrib/slurm/site.sh}"
if [ "$GROUP" = "d3cmp" ]; then
  kangd3_load_env "$KANGD3_CONDA_COMPARE"
  export OMP_NUM_THREADS=6
else
  kangd3_load_env "$KANGD3_CONDA_SYM"
  SYMX_VENV="${KANGD3_SYMX_VENV:-$KANGD3_LMP/src/symx-0.2.0-venv}"
  # shellcheck disable=SC1091
  source "$SYMX_VENV/bin/activate"
  export SYMMETRIX_JIT_CACHE="/tmp/symx_v010_${SLURM_JOB_ID:-local}"
  mkdir -p "$SYMMETRIX_JIT_CACHE"
  trap 'rm -rf -- "$SYMMETRIX_JIT_CACHE"' EXIT
  export OMP_NUM_THREADS=1
fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_HOME="$KANGD3_CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$REPO/python:${PYTHONPATH:-}"
export KANGD3_LIB="${KANGD3_LIB:-$BASE/libs/libkangd3_v010.so}"
export LASPD3_LIB="${LASPD3_LIB:-$KANGD3_LMP/external/LASP-D3/libd3.so}"
export LASPD3_LIB_FP64="${LASPD3_LIB_FP64:-$KANGD3_LMP/external/LASP-D3_fp64/libd3.so}"

python3 "$REPO/contrib/bench_v010/suite_b_python_2body.py" --group "$GROUP" --out-dir "$OUT" --ref-dir "$REF_DIR" --timeout 900
