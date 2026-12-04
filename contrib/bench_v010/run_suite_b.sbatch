#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --exclude=n008
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --time=08:00:00
#SBATCH --output=/home/polar2251/1_KANG_D3/v010/logs/%x.%j.out
#SBATCH --error=/home/polar2251/1_KANG_D3/v010/logs/%x.%j.err
set -eo pipefail

GROUP="${1:?usage: run_suite_b.sbatch d3cmp|symx}"
BASE="$HOME/1_KANG_D3/v010"
REPO="$BASE/repo"
OUT="$BASE/results/suite_b_${GROUP}_${SLURM_JOB_ID}"
REF_DIR="$BASE/results/ref_fp64_2body"
mkdir -p "$OUT" "$REF_DIR"

source "$REPO/contrib/slurm/site.sh"
if [ "$GROUP" = "d3cmp" ]; then
  kangd3_load_env d3cmp
  export OMP_NUM_THREADS=6
else
  kangd3_load_env "$KANGD3_CONDA_SYM"
  source "$HOME/lammps/src/symx-0.2.0-venv/bin/activate"
  export SYMMETRIX_JIT_CACHE="/tmp/symx_v010_${SLURM_JOB_ID}"
  mkdir -p "$SYMMETRIX_JIT_CACHE"
  trap 'rm -rf -- "$SYMMETRIX_JIT_CACHE"' EXIT
  export OMP_NUM_THREADS=1
fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_HOME="$KANGD3_CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/local/cuda-12.8/lib64:${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$REPO/python:${PYTHONPATH:-}"
export KANGD3_LIB="$BASE/libs/libkangd3_v010.so"
export LASPD3_LIB="$HOME/lammps/external/LASP-D3/libd3.so"
export LASPD3_LIB_FP64="$HOME/lammps/external/LASP-D3_fp64/libd3.so"

python3 "$REPO/contrib/bench_v010/suite_b_python_2body.py" --group "$GROUP" --out-dir "$OUT" --ref-dir "$REF_DIR" --timeout 900
