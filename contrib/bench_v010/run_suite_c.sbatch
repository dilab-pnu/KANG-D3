#!/bin/bash
#SBATCH --job-name=KD_suiteC_atm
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

BASE="$HOME/1_KANG_D3/v010"
REPO="$BASE/repo"
OUT="$BASE/results/suite_c_atm_${SLURM_JOB_ID}"
mkdir -p "$OUT"

source "$REPO/contrib/slurm/site.sh"
kangd3_load_env d3cmp
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_HOME="$KANGD3_CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/local/cuda-12.8/lib64:${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$REPO/python:${PYTHONPATH:-}"
export KANGD3_LIB="$BASE/libs/libkangd3_v010.so"
export LASPD3_LIB="$HOME/lammps/external/LASP-D3/libd3.so"
export LASPD3_LIB_FP64="$HOME/lammps/external/LASP-D3_fp64/libd3.so"

python3 "$REPO/contrib/bench_v010/suite_c_atm.py" --out-dir "$OUT" --timeout 900
