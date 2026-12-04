#!/bin/bash
#SBATCH --job-name=KD_suiteD_mace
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
OUT="$BASE/results/suite_d_mace_${SLURM_JOB_ID}"
mkdir -p "$OUT"

source "$REPO/contrib/slurm/site.sh"
kangd3_load_env "$KANGD3_CONDA_SYM"
unset PYTHONPATH
export CUDA_HOME="$KANGD3_CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/local/cuda-12.8/lib64:${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export SYMMETRIX_BACKEND=cuda12-sm89
export SYMMETRIX_JIT_CACHE="/tmp/sym_v010_jit_${SLURM_JOB_ID}"
mkdir -p "$SYMMETRIX_JIT_CACHE"
trap 'rm -rf -- "$SYMMETRIX_JIT_CACHE"' EXIT

MODEL="$HOME/lammps/models/mace-mpa-0-medium.json"
JIT_ARGS=$(symmetrix_prepare_jit_device_artifact --model "$MODEL" --precision float32 --lammps-arguments)

python3 "$REPO/contrib/bench_v010/suite_d_mace.py" --out-dir "$OUT" --jit-args "$JIT_ARGS" --timeout 1800
