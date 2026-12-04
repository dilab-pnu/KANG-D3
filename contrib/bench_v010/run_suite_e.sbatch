#!/bin/bash
#SBATCH --exclude=n008
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:30:00
#SBATCH --output=/home/polar2251/1_KANG_D3/v010/logs/%x.%j.out
#SBATCH --error=/home/polar2251/1_KANG_D3/v010/logs/%x.%j.err
set -eo pipefail

TAG="${1:?usage: run_suite_e.sbatch 4090|a6000|bw600}"
BASE="$HOME/1_KANG_D3/v010"
REPO="$BASE/repo"
OUT="$BASE/results/suite_e_${TAG}_${SLURM_JOB_ID}"
mkdir -p "$OUT"

source "$REPO/contrib/slurm/site.sh"
kangd3_load_env "$KANGD3_CONDA_MLIAP"
export LD_LIBRARY_PATH="$HOME/local/cuda-12.8/lib64:${KANGD3_CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

python3 "$REPO/contrib/bench_v010/suite_e_crossgpu.py" \
  --tag "$TAG" \
  --out-dir "$OUT" \
  --lib-std "$BASE/libs/libkangd3_v010.so" \
  --lib-minblk1 "$BASE/libs/libkangd3_v010_minblk1.so"
