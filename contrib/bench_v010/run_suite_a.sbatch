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

STRUCT="${1:?usage: run_suite_a.sbatch al_alkane|water|hea}"
BASE="$HOME/1_KANG_D3/v010"
REPO="$BASE/repo"
OUT="$BASE/results/suite_a_${STRUCT}_${SLURM_JOB_ID}"
mkdir -p "$OUT"

source "$REPO/contrib/slurm/site.sh"
kangd3_load_env d3cmp
export LD_LIBRARY_PATH="$HOME/local/cuda-12.8/lib64:${KANGD3_CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1

python3 "$REPO/contrib/bench_v010/suite_a_lammps_2body.py" --struct "$STRUCT" --out-dir "$OUT" --timeout 900
