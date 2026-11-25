#!/bin/bash
#SBATCH --job-name=d3_compare
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6          # CPU codes (simple-dftd3) use these cores
#SBATCH --time=06:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
# Compare D3 implementations from Python (contrib/compare/compare_d3.py).
# Needs libkangd3.so (contrib/slurm/build/build-lib.sh ARCH) and, in the conda env, the packages
# to compare: pip install dftd3 torch-dftd sevenn tad-dftd3 nvalchemi-toolkit-ops   (missing ones are skipped)
# The comparison packages exist only in the conda env d3cmp: KANGD3_CONDA_COMPARE=d3cmp sbatch submit_compare.sbatch
#   sbatch submit_compare.sbatch [--impl ...] [--sizes ...]
cd "${SLURM_SUBMIT_DIR:?}"
here=$(pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
source "${KANGD3_SITE:-$here/../site.sh}"
kangd3_load_env "${KANGD3_CONDA_COMPARE:-$KANGD3_CONDA_MLIAP}"
export PYTHONPATH="$repo/python"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} OMP_STACKSIZE=512M
ulimit -s unlimited 2>/dev/null || true
: "${LASPD3_LIB:=${KANGD3_LASPD3_DIR:-$KANGD3_IF/external/LASP-D3}/libd3.so}"; export LASPD3_LIB   # from build-laspd3.sh
mkdir -p "$repo/results"
exec python3 "$repo/contrib/compare/compare_d3.py" --out "$repo/results/compare_d3_${SLURM_JOB_ID:-manual}.txt" "$@"
