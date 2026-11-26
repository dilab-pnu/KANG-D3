#!/bin/bash
# generated for jobs 9880-9882; paths are site-specific
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH -t 00:10:00
#SBATCH --output=/home/polar2251/1_KANG_D3/bench-atm-timing/new-atm/py_atm_smoke.%j.out
#SBATCH --error=/home/polar2251/1_KANG_D3/bench-atm-timing/new-atm/py_atm_smoke.%j.err
set -eo pipefail

here=/home/polar2251/1_KANG_D3/bench-atm-timing
na=/home/polar2251/1_KANG_D3/bench-atm-timing/new-atm
source "$HOME/lammps/site.sh"
kangd3_load_env d3cmp
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_HOME="$KANGD3_CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$here/python:${PYTHONPATH:-}"
export KANGD3_LIB="$HOME/1_KANG_D3/feature_atm/python/kangd3/libkangd3.so"
export LASPD3_LIB="$HOME/lammps/external/LASP-D3/libd3.so"
export LASPD3_LIB_FP64="$HOME/lammps/external/LASP-D3_fp64/libd3.so"
export LD_LIBRARY_PATH="$HOME/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}"
export D3CMP_ATM=1
export D3CMP_RATM=21.1670904

out=$na/py-atm-smoke-$SLURM_JOB_ID
mkdir -p "$out"
cd "$out"
scontrol write batch_script "$SLURM_JOB_ID" batch.sh
{
  nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv
  nvidia-smi -L
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
} > gpu.csv

impls="kangd3,kangd3_fp64,lasp_d3,lasp_d3_fp64,simple_dftd3,torch_dftd"
python3 "$here/contrib/compare/compare_d3.py"   --impl "$impls"   --sizes n1,w1,h1   --cutoff 50.2021628 --cn-cutoff 21.1670904   --repeat 5 --timeout 300   --out summary_smoke.txt | tee progress_smoke.txt
