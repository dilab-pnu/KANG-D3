#!/bin/bash
# generated for jobs 9859-9863; paths are site-specific
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH -t 03:00:00
#SBATCH --output=/home/polar2251/1_KANG_D3/bench-atm-timing/new-2body/py_symx.%j.out
#SBATCH --error=/home/polar2251/1_KANG_D3/bench-atm-timing/new-2body/py_symx.%j.err
set -eo pipefail

here=/home/polar2251/1_KANG_D3/bench-atm-timing
nb=/home/polar2251/1_KANG_D3/bench-atm-timing/new-2body
source "$HOME/lammps/site.sh"
kangd3_load_env mace
source "$HOME/lammps/src/symx-0.2.0-venv/bin/activate"
export SYMMETRIX_JIT_CACHE=/tmp/symx.$SLURM_JOB_ID
mkdir -p "$SYMMETRIX_JIT_CACHE"
export PYTHONPATH="$here/python:${PYTHONPATH:-}"
export KANGD3_LIB="$HOME/1_KANG_D3/feature_atm/python/kangd3/libkangd3.so"
export LD_LIBRARY_PATH="$HOME/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}"

out=$nb/symx-$SLURM_JOB_ID
mkdir -p "$out"
cd "$out"
scontrol write batch_script "$SLURM_JOB_ID" batch.sh
git -C "$here" rev-parse HEAD > source.txt
{
  nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv
  nvidia-smi -L
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
} > gpu.csv
sha256sum "$KANGD3_LIB" "$here"/examples/*.data "$here/contrib/compare/compare_d3.py" > inputs.sha256

impls="symx_d3,symx_d3_fp64"
python3 "$here/contrib/compare/compare_d3.py" --impl "$impls" --sizes n1,n2,n3,n4,n6,n8,n12,n16,n24,n32,n48 --cutoff 50.2021628 --cn-cutoff 21.1670904 --repeat 5 --timeout 900 --out summary_slab_pe.txt | tee progress_slab_pe.txt
python3 "$here/contrib/compare/compare_d3.py" --impl "$impls" --sizes w1,w2,w3,w4,w6,w8,w12,w16 --cutoff 50.2021628 --cn-cutoff 21.1670904 --repeat 5 --timeout 900 --out summary_water85.txt | tee progress_water85.txt
python3 "$here/contrib/compare/compare_d3.py" --impl "$impls" --sizes h1,h2,h3,h4,h6,h8,h12,h16 --cutoff 50.2021628 --cn-cutoff 21.1670904 --repeat 5 --timeout 900 --out summary_hea.txt | tee progress_hea.txt
