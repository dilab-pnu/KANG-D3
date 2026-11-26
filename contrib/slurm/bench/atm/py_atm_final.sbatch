#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH -t 08:00:00
#SBATCH --output=/home/polar2251/1_KANG_D3/bench-atm-final/final-atm/py_atm_final.%j.out
#SBATCH --error=/home/polar2251/1_KANG_D3/bench-atm-final/final-atm/py_atm_final.%j.err
set -eo pipefail

here=/home/polar2251/1_KANG_D3/bench-atm-final
na=$here/final-atm
source "$HOME/lammps/site.sh"
kangd3_load_env d3cmp
export OMP_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_HOME="$KANGD3_CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$here/python:${PYTHONPATH:-}"
export KANGD3_LIB="$here/python/kangd3/libkangd3.so"
export LD_LIBRARY_PATH="$HOME/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}"
export D3CMP_ATM=1
export D3CMP_RATM=21.1670904

out=$na/py-$SLURM_JOB_ID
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

impls="kangd3,kangd3_fp64"
python3 "$here/contrib/compare/compare_d3.py" --impl "$impls" --sizes h1,h2,h3,h4,h6,h8 --cutoff 50.2021628 --cn-cutoff 21.1670904 --repeat 5 --timeout 900 --out summary_hea.txt | tee progress_hea.txt
python3 "$here/contrib/compare/compare_d3.py" --impl "$impls" --sizes n1,n2,n3,n4,n6,n8,n12,n16 --cutoff 50.2021628 --cn-cutoff 21.1670904 --repeat 5 --timeout 900 --out summary_slab_pe.txt | tee progress_slab_pe.txt
python3 "$here/contrib/compare/compare_d3.py" --impl "$impls" --sizes w1,w2,w3,w4,w6,w8 --cutoff 50.2021628 --cn-cutoff 21.1670904 --repeat 5 --timeout 900 --out summary_water85.txt | tee progress_water85.txt

for R in 8 12 16 21.1670904; do
  D3CMP_RATM="$R" python3 "$here/contrib/compare/compare_d3.py" \
    --impl kangd3,kangd3_fp64,simple_dftd3 --sizes n1,w1,h1 \
    --cutoff 50.2021628 --cn-cutoff 21.1670904 --repeat 5 --timeout 900 \
    --out "summary_rcut3_${R}.txt" | tee "progress_rcut3_${R}.txt"
done
echo "PY_ATM_FINAL_DONE"
