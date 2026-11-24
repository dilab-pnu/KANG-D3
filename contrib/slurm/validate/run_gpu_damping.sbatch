#!/bin/bash
#SBATCH --job-name=d3_gpudamp
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --time=01:30:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
# Rebuild libkangd3.so with the CUDA toolkit unpacked on node-local scratch (the home NFS is slow for CUDA),
# then check every damping variant on the GPU against simple-dftd3 (test/test_gpu_damping.py).
#   sbatch run_gpu_damping.sbatch     (run from contrib/slurm/validate)
cd "${SLURM_SUBMIT_DIR:?}"
here=$(pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
source "${KANGD3_SITE:-$here/../site.sh}"
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
arch=sm$cap
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  arch=$arch"
[ "$arch" = sm89 ] || { echo "this job rebuilds python/kangd3/libkangd3.so for sm89 only; got $arch"; exit 1; }
scratch="${SLURM_TMPDIR:-/tmp}"
work="$(mktemp -d "$scratch/gpudamp-$SLURM_JOB_ID.XXXXXX")"
trap 'rm -rf -- "$work"' EXIT
t0=$(date +%s)
ctar=$(kangd3_cuda_tar)
[ -s "$ctar" ] || { echo "CUDA tar missing: $ctar"; exit 1; }
tar -xf "$ctar" -C "$work"
export KANGD3_CUDA_HOME="$work/$(basename "$KANGD3_CUDA_HOME")"
echo "CUDA unpacked to $KANGD3_CUDA_HOME in $(( $(date +%s) - t0 )) s"
JOBS=${SLURM_CPUS_PER_TASK:-4} bash "$repo/contrib/slurm/build/build-lib.sh" "$arch"
echo "library built after $(( $(date +%s) - t0 )) s"
if readelf -d "$repo/python/kangd3/libkangd3.so" | grep -E "RPATH|RUNPATH" | grep -q "$work"; then
  echo "WARNING: library RPATH points into node-local scratch"
fi
kangd3_load_env "${KANGD3_CONDA_COMPARE:-d3cmp}"
export PYTHONPATH="$repo/python" KANGD3_LIB="$repo/python/kangd3/libkangd3.so"
mkdir -p "$repo/results"
python3 "$repo/test/test_gpu_damping.py" 2>&1 | tee "$repo/results/gpu_damping_${SLURM_JOB_ID}.txt"
