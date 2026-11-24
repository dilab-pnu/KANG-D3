# ML-IAP runtime for the d3/kang build. Sourced by run_validate.sh and the benchmarks.
# Paths, modules and conda environment come from contrib/slurm/site.sh.
#   LMP_BIN, KANGD3_MLIAP_MODEL can be set from outside to override the defaults.
_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
source "${KANGD3_SITE:-$_here/../site.sh}"
ARCH=$(kangd3_arch_for_partition "${SLURM_JOB_PARTITION:-$KANGD3_GPU_PARTITION_DEFAULT}") \
  || { echo "no GPU architecture known for partition ${SLURM_JOB_PARTITION} (edit kangd3_arch_for_partition in site.sh)"; exit 1; }
kangd3_load_env "$KANGD3_CONDA_MLIAP"
target=$(kangd3_mliap_dir "$ARCH")
export CUDA_HOME="$KANGD3_CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$target/install/lib64:$target/install/lib:$CONDA_PREFIX/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$target/src/python"
unset LD_PRELOAD
LMP_BIN="${LMP_BIN:-$target/install/bin/lmp}"
[ -x "$LMP_BIN" ] || { echo "ML-IAP d3/kang build not found: $LMP_BIN (contrib/slurm/build/submit_build.sh mliap $ARCH)"; exit 1; }
lib_used="$(ldd "$LMP_BIN" | awk '/liblammps/ {print $3}')"
case "$lib_used" in "$target"/install/*) ;; *) echo "lmp loads liblammps from $lib_used, not from $target/install"; exit 1 ;; esac
torch_run="$(python -c 'import torch; print(torch.__version__, torch.version.cuda, int(torch.compiled_with_cxx11_abi()))')"
if [ -f "$target/install/torch-build.txt" ] && [ "$torch_run" != "$(cat "$target/install/torch-build.txt")" ]; then
  echo "Torch/CUDA/ABI mismatch for $target: runtime '$torch_run' vs build '$(cat "$target/install/torch-build.txt")'"; exit 1
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LMP_ARGS="-k on g 1 -sf kk -pk kokkos newton on neigh half gpu/aware off"
MODEL="$(kangd3_mliap_model "$ARCH")"
EXTRA_VARS=()
