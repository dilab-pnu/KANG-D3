# Symmetrix-XL runtime for the d3/kang build. Sourced by run_validate.sh and the benchmarks.
# Conda env, Python backend, model and JIT cache are those of the existing Symmetrix-XL
# install; only the LAMMPS binary is the new one. Paths come from contrib/slurm/site.sh.
#   LMP_BIN, KANGD3_SYM_MODEL can be set from outside to override the defaults.
_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
source "${KANGD3_SITE:-$_here/../site.sh}"
ARCH=$(kangd3_arch_for_partition "${SLURM_JOB_PARTITION:-$KANGD3_GPU_PARTITION_DEFAULT}") \
  || { echo "no GPU architecture known for partition ${SLURM_JOB_PARTITION} (edit kangd3_arch_for_partition in site.sh)"; exit 1; }
kangd3_load_env "$KANGD3_CONDA_SYM"
unset PYTHONPATH
export CUDA_HOME="$KANGD3_CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export SYMMETRIX_BACKEND=cuda12-$ARCH
export SYMMETRIX_JIT_CACHE="${SYMMETRIX_JIT_CACHE:-$(kangd3_sym_orig_dir "$ARCH")/jit-cache}"
export OPENBLAS_NUM_THREADS=1
LMP_BIN="${LMP_BIN:-$(kangd3_sym_dir "$ARCH")/lammps-install/bin/lmp}"
[ -x "$LMP_BIN" ] || { echo "Symmetrix-XL d3/kang build not found: $LMP_BIN (contrib/slurm/build/submit_build.sh sym $ARCH)"; exit 1; }
MODEL="$(kangd3_sym_model "$ARCH")"
LMP_ARGS="-k on g 1 -sf kk -pk kokkos newton on neigh half gpu/aware off"
JIT_ARGUMENTS="$(symmetrix_prepare_jit_device_artifact --model "$MODEL" --precision float32 --lammps-arguments)"
EXTRA_VARS=(-var jit_arguments "$JIT_ARGUMENTS")
