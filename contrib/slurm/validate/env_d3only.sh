# Runtime environment of the quick D3-only build (build/build-d3only.sh). Used by the D3-alone
# benchmark (BENCH_ENGINE=d3only, the default when this build exists).
_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
source "${KANGD3_SITE:-$_here/../site.sh}"
ARCH=$(kangd3_arch_for_partition "${SLURM_JOB_PARTITION:-$KANGD3_GPU_PARTITION_DEFAULT}") \
  || { echo "no GPU architecture known for partition ${SLURM_JOB_PARTITION} (edit kangd3_arch_for_partition in site.sh)"; exit 1; }
kangd3_load_env ""
export CUDA_HOME="$KANGD3_CUDA_HOME"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
LMP_BIN="${LMP_BIN:-$(kangd3_d3only_dir "$ARCH")/install/bin/lmp}"
[ -x "$LMP_BIN" ] || { echo "D3-only build not found: $LMP_BIN (contrib/slurm/build/build-d3only.sh $ARCH)"; exit 1; }
LMP_ARGS=""
MODEL=""
EXTRA_VARS=()
