# shellcheck shell=bash
# Site configuration for Slurm build and validation scripts in contrib/slurm/.
# Override any variable in the environment, or copy this file and set KANGD3_SITE.

# Locations
: "${KANGD3_LMP:=$HOME/lammps}"
: "${KANGD3_LMP_BASE:=${KANGD3_IF:-$KANGD3_LMP}}"

kangd3_mliap_orig_src() { echo "${KANGD3_MLIAP_ORIG_SRC:-$KANGD3_LMP_BASE/mliap/builds/$1/src}"; }
kangd3_mliap_dir()      { echo "${KANGD3_MLIAP_DIR:-$KANGD3_LMP/builds/mliap-$1}"; }
kangd3_sym_orig_dir()   { echo "${KANGD3_SYM_ORIG_DIR:-$KANGD3_LMP/builds/sym-${KANGD3_SYM_VER:-0.1.2}-$1}"; }
kangd3_sym_dir()        { echo "${KANGD3_SYM_DIR:-$KANGD3_LMP/builds/sym-kang-${KANGD3_SYM_VER:-0.2.0}-$1}"; }

# Models
kangd3_mliap_model()    { echo "${KANGD3_MLIAP_MODEL:-$KANGD3_LMP/models/mace-mh-0-omat-mliap-f32.pt}"; }
kangd3_sym_model()      { echo "${KANGD3_SYM_MODEL:-$KANGD3_LMP/models/mace-mh-0-omat.json}"; }

# SLURM build settings
: "${KANGD3_BUILD_PARTITION:=cpu}"
: "${KANGD3_BUILD_CPUS:=16}"
: "${KANGD3_BUILD_TIME:=08:00:00}"

kangd3_arch_for_partition() {
    case "$1" in
        gpu)         echo sm89 ;;
        a6000)       echo sm86 ;;
        bw300|bw600) echo sm120 ;;
        *) return 1 ;;
    esac
}

# Toolchain and runtime environment
: "${KANGD3_MODULES:=}"
: "${KANGD3_CONDA_SH:=$HOME/anaconda3/etc/profile.d/conda.sh}"
: "${KANGD3_CONDA_MLIAP:=mace}"
: "${KANGD3_CONDA_SYM:=mace}"
: "${KANGD3_CONDA_COMPARE:=d3cmp}"
: "${KANGD3_CUDA_HOME:=${CUDA_HOME:-/usr/local/cuda}}"
# 1 = unpack CUDA archive to node-local scratch for Symmetrix-XL builds
: "${KANGD3_CUDA_LOCAL:=0}"
kangd3_cuda_tar() { echo "${KANGD3_CUDA_TAR:-$(dirname "$KANGD3_CUDA_HOME")/$(basename "$KANGD3_CUDA_HOME")-build.tar}"; }
: "${KANGD3_HOST_CXX:=/usr/bin/g++}"
: "${KANGD3_HOST_CC:=/usr/bin/gcc}"
: "${KANGD3_MPI_ENV:=}"

kangd3_load_env() {
    if command -v module >/dev/null 2>&1 && [ -n "$KANGD3_MODULES" ]; then
        module purge
        local m
        for m in $KANGD3_MODULES; do module load "$m"; done
    fi
    if [ -n "$1" ] && [ -f "$KANGD3_CONDA_SH" ]; then
        # shellcheck disable=SC1090
        source "$KANGD3_CONDA_SH"
        conda activate "$1"
    fi
    local kv
    for kv in $KANGD3_MPI_ENV; do export "${kv?}"; done
    export OMP_NUM_THREADS=1
}

: "${KANGD3_GPU_PARTITION_DEFAULT:=gpu}"

kangd3_d3only_orig_src() { echo "${KANGD3_D3ONLY_ORIG_SRC:-$KANGD3_LMP}"; }
kangd3_d3only_dir()      { echo "${KANGD3_D3ONLY_DIR:-$KANGD3_LMP/builds/d3only-$1}"; }
