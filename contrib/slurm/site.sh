# Site configuration for the SLURM helper scripts in contrib/slurm/.
#
# Everything that depends on a particular cluster lives in this file: install locations,
# partitions, GPU architectures, modules, conda environments and model files.
# The defaults describe the cluster these scripts were written on. To use them elsewhere,
# either edit this file, or copy it and point KANGD3_SITE at the copy:
#
#   export KANGD3_SITE=$HOME/my_site.sh
#
# Every variable below can also be set in the environment before running a script; the
# value here is only used when the variable is unset.

# ---------------------------------------------------------------- locations
# Root of the LAMMPS builds.
: "${KANGD3_IF:=$HOME/lammps-interface}"
# Suffix of the new build folders (<engine>-<suffix>/<arch>) that get pair d3/kang.
: "${KANGD3_SUFFIX:=kang}"

# Existing ML-IAP source tree (already builds; it is copied, never modified).
kangd3_mliap_orig_src() { echo "${KANGD3_MLIAP_ORIG_SRC:-$KANGD3_IF/mliap/builds/$1/src}"; }
# New ML-IAP build: <dir>/src (patched copy), <dir>/install/bin/lmp
kangd3_mliap_dir()      { echo "${KANGD3_MLIAP_DIR:-$KANGD3_IF/mliap-$KANGD3_SUFFIX/$1}"; }

# Existing Symmetrix-XL folder with lammps-src/, symmetrix-src/, jit-cache/ (read only).
kangd3_sym_orig_dir()   { echo "${KANGD3_SYM_ORIG_DIR:-$KANGD3_IF/symmetrix-xl/$1}"; }
# New Symmetrix-XL build: <dir>/lammps-src (patched copy), <dir>/lammps-install/bin/lmp
kangd3_sym_dir()        { echo "${KANGD3_SYM_DIR:-$KANGD3_IF/symmetrix-xl-$KANGD3_SUFFIX/$1}"; }

# Models
kangd3_mliap_model()    { echo "${KANGD3_MLIAP_MODEL:-$KANGD3_IF/mliap/builds/$1/models/mace-mh-0-omat.model-mliap_lammps.pt}"; }
kangd3_sym_model()      { echo "${KANGD3_SYM_MODEL:-$KANGD3_IF/symmetrix-xl/models/mace-mh-0-omat.json}"; }

# ---------------------------------------------------------------- SLURM
: "${KANGD3_BUILD_PARTITION:=g1}"      # CPU partition for builds
: "${KANGD3_BUILD_CPUS:=32}"        # g1 nodes have 32 cores; the Symmetrix CUDA build took 3 h 16 min with 16
: "${KANGD3_BUILD_TIME:=08:00:00}"      # sym builds take about 12-17 min on node-local scratch (3.3-3.6 h only during the 2026-11-14 NFS slowdown); the work dir is deleted on exit, so a timeout means a full rebuild
# GPU architecture (sm89, sm86, sm120, ...) of the nodes in a GPU partition.
kangd3_arch_for_partition() {
    case "$1" in
        gpu)         echo sm89 ;;    # RTX 4090
        a6000)       echo sm86 ;;    # RTX A6000
        bw300|bw600) echo sm120 ;;   # RTX PRO 6000 Blackwell
        *) return 1 ;;
    esac
}

# ---------------------------------------------------------------- software
: "${KANGD3_MODULES:=mpi/2021.12}"                               # space separated
: "${KANGD3_CONDA_SH:=$HOME/anaconda3/etc/profile.d/conda.sh}"
: "${KANGD3_CONDA_MLIAP:=mliap}"
: "${KANGD3_CONDA_SYM:=sym}"
: "${KANGD3_CUDA_HOME:=$HOME/local/cuda-12.8}"
# Symmetrix builds read ~8,000 CUDA headers and libraries from the home NFS, which opens a file in
# 0.1-0.25 s (measured with probe-io.sbatch: 1,765 CUDA headers 240 s, a second read 269 s, no cache;
# /usr/include/c++ 0.7 ms per file). So build-cpu.sbatch unpacks CUDA from a tar onto node-local
# scratch and builds against that copy. KANGD3_CUDA_LOCAL=0 uses KANGD3_CUDA_HOME directly (old way).
: "${KANGD3_CUDA_LOCAL:=1}"
kangd3_cuda_tar() { echo "${KANGD3_CUDA_TAR:-$(dirname "$KANGD3_CUDA_HOME")/$(basename "$KANGD3_CUDA_HOME")-build.tar}"; }
: "${KANGD3_HOST_CXX:=/usr/bin/g++}"
: "${KANGD3_HOST_CC:=/usr/bin/gcc}"
# MPI settings exported at run time
: "${KANGD3_MPI_ENV:=I_MPI_FABRICS=ofi FI_PROVIDER=tcp}"

# Load modules and activate a conda environment (argument: environment name).
kangd3_load_env() {
    if command -v module >/dev/null 2>&1; then
        module purge
        local m
        for m in $KANGD3_MODULES; do module load "$m"; done
    fi
    if [ -n "$1" ]; then
        # shellcheck disable=SC1090
        source "$KANGD3_CONDA_SH"
        conda activate "$1"
    fi
    local kv
    for kv in $KANGD3_MPI_ENV; do export "$kv"; done
    export OMP_NUM_THREADS=1
}

# GPU partition assumed when a script runs outside SLURM (for kangd3_arch_for_partition).
: "${KANGD3_GPU_PARTITION_DEFAULT:=gpu}"

# Quick D3-only build (contrib/slurm/build/build-d3only.sh): base LAMMPS + MOLECULE + d3/kang.
# Source tree to copy (any LAMMPS tree with cmake/; the ML-IAP tree also brings SevenNet's d3).
kangd3_d3only_orig_src() { echo "${KANGD3_D3ONLY_ORIG_SRC:-$(kangd3_mliap_orig_src "$1")}"; }
kangd3_d3only_dir()      { echo "${KANGD3_D3ONLY_DIR:-$KANGD3_IF/d3only-$KANGD3_SUFFIX/$1}"; }
