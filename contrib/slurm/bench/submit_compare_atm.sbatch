#!/bin/bash
#SBATCH --job-name=atm_compare
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
# ATM accuracy against simple-dftd3 and LASP-D3 (contrib/compare/compare_atm.py), then the figure.
#   sbatch submit_compare_atm.sbatch                  (ARCH=sm89 by default; ARCH=sm120 for bw300 ...)
# simple-dftd3 converts the tabulated radii with the CODATA Bohr radius, KANG-D3 with 0.52917726 (the
# dftd3 constant). The library for this comparison is therefore built with the CODATA value
# (-DKANGD3_PARAM_AU_TO_ANG); production builds keep the default. It goes to $out/libkangd3.so
# ($KANGD3_LIB), the python/ copy stays untouched.
cd "${SLURM_SUBMIT_DIR:?}"
here=$(pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
source "${KANGD3_SITE:-$here/../site.sh}"
kangd3_load_env "${KANGD3_CONDA_COMPARE:-$KANGD3_CONDA_MLIAP}"
export CUDA_HOME="$KANGD3_CUDA_HOME"; export PATH="$CUDA_HOME/bin:$PATH"
arch=${ARCH:-sm89}
out=$repo/results/atm_compare.${SLURM_JOB_ID:-manual}; mkdir -p "$out"
nvcc -O3 -std=c++17 --fmad=true --expt-relaxed-constexpr -arch="sm_${arch#sm}" -ccbin "$KANGD3_HOST_CXX" \
  -DKANGD3_PARAM_AU_TO_ANG=0.529177210903 -shared -Xcompiler -fPIC,-fopenmp \
  -I "$repo/src" -I "$repo/lib" "$repo/lib/kangd3_capi.cu" -o "$out/libkangd3.so" || exit 1
export KANGD3_LIB="$out/libkangd3.so" PYTHONPATH="$repo/python"
: "${LASPD3_LIB:=${KANGD3_LASPD3_DIR:-$KANGD3_IF/external/LASP-D3}/libd3.so}"; export LASPD3_LIB
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} OMP_STACKSIZE=512M
ulimit -s unlimited 2>/dev/null || true
python3 "$repo/contrib/compare/compare_atm.py" --out "$out/atm_compare.txt" --json "$out/atm_compare.json" "$@"
echo "results in $out (python3 contrib/compare/plot_atm.py $out/atm_compare.json fig.png)"
