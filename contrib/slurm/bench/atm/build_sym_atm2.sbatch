#!/bin/bash
#SBATCH -p g1,g2
#SBATCH --exclude=n008
#SBATCH -c 32
#SBATCH -t 02:00:00
#SBATCH --job-name=sym-atm2-sm89
#SBATCH --output=/home/polar2251/1_KANG_D3/bench-atm-final/final-atm/build_sym_atm2.%j.out
#SBATCH --error=/home/polar2251/1_KANG_D3/bench-atm-final/final-atm/build_sym_atm2.%j.err
set -euo pipefail

arch=sm89
L=$HOME/lammps
R=$HOME/1_KANG_D3/bench-atm-final
export KANGD3_SITE="$L/site.sh"
export KANGD3_SYM_DIR="$L/builds/sym-0.1.2-atm2-$arch"
source "$KANGD3_SITE"

scratch="${SLURM_TMPDIR:-/tmp}"
work="$(mktemp -d "$scratch/symatm2-$arch-${SLURM_JOB_ID:-x}.XXXXXX")"
trap 'rm -rf -- "$work"' EXIT
echo "== $(date) sym-atm2 $arch on $(hostname), scratch $work =="
echo "R commit: $(git -C "$R" rev-parse HEAD)"

tar -xf "$L/src/src.tar" -C "$work"
tar -xf "$(kangd3_cuda_tar)" -C "$work"
export KANGD3_CUDA_HOME="$work/$(basename "$KANGD3_CUDA_HOME")"
export KANGD3_CUDA_LOCAL_ACTIVE=1
mkdir -p "$work/tmp"
export TMPDIR="$work/tmp"
export JOBS="${SLURM_CPUS_PER_TASK:-$KANGD3_BUILD_CPUS}"
mkdir -p "$KANGD3_SYM_DIR"

bash "$R/install.sh" "$work/lammps-src"
bash "$R/contrib/slurm/build/build-sym.sh" "$arch" "$work"
git -C "$R" rev-parse HEAD > "$KANGD3_SYM_DIR/kangd3_commit.txt"
echo "== $(date) sym-atm2 done =="
