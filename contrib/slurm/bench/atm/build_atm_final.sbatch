#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH -t 01:30:00
#SBATCH --output=/home/polar2251/1_KANG_D3/bench-atm-final/final-atm/build.%j.out
#SBATCH --error=/home/polar2251/1_KANG_D3/bench-atm-final/final-atm/build.%j.err
set -eo pipefail

cd "$HOME/1_KANG_D3/bench-atm-final"
KANGD3_D3ONLY_DIR="$HOME/lammps/builds/d3only-atm2-sm89" \
  KANGD3_NO_FMAD=1 \
  bash contrib/slurm/build/build-d3only.sh sm89
bash contrib/slurm/build/build-lib.sh sm89
echo "BUILD_ALL_DONE"
