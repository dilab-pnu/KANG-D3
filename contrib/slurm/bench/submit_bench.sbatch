#!/bin/bash
#SBATCH --job-name=d3_bench
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6          # CPU cores for the LAMMPS dispersion/d3 (CPU) comparison
#SBATCH --time=06:00:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
# Submit from contrib/slurm/bench/:
#   sbatch submit_bench.sbatch          D3 alone (d3 vs d3/kang)   STRUCT=slab|hea|water, SIZES="..." select structure and sizes
#   sbatch submit_bench.sbatch sym      Symmetrix MACE alone / + d3 / + d3/kang
#   sizes: SIZES="1 2 4 8" sbatch submit_bench.sbatch [sym]
cd "${SLURM_SUBMIT_DIR:?}"
case "${1:-d3}" in
  sym) exec bash ./bench_sym.sh ;;
  *)   exec bash ./bench_d3.sh ;;
esac
