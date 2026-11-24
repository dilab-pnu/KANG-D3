#!/bin/bash
#SBATCH --job-name=d3_maxatoms_sym
#SBATCH --partition=bw300
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --output=%x.%j.out
cd "${SLURM_SUBMIT_DIR:?}"
exec bash ./bench_maxatoms_sym.sh
