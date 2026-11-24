#!/bin/bash
#SBATCH --job-name=kangd3_validate
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
#
# Submit from the validate/ directory:
#   sbatch submit.sbatch mliap [data file]
#   sbatch submit.sbatch sym   [data file]
# Builds: contrib/slurm/build/submit_build.sh; paths from contrib/slurm/site.sh.
# Other GPUs: add  --partition=bw300,bw600  or  --partition=a6000  to sbatch.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the validate directory}"
exec bash ./run_validate.sh "$@"
