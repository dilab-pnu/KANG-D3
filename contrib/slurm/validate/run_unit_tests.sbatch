#!/bin/bash
#SBATCH --job-name=d3_unit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:40:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
# CPU unit tests (test/run_tests.py): the worker kernels of d3/kang against simple-dftd3 for
# zero, BJ, zerom and bjm damping. Needs the conda env with the dftd3 package (KANGD3_CONDA_COMPARE).
#   sbatch -p <cpu partition> run_unit_tests.sbatch
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}" || exit 1
here=$(pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
source "${KANGD3_SITE:-$here/../site.sh}"
kangd3_load_env "${KANGD3_CONDA_COMPARE:-d3cmp}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
mkdir -p "$repo/results"
cd "$repo/test" || exit 1
python3 run_tests.py 2>&1 | tee "$repo/results/unit_tests_${SLURM_JOB_ID:-manual}.txt"
