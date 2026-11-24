#!/bin/bash
#SBATCH --job-name=d3_reprorev
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
# Is the slab thermo reproducible run to run? Same binary twice (old twice, new twice), same input as ab_review.
here=${SLURM_SUBMIT_DIR:?}
source "$here/../validate/env_d3only.sh"
bdir=$(dirname "$LMP_BIN")
data=$here/../../../examples/al_slab_hydrocarbon.data
out=$here/ab_repro_rev.${SLURM_JOB_ID:-manual}
mkdir -p "$out"; cd "$out"
cp "$here/ab_review.8222/in.slab" .
for tag in new before; do
  if [ $tag = before ]; then bin=$bdir/lmp_before_review; else bin=$bdir/lmp; fi
  for rep in 1 2; do
    timeout 600 "$bin" -in in.slab -var data "$data" -log log_${tag}_$rep.lammps > screen_${tag}_$rep.txt 2>&1
    grep -E "^ +[0-9]+ +-?[0-9]" screen_${tag}_$rep.txt > th_${tag}_$rep.txt
  done
  if diff -q th_${tag}_1.txt th_${tag}_2.txt > /dev/null; then echo "$tag run1 == run2 (identical)" | tee -a summary.txt
  else echo "$tag run1 != run2" | tee -a summary.txt; diff th_${tag}_1.txt th_${tag}_2.txt | head -n 6 | tee -a summary.txt; fi
done
diff -q th_before_1.txt th_new_1.txt > /dev/null && echo "before == new" | tee -a summary.txt || echo "before != new" | tee -a summary.txt
