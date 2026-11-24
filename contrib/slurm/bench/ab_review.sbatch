#!/bin/bash
#SBATCH --job-name=d3_abrev
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --output=%x.%j.out
#SBATCH --error=%x.%j.err
# A/B test of the code review changes: lmp_before_review (old) against lmp (new), same inputs.
# 1) slab 4x4 (16,032 atoms): 30 steps of NVE MD, thermo every 10 steps (energy and virial only there)
# 2) fcc Al 16x16x16 (16,384 atoms): same
# Submit from contrib/slurm/bench/:  sbatch ab_review.sbatch
here=${SLURM_SUBMIT_DIR:?}
source "$here/../validate/env_d3only.sh"
bdir=$(dirname "$LMP_BIN")
data=$here/../../../examples/al_slab_hydrocarbon.data
out=$here/ab_review.${SLURM_JOB_ID:-manual}
mkdir -p "$out"; cd "$out"

cat > in.slab <<'EOF'
units metal
boundary p p p
atom_style molecular
atom_modify map yes
read_data ${data}
replicate 4 4 1
pair_style d3/kang bj pbe cutoff 50.2022 cn_cutoff 21.1671 timing yes
pair_coeff * * Al C H
neighbor 2.0 bin
velocity all create 300 4928 loop geom
fix 1 all nve
timestep 0.001
thermo 10
thermo_style custom step pe press pxx pyy pzz pxy
thermo_modify format float %.12g
run 30
EOF
cat > in.fcc <<'EOF'
units metal
boundary p p p
atom_modify map yes
lattice fcc 4.05
region box block 0 16 0 16 0 16
create_box 1 box
create_atoms 1 box
mass 1 26.98
pair_style d3/kang bj pbe cutoff 50.2022 cn_cutoff 21.1671 timing yes
pair_coeff * * Al
neighbor 2.0 bin
velocity all create 300 4928 loop geom
fix 1 all nve
timestep 0.001
thermo 10
thermo_style custom step pe press pxx pyy pzz pxy
thermo_modify format float %.12g
run 30
EOF

for case in slab fcc; do
  for tag in before new; do
    if [ $tag = before ]; then bin=$bdir/lmp_before_review; else bin=$bdir/lmp; fi
    timeout 900 "$bin" -in in.$case -var data "$data" -log log_${case}_$tag.lammps > screen_${case}_$tag.txt 2>&1
    echo "$case $tag rc=$? $(grep 'Loop time' screen_${case}_$tag.txt | cut -c1-60)" | tee -a summary.txt
    grep -E "total .* ms per call|host cell list" screen_${case}_$tag.txt | head -n 2 | tee -a summary.txt
  done
  # thermo rows (step 0 .. 30) must be identical
  grep -E "^ +[0-9]+ +-?[0-9]" screen_${case}_before.txt > th_${case}_before.txt
  grep -E "^ +[0-9]+ +-?[0-9]" screen_${case}_new.txt > th_${case}_new.txt
  if diff -q th_${case}_before.txt th_${case}_new.txt > /dev/null; then echo "$case thermo identical ($(wc -l < th_${case}_new.txt) rows)" | tee -a summary.txt
  else echo "$case thermo DIFFERENT" | tee -a summary.txt; diff th_${case}_before.txt th_${case}_new.txt | head -n 8 | tee -a summary.txt; fi
done
