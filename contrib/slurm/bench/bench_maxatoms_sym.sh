#!/bin/bash
# Largest system MACE (Symmetrix, fp32) + d3/kang fp32 can run: replicate the slab n x n x 1, NVE, n grows until a run fails.
#   sbatch --partition=bw300 submit_maxatoms_sym.sbatch      (NS="2 4 ..." to change the sizes)
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
BENCH_ENGINE=sym; source "$here/../validate/env_sym.sh"
read -r -a lmp_args <<< "$LMP_ARGS"
data0=${DATA:-$here/../../../examples/slab_pe.data}   # 440 atoms, 11.455 x 14.881 x 160 A, Al(111) 6 layers fixed, amorphous polyethylene
NS=${NS:-16 24 32 48 64}
source "$here/atm_options.sh"
out=maxatoms_sym.$atm_tag.$ARCH.${SLURM_JOB_ID:-manual}; mkdir -p $out; cd $out
{ echo "atm=$atm rcut3=$rcut3"
  echo "arch=$ARCH job=${SLURM_JOB_ID:-manual} $(date +%F_%T) commit=$(git -C $here rev-parse --short HEAD) model=$MODEL"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } | tee info.txt
# 1) short NVT with MACE (Al fixed, hydrocarbons at 300 K, EQ_STEPS x 1 fs), 2) replicate the result
mpirun -np 1 "$LMP_BIN" "${lmp_args[@]}" -in $here/in.equil.lmp -var here $here -var data $data0 -var out $PWD/equil.data \
  -var elems "Al C H" -var model "$MODEL" -var d3name d3/kang -var d3args "d3/kang bj pbe $KC" -var nsteps ${EQ_STEPS:-2000} \
  "${EXTRA_VARS[@]}" -log log_equil.lammps > screen_equil.txt 2>&1
[ -s equil.data ] || { echo "equilibration failed"; tail -5 screen_equil.txt; exit 1; }
grep -E "^ +(0|500|1000|1500|2000) " screen_equil.txt | tee -a info.txt
data=$PWD/equil.data
printf "%-5s %-10s %-8s %-10s %s\n" n atoms status ms_per_step peak_MiB | tee summary.txt
for n in $NS; do
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > mem_$n.txt & mon=$!
  timeout 3000 mpirun -np 1 "$LMP_BIN" "${lmp_args[@]}" -in $here/bench_sym.lmp -var here $here -var data $data -var nx $n -var ny $n \
    -var elems "Al C H" -var model "$MODEL" -var pairfile sym -var d3name d3/kang -var d3args "d3/kang bj pbe $KC" -var nsteps 10 \
    "${EXTRA_VARS[@]}" -log log_$n.lammps > screen_$n.txt 2>&1
  rc=$?; kill $mon 2>/dev/null; wait $mon 2>/dev/null
  atoms=$((n*n*440)); peak=$(sort -n mem_$n.txt | tail -1)
  if [ $rc = 0 ] && grep -q "Total wall time" screen_$n.txt; then
    ms=$(grep -E "^Loop time" screen_$n.txt | tail -1 | awk "{printf \"%.1f\", \$4/10*1000}"); st=ok
  else ms=-; st=FAIL; fi
  printf "%-5s %-10s %-8s %-10s %s\n" $n $atoms $st $ms $peak | tee -a summary.txt
  [ $st = FAIL ] && { grep -iE "error|out of memory|killed" screen_$n.txt | head -3; break; }
done
