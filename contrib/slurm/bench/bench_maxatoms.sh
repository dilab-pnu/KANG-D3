#!/bin/bash
# Largest system d3/kang fp32 can run: replicate the HEA cube n x n x n with growing n until a run fails.
#   sbatch --partition=bw300 submit_maxatoms.sbatch      (NS="29 40 ..." to change the sizes)
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
source "$here/../validate/env_d3only.sh"
data=${DATA:-$here/../../../examples/hea_fcc_n4_256.data}   # fcc CrMnFeCoNi, 256 atoms, 14.4 A cube
NS=${NS:-16 24 32 48 64 96}
source "$here/atm_options.sh"
out=maxatoms.$atm_tag.$ARCH.${SLURM_JOB_ID:-manual}; mkdir -p $out; cd $out
{ echo "atm=$atm rcut3=$rcut3"
  echo "arch=$ARCH job=${SLURM_JOB_ID:-manual} $(date +%F_%T) commit=$(git -C $here rev-parse --short HEAD)"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } | tee info.txt
printf "%-5s %-10s %-8s %-10s %s\n" n atoms status ms_per_step peak_MiB | tee summary.txt
for n in $NS; do
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > mem_$n.txt & mon=$!
  timeout 3000 "$LMP_BIN" -in $here/in.maxatoms.lmp -var data $data -var n $n -var elems "Cr Mn Fe Co Ni" \
    -var d3args "d3/kang bj pbe $KC timing yes" -var nsteps 5 -log log_$n.lammps > screen_$n.txt 2>&1
  rc=$?; kill $mon 2>/dev/null; wait $mon 2>/dev/null
  atoms=$((n*n*n*${ATOMS_PER_CELL:-256})); peak=$(sort -n mem_$n.txt | tail -1)
  if [ $rc = 0 ] && grep -q "Total wall time" screen_$n.txt; then
    ms=$(grep -E "^Loop time" screen_$n.txt | tail -1 | awk "{printf \"%.1f\", \$4/5*1000}"); st=ok
  else ms=-; st=FAIL; fi
  printf "%-5s %-10s %-8s %-10s %s\n" $n $atoms $st $ms $peak | tee -a summary.txt
  [ $st = FAIL ] && { grep -iE "error|out of memory|killed" screen_$n.txt | head -3; break; }
done
