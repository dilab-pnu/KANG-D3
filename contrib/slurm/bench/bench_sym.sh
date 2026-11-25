#!/bin/bash
# Symmetrix (MACE float32) + D3 over system size: MLIP alone, + SevenNet d3, + d3/kang fp32.
#   bash bench_sym.sh            (inside a GPU job; see submit_bench.sbatch)
# Size ladder k = 1 2 3 4 6 8 12 16 24 32 48 64 (all scripts); every structure stops near 100k atoms here.
# Env (optional): STRUCT (slab | hea | water, default slab): slab = slab_pe.data replicated k x k x 1 (440 atoms/cell),
#                   hea = hea_fcc_n4_256.data k x k x k (256), water = water85.data k x k x k (255),
#                 SIZES (k values; defaults slab "1 2 3 4 6 8 12 16", hea "1 2 3 4 6 8", water "1 2 3 4 6 8"),
#                 NSTEPS (20), TLIMIT (seconds per run, 1200),
#                 VARIANTS (default "0 1 2 3" = MLIP alone, + d3, + d3/kang thread, + d3/kang block).
set -o pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
source "$here/../validate/env_sym.sh"
read -r -a lmp_args <<< "$LMP_ARGS"
struct=${STRUCT:-slab}
case $struct in
  slab)  data=$here/../../../examples/slab_pe.data;        elems="Al C H";         nzmode=one;  defsizes="1 2 3 4 6 8 12 16" ;;
  hea)   data=$here/../../../examples/hea_fcc_n4_256.data; elems="Cr Mn Fe Co Ni"; nzmode=same; defsizes="1 2 3 4 6 8" ;;
  water) data=$here/../../../examples/water85.data;        elems="O H";           nzmode=same; defsizes="1 2 3 4 6 8" ;;
  *) echo "STRUCT must be slab, hea or water"; exit 1 ;;
esac
sizes=${SIZES:-$defsizes}
nsteps=${NSTEPS:-20}
tlimit=${TLIMIT:-1200}
names=(mlip mlip+d3 mlip+kang_thread mlip+kang_block mlip+kang_auto)
pairfiles=(symonly sym sym sym sym)
d3names=(none d3 d3/kang d3/kang d3/kang)
# d3/kang cutoffs in Angstrom, set to the same values as the SevenNet reference (50.2022 / 21.1671 A)
source "$here/atm_options.sh"
args=("" "d3 9000 1600 damp_bj pbe" "d3/kang bj pbe $KC kernel thread timing yes" "d3/kang bj pbe $KC kernel block timing yes" "d3/kang bj pbe $KC timing yes")

run_dir=$(mktemp -d "${SLURM_SUBMIT_DIR:-$PWD}/benchsym.$ARCH.${SLURM_JOB_ID:-manual}.XXXXXX")
cd "$run_dir"
{ echo "atm=$atm rcut3=$rcut3"
  echo "struct=$struct engine=sym arch=$ARCH job=${SLURM_JOB_ID:-manual} date=$(date '+%F %T') nsteps=$nsteps"
  echo "lammps=$(readlink -f "$LMP_BIN")"
  echo "model=$MODEL"
  echo "KANG-D3 commit=$(git -C "$repo" rev-parse --short HEAD 2>/dev/null)"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } | tee info.txt
echo "baseline_mem_MiB=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" >> info.txt

has_ref=0
lmp_help=$("$LMP_BIN" -help 2>/dev/null || true)   # read once: grep -q on a pipe + pipefail = false negatives
grep -qE '(^|[[:space:]])d3([[:space:]]|$)' <<< "$lmp_help" && has_ref=1
[ $has_ref = 1 ] || echo "no SevenNet pair d3 in this build: variant mlip+d3 skipped" | tee -a info.txt
for n in $sizes; do
  for k in ${VARIANTS:-0 1 2 3 4}; do
    [ "$k" = 1 ] && [ $has_ref = 0 ] && continue
    tag=n${n}_${names[$k]}
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > mem_$tag.txt &
    mon=$!
    start=$(date +%s.%N)
    timeout "$tlimit" mpirun -np 1 "$LMP_BIN" "${lmp_args[@]}" -in "$here/bench_sym.lmp" \
      -var here "$here" -var data "$data" -var nx "$n" -var ny "$n" -var nz "$([ $nzmode = one ] && echo 1 || echo $n)" -var elems "$elems" \
      -var model "$MODEL" -var pairfile "${pairfiles[$k]}" -var d3name "${d3names[$k]}" \
      -var d3args "${args[$k]}" -var nsteps "$nsteps" "${EXTRA_VARS[@]}" \
      -log log_$tag.lammps > screen_$tag.txt 2>&1
    rc=$?
    end=$(date +%s.%N)
    kill $mon 2>/dev/null; wait $mon 2>/dev/null
    echo "$tag rc=$rc wall=$(python3 -c "print(round($end-$start,1))")" | tee -a status.txt
  done
done
python3 "$repo/tools/report_bench.py" "$run_dir" | tee summary.txt
mkdir -p "$repo/results"
cp summary.txt "$repo/results/bench_sym_${struct}_${ARCH}_${atm_tag}_${SLURM_JOB_ID:-manual}.txt"
echo "summary copied to results/bench_sym_${struct}_${ARCH}_${atm_tag}_${SLURM_JOB_ID:-manual}.txt"
