#!/bin/bash
# Symmetrix (MACE float32) + D3 over system size: MLIP alone, + SevenNet d3, + d3/kang fp32.
#   bash bench_sym.sh            (inside a GPU job; see submit_bench.sbatch)
# Env (optional): SIZES (nx=ny replication of examples/al_slab_hydrocarbon.data, default "1 2 3 4 5 6 8 10"),
#                 NSTEPS (20), TLIMIT (seconds per run, 1200),
#                 VARIANTS (default "0 1 2 3" = MLIP alone, + d3, + d3/kang thread, + d3/kang block).
set -o pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
source "$here/../validate/env_sym.sh"
read -r -a lmp_args <<< "$LMP_ARGS"
data=$here/../../../examples/al_slab_hydrocarbon.data
sizes=${SIZES:-1 2 3 4 5 6 8 10}
nsteps=${NSTEPS:-20}
tlimit=${TLIMIT:-1200}
names=(mlip mlip+d3 mlip+kang_thread mlip+kang_block mlip+kang_auto)
pairfiles=(symonly sym sym sym sym)
d3names=(none d3 d3/kang d3/kang d3/kang)
# d3/kang cutoffs in Angstrom, set to the same values as the SevenNet reference (50.2022 / 21.1671 A)
KC="cutoff 50.2021628 cn_cutoff 21.1670904"
args=("" "d3 9000 1600 damp_bj pbe" "d3/kang bj pbe $KC kernel thread timing yes" "d3/kang bj pbe $KC kernel block timing yes" "d3/kang bj pbe $KC timing yes")

run_dir=$(mktemp -d "${SLURM_SUBMIT_DIR:-$PWD}/benchsym.$ARCH.${SLURM_JOB_ID:-manual}.XXXXXX")
cd "$run_dir"
{ echo "engine=sym arch=$ARCH job=${SLURM_JOB_ID:-manual} date=$(date '+%F %T') nsteps=$nsteps"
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
      -var here "$here" -var data "$data" -var nx "$n" -var ny "$n" -var elems "Al C H" \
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
cp summary.txt "$repo/results/bench_sym_${ARCH}_${SLURM_JOB_ID:-manual}.txt"
echo "summary copied to results/bench_sym_${ARCH}_${SLURM_JOB_ID:-manual}.txt"
