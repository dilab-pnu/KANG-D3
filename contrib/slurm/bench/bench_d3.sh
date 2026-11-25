#!/bin/bash
# D3 alone over system size: SevenNet d3 (GPU, if the build has it) vs d3/kang fp32 (thread / block / auto).
#   bash bench_d3.sh            (inside a GPU job; see submit_bench.sbatch)
# Size ladder k = 1 2 3 4 6 8 12 16 24 32 48 64 (all benchmark scripts).
# Env (optional): STRUCT (slab | hea | water, default slab): slab = slab_pe.data replicated k x k x 1 (440 atoms/cell),
#                   hea = hea_fcc_n4_256.data k x k x k (256), water = water85.data k x k x k (255),
#                 SIZES (k values; defaults slab "1 2 3 4 6 8 12 16 24 32 48", hea/water "1 2 3 4 6 8 12 16"; about 1M atoms at most),
#                 NSTEPS (20), TLIMIT (seconds per run, 1200), STATIC (1 = atoms fixed, default),
#                 VARIANTS (default "0 1 2 3" = SevenNet d3, d3/kang thread, block, auto).
set -o pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
source "$here/../validate/env_d3only.sh"
struct=${STRUCT:-slab}
case $struct in
  slab)  data=$here/../../../examples/slab_pe.data;        elems="Al C H";         nzmode=one;  defsizes="1 2 3 4 6 8 12 16 24 32 48" ;;
  hea)   data=$here/../../../examples/hea_fcc_n4_256.data; elems="Cr Mn Fe Co Ni"; nzmode=same; defsizes="1 2 3 4 6 8 12 16" ;;
  water) data=$here/../../../examples/water85.data;        elems="O H";           nzmode=same; defsizes="1 2 3 4 6 8 12 16" ;;
  *) echo "STRUCT must be slab, hea or water"; exit 1 ;;
esac
data=$(realpath "${DATA:-$data}") || exit 1
atomstyle=$(awk '$1 == "Atoms" && $2 == "#" {print $3; exit}' "$data")
case $atomstyle in
  atomic|molecular) ;;
  *) echo "Expected Atoms # atomic or molecular in $data" >&2; exit 1 ;;
esac
sizes=${SIZES:-$defsizes}
nsteps=${NSTEPS:-20}
tlimit=${TLIMIT:-1200}
names=(ref kang_thread kang_block kang_auto)
# d3/kang cutoffs in Angstrom, set to the same values as the SevenNet reference (50.2022 / 21.1671 A)
source "$here/atm_options.sh"
timing=${TIMING:-yes}
args=("d3 9000 1600 damp_bj pbe" "d3/kang bj pbe $KC kernel thread timing $timing" "d3/kang bj pbe $KC kernel block timing $timing" "d3/kang bj pbe $KC timing $timing")

run_dir=$(mktemp -d "${SLURM_SUBMIT_DIR:-$PWD}/benchd3.$ARCH.${SLURM_JOB_ID:-manual}.XXXXXX")
cd "$run_dir"
{ echo "atm=$atm rcut3=$rcut3"
  echo "struct=$struct engine=d3only arch=$ARCH job=${SLURM_JOB_ID:-manual} date=$(date '+%F %T') nsteps=$nsteps"
  echo "input=$data warmup=${WARMUP:-0} timing=$timing"
  sha256sum "$data"
  echo "lammps=$(readlink -f "$LMP_BIN")"
  echo "KANG-D3 commit=$(git -C "$repo" rev-parse --short HEAD 2>/dev/null)  $(git -C "$repo" status --short src/ 2>/dev/null | tr '\n' ' ')"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } | tee info.txt
echo "baseline_mem_MiB=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" >> info.txt

has_ref=0
lmp_help=$("$LMP_BIN" -help 2>/dev/null || true)   # read once: grep -q on a pipe + pipefail = false negatives
grep -qE '(^|[[:space:]])d3([[:space:]]|$)' <<< "$lmp_help" && has_ref=1
[ $has_ref = 1 ] || echo "no SevenNet pair d3 in this build: variant ref skipped" | tee -a info.txt
for n in $sizes; do
  nz=$n; [ $nzmode = one ] && nz=1
  for k in ${VARIANTS:-0 1 2 3}; do
    [ "$k" = 0 ] && [ $has_ref = 0 ] && continue
    tag=n${n}_${names[$k]}
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > mem_$tag.txt &
    mon=$!
    start=$(date +%s.%N)
    timeout "$tlimit" "$LMP_BIN" -in "$here/bench.lmp" \
      -var atomstyle "$atomstyle" -var warmup "${WARMUP:-0}" -var data "$data" -var nx "$n" -var ny "$n" -var nz "$nz" -var elems "$elems" -var lz 0 \
      -var d3args "${args[$k]}" -var nsteps "$nsteps" -var static "${STATIC:-1}" \
      -log log_$tag.lammps > screen_$tag.txt 2>&1
    rc=$?
    end=$(date +%s.%N)
    kill $mon 2>/dev/null; wait $mon 2>/dev/null
    echo "$tag rc=$rc wall=$(python3 -c "print(round($end-$start,1))")" | tee -a status.txt
  done
done
python3 "$repo/tools/report_bench.py" "$run_dir" | tee summary.txt
mkdir -p "$repo/results"
cp summary.txt "$repo/results/bench_d3_${struct}_${ARCH}_${atm_tag}_${SLURM_JOB_ID:-manual}.txt"
echo "summary copied to results/bench_d3_${struct}_${ARCH}_${atm_tag}_${SLURM_JOB_ID:-manual}.txt"
