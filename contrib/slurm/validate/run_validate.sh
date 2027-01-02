#!/bin/bash
# Validate pair d3/kang inside one LAMMPS build. The reference is SevenNet's pair d3 when the
# build contains it, otherwise d3/kang in fp64.
#
#   bash run_validate.sh ENGINE [DATA]        ENGINE = mliap | sym
#
# For each D3 variant (ref, kang_fp32, kang_fp64) it runs
#   1. D3 alone,        single point
#   2. MLIP + D3,       single point
#   3. MLIP + D3,       NVE MD (DT ps per step, NSTEPS steps; default 0.001 and 500)
# and writes summary.txt (differences against ref, energy drift, timings).
# Environment (all optional): KANGD3_MLIAP_MODEL, KANGD3_SYM_MODEL, DT, NSTEPS, ELEMS, DAMP.
# Site settings (paths, modules): contrib/slurm/site.sh or $KANGD3_SITE.
set -o pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
engine=${1:?usage: run_validate.sh mliap|sym [data file]}
data=$(realpath "${2:-$here/../../../examples/al_alkane.data}")
elems=${ELEMS:-Al C H}
damp=${DAMP:-damp_bj}
dt=${DT:-0.001}
nsteps=${NSTEPS:-500}
[ -s "$data" ] || { echo "data file not found: $data"; exit 1; }

case "$engine" in
  mliap) source "$here/env_mliap.sh" ;;
  sym)   source "$here/env_sym.sh" ;;
  *) echo "ENGINE must be mliap or sym"; exit 2 ;;
esac
[ -x "$LMP_BIN" ] || { echo "LAMMPS not found: $LMP_BIN"; exit 1; }
[ -s "$MODEL" ] || { echo "model not found: $MODEL (set KANGD3_MLIAP_MODEL or KANGD3_SYM_MODEL)"; exit 1; }

run_dir=$(mktemp -d "${SLURM_SUBMIT_DIR:-$PWD}/run.$engine.$ARCH.${SLURM_JOB_ID:-manual}.XXXXXX") || exit 1
cd "$run_dir" || exit 1
{
  echo "engine=$engine arch=$ARCH partition=${SLURM_JOB_PARTITION:-none} job=${SLURM_JOB_ID:-manual} date=$(date '+%F %T')"
  echo "lammps=$(readlink -f "$LMP_BIN")"
  echo "data=$data"
  echo "model=$MODEL"
  echo "elements=$elems damping=$damp dt=$dt nsteps=$nsteps"
  echo "masses in data file (no HMR expected: Al 26.98, C 12.011, H 1.008): $(awk '/^Masses/{f=1;next} /^[A-Z]/{f=0} f&&NF>=2{printf "%s=%s ", $1, $2}' "$data")"
  echo "KANG-D3 commit=$(git -C "$repo" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
} | tee info.txt
"$LMP_BIN" -help > lammps-help.txt 2>&1 || true
grep -qw "d3/kang" lammps-help.txt || { echo "ERROR: this LAMMPS has no pair style d3/kang (install.sh + rebuild first)" | tee -a info.txt; exit 1; }

read -r -a lmp_args <<< "$LMP_ARGS"
names=(ref kang_fp32 kang_fp64)
styles=(d3 d3/kang d3/kang)
# d3/kang cutoffs in Angstrom, set to the same values as the SevenNet reference (50.2022 / 21.1671 A)
KC="cutoff 50.2021628 cn_cutoff 21.1670904"
args=("d3 9000 1600 $damp pbe" "d3/kang $damp pbe $KC timing yes" "d3/kang $damp pbe $KC precision fp64 timing yes")
if ! grep -qE '(^|[[:space:]])d3([[:space:]]|$)' lammps-help.txt; then
  styles[0]=d3/kang
  args[0]="d3/kang $damp pbe $KC precision fp64"
  echo "reference: d3/kang fp64 (this LAMMPS has no SevenNet pair d3)" | tee -a info.txt
else
  echo "reference: SevenNet pair d3" | tee -a info.txt
fi

# run_one TEST PAIRFILE VARIANT_INDEX
run_one() {
  local test=$1 pairfile=$2 k=$3
  local tag=${pairfile}_${test}_${names[$k]}
  if mpirun -np 1 "$LMP_BIN" "${lmp_args[@]}" -in "$here/$test.lmp" \
       -var here "$here" -var data "$data" -var model "$MODEL" -var elems "$elems" \
       -var pairfile "$pairfile" -var tag "$tag" -var d3name "${styles[$k]}" -var d3args "${args[$k]}" \
       -var dt "$dt" -var nsteps "$nsteps" "${EXTRA_VARS[@]}" \
       -log "log_$tag.lammps" > "screen_$tag.txt" 2>&1; then
    echo "done   $tag"
  else
    echo "FAILED $tag (see $run_dir/screen_$tag.txt)"
  fi
}

for k in 0 1 2; do run_one sp d3only  $k; done
for k in 0 1 2; do run_one sp $engine $k; done
for k in 0 1 2; do run_one md $engine $k; done

python3 "$repo/tools/report_validation.py" "$run_dir" "$engine" | tee summary.txt
mkdir -p "$repo/results"
cp summary.txt "$repo/results/validate_${engine}_${ARCH}_${SLURM_JOB_ID:-manual}.txt"
echo "summary copied to results/validate_${engine}_${ARCH}_${SLURM_JOB_ID:-manual}.txt"
