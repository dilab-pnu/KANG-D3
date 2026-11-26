#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH -t 08:00:00
#SBATCH --output=/home/polar2251/1_KANG_D3/bench-atm-final/final-atm/lmp_atm_final.%j.out
#SBATCH --error=/home/polar2251/1_KANG_D3/bench-atm-final/final-atm/lmp_atm_final.%j.err
set -euo pipefail

struct="${STRUCT:?set STRUCT=hea|slab_pe|water85}"
here=/home/polar2251/1_KANG_D3/bench-atm-final
na=$here/final-atm
nb=/home/polar2251/1_KANG_D3/bench-atm-timing/new-2body

export LD_LIBRARY_PATH="$HOME/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}"
out=$na/lmp-${struct}-$SLURM_JOB_ID
mkdir -p "$out"
cd "$out"
scontrol write batch_script "$SLURM_JOB_ID" batch.sh
git -C "$here" rev-parse HEAD > source.txt

cp -f "$nb/bench.lmp" "$na/bench.lmp.tmp.$$"
mv -f "$na/bench.lmp.tmp.$$" "$na/bench.lmp"

{
  nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv
  nvidia-smi -L
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
} > gpu.csv

builds=$HOME/lammps/builds
lmp=$builds/d3only-atm2-sm89/install/bin/lmp
sha256sum "$na/bench.lmp" "$here"/examples/*.data "$lmp" > inputs.sha256
printf 'case\texit\tpeak_mib\telapsed_s\n' > status.tsv

run_struct() {
  local st="$1" data="$2" style="$3" elems="$4" is_3d="$5" ks="$6"
  for variant in kang-fp32-atm kang-fp64-atm; do
    local prec="fp32"
    if [[ "$variant" == "kang-fp64-atm" ]]; then
      prec="fp64"
    fi
    local args="d3/kang bj pbe cutoff 50.2021628 cn_cutoff 21.1670904 precision $prec three_body yes rcut3 21.1670904"
    local limit=900
    local warm=60
    local skip_var=0
    for k in $ks; do
      if (( skip_var )); then
        printf '%s.k%s.%s\tSKIP\t-\t-\n' "$st" "$k" "$variant" >> status.tsv
        continue
      fi
      local nx=$k ny=$k nz=1
      if (( is_3d )); then nz=$k; fi
      for rep in 1 2 3; do
        local tag="${st}.k${k}.${variant}.${rep}"
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > "$tag.mem" &
        local monitor=$!
        local t0 t1 rc el el_int peak
        t0=$(date +%s.%N)
        rc=0
        timeout -k 5 "$limit" "$lmp" \
          -in "$na/bench.lmp" -var data "$data" -var atomstyle "$style" \
          -var nx "$nx" -var ny "$ny" -var nz "$nz" -var elems "$elems" \
          -var lz 0 -var d3args "$args" -var neighone 70000 -var nsteps 20 \
          -var static 1 -var warmup "$warm" -log "$tag.log" > "$tag.screen" 2>&1 || rc=$?
        t1=$(date +%s.%N)
        kill "$monitor" 2>/dev/null || true
        wait "$monitor" 2>/dev/null || true
        el=$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.2f", b-a }')
        el_int=$(awk -v e="$el" 'BEGIN { printf "%d", e }')
        peak=$(sort -n "$tag.mem" | tail -1)
        printf '%s\t%s\t%s\t%s\n' "$tag" "$rc" "${peak:-0}" "$el" >> status.tsv
        if (( rc != 0 )); then
          tail -10 "$tag.screen" || true
          skip_var=1
          break
        fi
        if (( rep == 1 )) && (( el_int > 300 )); then
          break
        fi
      done
    done
  done
}

case "$struct" in
  slab_pe) run_struct slab_pe "$here/examples/slab_pe.data" molecular "Al C H" 0 "1 2 3 4 6 8 12 16" ;;
  water85) run_struct water85 "$here/examples/water85.data" atomic "O H" 1 "1 2 3 4 6 8" ;;
  hea)     run_struct hea "$here/examples/hea_fcc_n4_256.data" atomic "Cr Mn Fe Co Ni" 1 "1 2 3 4 6 8" ;;
  *) echo "Unknown STRUCT=$struct"; exit 2 ;;
esac
echo "LMP_ATM_FINAL_DONE $struct"
