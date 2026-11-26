#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH -t 08:00:00
#SBATCH --output=/home/polar2251/1_KANG_D3/bench-atm-final/final-atm/mace-coupling/mace_%x.%j.out
#SBATCH --error=/home/polar2251/1_KANG_D3/bench-atm-final/final-atm/mace-coupling/mace_%x.%j.err
set -euo pipefail

# Passed via environment: MODES="symonly two" or "two_k1 atm", LMP_VARIANT="sym-0.1.2-atm-sm89" or "sym-0.1.2-atm2-sm89"
modes="${MODES:?set MODES}"
variant="${LMP_VARIANT:?set LMP_VARIANT}"
tag_label="${TAG_LABEL:?set TAG_LABEL}"

here=/home/polar2251/1_KANG_D3/bench-atm-final
mc=$here/final-atm/mace-coupling
out=$mc/run-${tag_label}-$SLURM_JOB_ID
mkdir -p "$out"
cd "$out"
scontrol write batch_script "$SLURM_JOB_ID" batch.sh
git -C "$here" rev-parse HEAD > source.txt

source "$HOME/lammps/site.sh"
kangd3_load_env "$KANGD3_CONDA_SYM"
unset PYTHONPATH
export CUDA_HOME="$KANGD3_CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export SYMMETRIX_BACKEND=cuda12-sm89
export SYMMETRIX_JIT_CACHE="/tmp/sym-jit-$SLURM_JOB_ID"
mkdir -p "$SYMMETRIX_JIT_CACHE"

lmp="$HOME/lammps/builds/$variant/lammps-install/bin/lmp"
model="$HOME/lammps/models/mace-mpa-0-medium.json"
[ -x "$lmp" ] || { echo "Missing lmp: $lmp"; exit 2; }
[ -f "$model" ] || { echo "Missing model: $model"; exit 2; }

jit=$(symmetrix_prepare_jit_device_artifact --model "$model" --precision float32 --lammps-arguments)
bench_dir=$here/contrib/slurm/bench

{
  nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv
  nvidia-smi -L
  echo "lmp=$lmp"
  echo "model=$model"
} > gpu.csv
sha256sum "$model" "$lmp" "$here"/examples/*.data > inputs.sha256

cat > md.in <<'EOF'
units metal
atom_style ${atomstyle}
atom_modify map yes
read_data ${data}
replicate ${nx} ${ny} ${nz}
newton on
include ${here}/pair_${pairfile}.in
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
comm_modify cutoff 14.0
velocity all create 300 4321 mom yes rot no dist gaussian
fix int all nve
timestep 0.001
thermo_style custom step temp pe ke etotal press
thermo_modify norm no format float %.12g
thermo 50
run 60
run 100
run 100
run 100
EOF

printf 'struct\tmode\tk\texit\tpeak_mib\telapsed_s\n' > status.tsv

run_case() {
  local st="$1" data="$2" style="$3" elems="$4" is_3d="$5" k="$6" mode="$7"
  local nx=$k ny=$k nz=1
  if (( is_3d )); then nz=$k; fi
  local pairfile="sym"
  local d3name="d3/kang"
  local d3args="d3/kang bj pbe cutoff 50.2021628 cn_cutoff 21.1670904"
  if [[ "$mode" == "symonly" ]]; then
    pairfile="symonly"
    d3name="none"
    d3args=""
  elif [[ "$mode" == "atm" ]]; then
    d3args="d3/kang bj pbe cutoff 50.2021628 cn_cutoff 21.1670904 three_body yes rcut3 21.1670904"
  fi

  local tag="${st}.k${k}.${mode}"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > "$tag.mem" &
  local monitor=$!
  local t0 t1 rc el peak
  t0=$(date +%s.%N)
  rc=0
  timeout -k 5 1800 mpirun -np 1 "$lmp" \
    -k on g 1 -sf kk -pk kokkos newton on neigh half gpu/aware off \
    -in md.in -var here "$bench_dir" -var atomstyle "$style" \
    -var pairfile "$pairfile" -var data "$data" -var nx "$nx" -var ny "$ny" -var nz "$nz" \
    -var elems "$elems" -var model "$model" -var jit_arguments "$jit" \
    -var d3name "$d3name" -var d3args "$d3args" \
    -log "$tag.log" > "$tag.screen" 2>&1 || rc=$?
  t1=$(date +%s.%N)
  kill "$monitor" 2>/dev/null || true
  wait "$monitor" 2>/dev/null || true
  el=$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.2f", b-a }')
  peak=$(sort -n "$tag.mem" | tail -1)
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$st" "$mode" "$k" "$rc" "${peak:-0}" "$el" >> status.tsv
  return "$rc"
}

run_grid() {
  local st="$1" data="$2" style="$3" elems="$4" is_3d="$5" ks="$6"
  for mode in $modes; do
    for k in $ks; do
      if [[ "$mode" == "two_check" ]]; then
        [[ "$st" == "slab_pe" && "$k" == "1" ]] || continue
        run_case "$st" "$data" "$style" "$elems" "$is_3d" "$k" "two" || true
      else
        if ! run_case "$st" "$data" "$style" "$elems" "$is_3d" "$k" "$mode"; then
          echo "FAILED $st $mode k=$k; skipping larger k for $mode"
          break
        fi
      fi
    done
  done
}

run_grid slab_pe "$here/examples/slab_pe.data" molecular "Al C H" 0 "1 2 3 4 6 8"
run_grid water85 "$here/examples/water85.data" atomic "O H" 1 "1 2 3 4"
run_grid hea     "$here/examples/hea_fcc_n4_256.data" atomic "Cr Mn Fe Co Ni" 1 "1 2 3 4"

echo "MACE_BENCH_DONE $tag_label"
