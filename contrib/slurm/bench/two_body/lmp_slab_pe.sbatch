#!/bin/bash
# generated for jobs 9859-9863; paths are site-specific
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH -t 08:00:00
#SBATCH --output=/home/polar2251/1_KANG_D3/bench-atm-timing/new-2body/lmp_slab_pe.%j.out
#SBATCH --error=/home/polar2251/1_KANG_D3/bench-atm-timing/new-2body/lmp_slab_pe.%j.err
set -euo pipefail

here=/home/polar2251/1_KANG_D3/bench-atm-timing
nb=/home/polar2251/1_KANG_D3/bench-atm-timing/new-2body
data=/home/polar2251/1_KANG_D3/bench-atm-timing/examples/slab_pe.data
style=molecular
elems="Al C H"
is_3d=0
ks="1 2 3 4 6 8 12 16 24 32 48"

export LD_LIBRARY_PATH="$HOME/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}"
out=$nb/lmp-slab_pe-$SLURM_JOB_ID
mkdir -p "$out"
cd "$out"
scontrol write batch_script "$SLURM_JOB_ID" batch.sh

{
  nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv
  nvidia-smi -L
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
} > gpu.csv

builds=$HOME/lammps/builds
sha256sum "$nb/bench.lmp" "$data" "$builds"/{d3only-atm,marcd3-single,marcd3-double}-sm89/install/bin/lmp > inputs.sha256
printf 'case\texit\tpeak_mib\telapsed_s\n' > status.tsv

for variant in kang-fp32 kang-fp64 sevennet marc-single marc-double cpu; do
  extra=()
  atomstyle=$style
  lmp=$builds/d3only-atm-sm89/install/bin/lmp
  warm=20
  launcher=()
  args='dispersion/d3 bj pbe 50.2021628 21.1670904'
  limit=900
  case "$variant" in
    kang-*)
      warm=60
      args="d3/kang bj pbe cutoff 50.2021628 cn_cutoff 21.1670904 precision ${variant#kang-}"
      ;;
    sevennet)
      args='d3 9000 1600 damp_bj pbe'
      ;;
    marc-*)
      lmp=$builds/marcd3-${variant#marc-}-sm89/install/bin/lmp
      atomstyle=$style/kk
      extra=(-k on g 1 -sf kk -pk kokkos neigh half newton on gpu/aware off)
      args='dispersion/d3/kk bj pbe 50.2021628 21.1670904'
      ;;
    cpu)
      launcher=(/opt/intel/oneapi/mpi/2021.6.0/bin/mpirun -np 6)
      ;;
  esac

  skip_var=0
  for k in $ks; do
    if (( skip_var )); then
      printf 'k%s.%s\tSKIP\t-\t-\n' "$k" "$variant" >> status.tsv
      continue
    fi
    nx=$k; ny=$k; nz=1
    if (( is_3d )); then nz=$k; fi
    for rep in 1 2 3; do
      tag="k${k}.${variant}.${rep}"
      nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > "$tag.mem" &
      monitor=$!
      t0=$(date +%s.%N)
      rc=0
      timeout -k 5 "$limit" "${launcher[@]}" "$lmp" "${extra[@]}"         -in "$nb/bench.lmp" -var data "$data" -var atomstyle "$atomstyle"         -var nx "$nx" -var ny "$ny" -var nz "$nz" -var elems "$elems"         -var lz 0 -var d3args "$args" -var neighone 70000 -var nsteps 100         -var static 1 -var warmup "$warm" -log "$tag.log" > "$tag.screen" 2>&1 || rc=$?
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
