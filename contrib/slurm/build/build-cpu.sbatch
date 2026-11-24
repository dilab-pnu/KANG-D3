#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Submitted by submit_build.sh (partition, CPUs, time, job name and log path come from there).
# Unpacks the sources on node-local scratch, builds and installs.
set -euo pipefail
engine="$1"; arch="$2"; repo="$3"
here="$repo/contrib/slurm/build"
source "${KANGD3_SITE:-$repo/contrib/slurm/site.sh}"
case "$engine" in
  mliap) new=$(kangd3_mliap_dir "$arch") ;;
  sym)   new=$(kangd3_sym_dir "$arch") ;;
  *) exit 2 ;;
esac
scratch="${SLURM_TMPDIR:-/tmp}"
fs="$(findmnt -n -T "$scratch" -o FSTYPE || echo unknown)"
case "$fs" in xfs|ext4|ext3|btrfs|tmpfs) ;; *) echo "Check scratch: $scratch ($fs)"; exit 1 ;; esac
work="$(mktemp -d "$scratch/$engine-kang-$arch-$SLURM_JOB_ID.XXXXXX")"
trap 'rm -rf -- "$work"' EXIT
printf 'Scratch: %s (%s)\n' "$work" "$fs"
df -h "$work"
tar -xf "$new/source.tar" -C "$work"
echo "Source extraction complete: $work"
mkdir "$work/tmp"
export TMPDIR="$work/tmp"
if [ "$engine" = sym ] && [ "${KANGD3_CUDA_LOCAL:-1}" = 1 ]; then
  ctar=$(kangd3_cuda_tar)
  [ -s "$ctar" ] || { echo "CUDA tar missing: $ctar (run submit_build.sh, or KANGD3_CUDA_LOCAL=0)"; exit 1; }
  t0=$(date +%s)
  tar -xf "$ctar" -C "$work"
  export KANGD3_CUDA_HOME="$work/$(basename "$KANGD3_CUDA_HOME")"
  export KANGD3_CUDA_LOCAL_ACTIVE=1
  "$KANGD3_CUDA_HOME/bin/nvcc" --version | tail -2
  echo "CUDA unpacked to $KANGD3_CUDA_HOME in $(( $(date +%s) - t0 )) s"
fi
export JOBS="${SLURM_CPUS_PER_TASK:-$KANGD3_BUILD_CPUS}"
case "$engine" in
  mliap) bash "$here/build-mliap.sh" "$arch" "$work/src" "$work/build" ;;
  sym)   bash "$here/build-sym.sh" "$arch" "$work" ;;
esac
