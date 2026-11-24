#!/bin/bash
#SBATCH --job-name=probe-io
#SBATCH --partition=g1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
# Reads every file of the directories Symmetrix builds depend on, twice, and times each pass.
# 1st pass = cold (NFS, per-file open latency), 2nd pass = warm (client cache).
# Usage: sbatch probe-io.sbatch [dir ...]   (default dirs below). Read only.
set -u
DIRS=("$@")
if [ ${#DIRS[@]} -eq 0 ]; then
  DIRS=("$HOME/local/cuda-12.8/targets/x86_64-linux/include" "$HOME/local/cuda-12.8/nvvm" /usr/include/c++)
fi
echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none}"
for d in "${DIRS[@]}"; do
  printf 'mount of %s: ' "$d"; findmnt -n -T "$d" -o SOURCE,FSTYPE,OPTIONS 2>/dev/null || echo unknown
done
now() { date +%s.%N; }
printf '\n%-62s %8s %10s %10s %10s %10s\n' dir files MB first_s again_s first_ms/file
for d in "${DIRS[@]}"; do
  [ -d "$d" ] || { echo "missing: $d"; continue; }
  list=$(mktemp); find "$d" -type f -print0 > "$list"
  n=$(tr -cd '\0' < "$list" | wc -c)
  mb=$(du -sm --apparent-size "$d" 2>/dev/null | cut -f1)
  t0=$(now); xargs -0 -n 100 cat < "$list" > /dev/null 2>&1; t1=$(now)
  xargs -0 -n 100 cat < "$list" > /dev/null 2>&1; t2=$(now)
  awk -v d="$d" -v n="$n" -v mb="$mb" -v a="$t0" -v b="$t1" -v c="$t2" \
    'BEGIN{f=b-a; s=c-b; printf "%-62s %8d %10s %10.2f %10.2f %10.2f\n", d, n, mb, f, s, (n?1000*f/n:0)}'
  rm -f "$list"
done
echo; echo "done $(date)"
