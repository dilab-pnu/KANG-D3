#!/bin/bash
# Build a LAMMPS that contains pair d3/kang next to an existing ML-IAP or Symmetrix-XL build,
# in a NEW folder, on a CPU node. Run on the login node:
#
#   bash contrib/slurm/build/submit_build.sh mliap sm89
#   bash contrib/slurm/build/submit_build.sh sym   sm89
#   bash contrib/slurm/build/submit_build.sh d3only sm89   (quick: base LAMMPS + d3/kang, incremental;
#                                                          can also run build-d3only.sh directly)
#
# Locations, partition, modules and conda environments come from contrib/slurm/site.sh
# (or the file named by $KANGD3_SITE). The existing source trees are only read: they are
# copied, install.sh patches the copy, the copy is packed into a tar, and a CPU job unpacks
# it on node-local scratch, builds and installs into the new folder.
set -euo pipefail
engine=${1:?usage: submit_build.sh mliap|sym|d3only ARCH}
arch=${2:?usage: submit_build.sh mliap|sym|d3only ARCH (e.g. sm89)}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
source "${KANGD3_SITE:-$here/../site.sh}"

case "$engine" in
  mliap)
    orig=$(kangd3_mliap_orig_src "$arch")
    new=$(kangd3_mliap_dir "$arch")
    [ -d "$orig/cmake" ] || { echo "source not found: $orig"; exit 1; }
    mkdir -p "$new"
    [ -d "$new/src" ] || { echo "copying $orig -> $new/src"; cp -a "$orig" "$new/src"; }
    bash "$repo/install.sh" "$new/src"
    tar -C "$new" -cf "$new/source.tar.tmp" src
    mv "$new/source.tar.tmp" "$new/source.tar"
    ;;
  sym)
    orig=$(kangd3_sym_orig_dir "$arch")
    new=$(kangd3_sym_dir "$arch")
    if [ "$(readlink -m "$orig")" = "$(readlink -m "$new")" ] && [ "${KANGD3_ALLOW_INPLACE:-0}" != 1 ]; then
      echo "ERROR: refusing to patch sym source in place ($orig). Set KANGD3_SYM_DIR to a new path or KANGD3_ALLOW_INPLACE=1." >&2
      exit 1
    fi
    [ -d "$orig/lammps-src/cmake" ] && [ -d "$orig/symmetrix-src" ] || { echo "sources not found under $orig"; exit 1; }
    mkdir -p "$new"
    [ -d "$new/lammps-src" ] || { echo "copying $orig/lammps-src -> $new/lammps-src"; cp -a "$orig/lammps-src" "$new/lammps-src"; }
    bash "$repo/install.sh" "$new/lammps-src"
    tar --exclude='build-lammps-*' --exclude='build-[0-9a-f]*' \
      -cf "$new/source.tar.tmp" -C "$orig" symmetrix-src -C "$new" lammps-src
    mv "$new/source.tar.tmp" "$new/source.tar"
    if [ "${KANGD3_CUDA_LOCAL:-0}" = 1 ]; then
      ctar=$(kangd3_cuda_tar)
      if [ ! -s "$ctar" ] || [ "$KANGD3_CUDA_HOME/bin/nvcc" -nt "$ctar" ]; then
        echo "packing $KANGD3_CUDA_HOME -> $ctar (without nsight, nvvp, sanitizer; delete the tar to repack)"
        nice -n 19 ionice -c3 tar -C "$(dirname "$KANGD3_CUDA_HOME")" \
          --exclude='nsight*' --exclude='libnvvp' --exclude='compute-sanitizer' --exclude='*/doc' \
          -cf "$ctar.tmp" "$(basename "$KANGD3_CUDA_HOME")"
        mv "$ctar.tmp" "$ctar"
      fi
      ls -l "$ctar"
    fi
    ;;
  d3only)
    new=$(kangd3_d3only_dir "$arch"); mkdir -p "$new"
    job=$(sbatch --parsable -p "$KANGD3_BUILD_PARTITION" -c "$KANGD3_BUILD_CPUS" -t "$KANGD3_BUILD_TIME" \
          --job-name="d3only-kang-$arch" --output="$new/build-%j.out" \
          --wrap="bash '$here/build-d3only.sh' '$arch'")
    echo "Build job ${job%%;*} submitted. Log: $new/build-${job%%;*}.out"
    exit 0 ;;
  *) echo "engine must be mliap, sym or d3only"; exit 2 ;;
esac

job=$(sbatch --parsable -p "$KANGD3_BUILD_PARTITION" -c "$KANGD3_BUILD_CPUS" -t "$KANGD3_BUILD_TIME" \
      --job-name="$engine-kang-$arch" --output="$new/build-%j.out" \
      "$here/build-cpu.sbatch" "$engine" "$arch" "$repo")
job=${job%%;*}
echo "Build job $job submitted. Log: $new/build-$job.out"
echo "Check:  sacct -X -j $job -o JobID,State,Elapsed,ExitCode   (expect COMPLETED 0:0 and 'Installed and checked' in the log)"
