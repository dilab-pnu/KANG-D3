#!/bin/bash
# Build standalone LAMMPS with MOLECULE, EXTRA-PAIR, and d3/kang.
# Usage:
#   bash contrib/slurm/build/build-d3only.sh ARCH          (e.g. sm89)
#   bash contrib/slurm/build/build-d3only.sh ARCH --pack   (pack src.tar for local-scratch build)
# Set KANGD3_D3ONLY_LOCAL=1 to unpack src.tar on node-local scratch; KANGD3_NO_FMAD=1 skips lmp_nofmad.
set -eo pipefail
arch=${1:?usage: build-d3only.sh ARCH (e.g. sm89)}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
source "${KANGD3_SITE:-$here/../site.sh}"
root=$(kangd3_d3only_dir "$arch")
orig=$(kangd3_d3only_orig_src "$arch")
jobs="${JOBS:-${SLURM_CPUS_PER_TASK:-8}}"
# build directory: kept next to the sources by default (quick rebuilds). On a slow shared file
# system set KANGD3_D3ONLY_BUILDDIR to a node-local path (e.g. /tmp/kangd3-build-$USER): full
# compile each time the job lands on another node, but no small-file traffic on the shared disk.
bdir="${KANGD3_D3ONLY_BUILDDIR:-$root/build}"
srcdir="$root/src"

# --pack: copy the base sources (if needed), refresh the d3/kang files and write $root/src.tar
if [ "${2:-}" = --pack ]; then
  mkdir -p "$root"
  if [ ! -d "$root/src" ]; then
    [ -d "$orig/cmake" ] || { echo "LAMMPS source not found: $orig (set KANGD3_D3ONLY_ORIG_SRC)"; exit 1; }
    cp -a "$orig" "$root/src"
    rm -rf "$root/src/build" "$root/src/build-"*
  fi
  bash "$repo/install.sh" "$root/src"
  tar --exclude='src/build' --exclude='src/build-*' -cf "$root/src.tar.tmp" -C "$root" src
  mv "$root/src.tar.tmp" "$root/src.tar"
  echo "packed: $root/src.tar ($(du -h "$root/src.tar" | cut -f1))"
  exit 0
fi

# KANGD3_D3ONLY_LOCAL=1: unpack src.tar on the node-local disk and build there
if [ "${KANGD3_D3ONLY_LOCAL:-0}" = 1 ]; then
  [ -f "$root/src.tar" ] || { echo "no $root/src.tar: run  bash $0 $arch --pack  on the login node first"; exit 1; }
  work="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/d3only-$arch-XXXXXX")"
  trap 'rm -rf -- "$work"' EXIT
  echo "unpacking $root/src.tar -> $work"
  tar -xf "$root/src.tar" -C "$work"
  srcdir="$work/src"
  bdir="$work/build"
fi

# same environment as the ML-IAP build: its conda env provides a recent CMake (CUDA 20 dialect
# of the SevenNet D3 block needs CMake >= 3.25)
kangd3_load_env "$KANGD3_CONDA_MLIAP"
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS PYTHONPATH
echo "cmake: $(command -v cmake) ($(cmake --version | head -1))"
export CUDA_HOME="$KANGD3_CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"

mkdir -p "$root"
if [ ! -d "$srcdir" ]; then
  [ -d "$orig/cmake" ] || { echo "LAMMPS source not found: $orig (set KANGD3_D3ONLY_ORIG_SRC)"; exit 1; }
  echo "copying $orig -> $root/src"
  cp -a "$orig" "$srcdir"
  rm -rf "$srcdir/build" "$srcdir/build-"*
fi
bash "$repo/install.sh" "$srcdir"     # refreshes the d3/kang sources (only changed files are rebuilt)
set_fmad() { sed -i -E "/pair_d3_kang\.cu/,+2 s/--fmad=(true|false)/--fmad=$1/" "$srcdir/cmake/CMakeLists.txt"; }

# configure every time (quick when nothing changed; repairs a failed earlier configure)
cmake -S "$srcdir/cmake" -B "$bdir" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$root/install" \
    -DCMAKE_C_COMPILER="$KANGD3_HOST_CC" -DCMAKE_CXX_COMPILER="$KANGD3_HOST_CXX" \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$KANGD3_HOST_CXX" \
    -DCMAKE_CUDA_ARCHITECTURES="${arch#sm}" \
    -DBUILD_MPI=ON -DMPI_CXX_COMPILER="$(command -v mpicxx)" \
    -DCMAKE_CXX_STANDARD=20 \
    -DBUILD_SHARED_LIBS=OFF -DPKG_MOLECULE=ON -DPKG_EXTRA-PAIR=ON
cmake --build "$bdir" --parallel "$jobs" --target lmp
cmake --install "$bdir" >/dev/null
"$root/install/bin/lmp" -help > "$root/lammps-help.txt"
grep -wF 'd3/kang' "$root/lammps-help.txt"
grep -wq 'd3' "$root/lammps-help.txt" && echo "SevenNet pair d3 also present" || true
grep -q 'dispersion/d3' "$root/lammps-help.txt" && echo "LAMMPS pair dispersion/d3 (CPU) present" || true
if [ "${KANGD3_NO_FMAD:-0}" != 1 ] && grep -q -- '--fmad=true' "$srcdir/cmake/CMakeLists.txt"; then
  set_fmad false
  cmake -S "$srcdir/cmake" -B "$bdir" >/dev/null
  cmake --build "$bdir" --parallel "$jobs" --target lmp
  cp "$bdir/lmp" "$root/install/bin/lmp_nofmad"
  set_fmad true       # the next build compiles the file again with the default flag
  echo "Also built: $root/install/bin/lmp_nofmad (pair_d3_kang.cu with --fmad=false)"
fi
echo "Installed and checked: $root/install/bin/lmp"
