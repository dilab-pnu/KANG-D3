#!/bin/bash
# ML-IAP (Kokkos + Python) LAMMPS with pair d3/kang, installed into $(kangd3_mliap_dir ARCH)/install.
# Called by build-cpu.sbatch; can also be run directly:  build-mliap.sh ARCH [SRC] [BUILD]
# Edit the cmake command below for other package selections.
set -eo pipefail
arch="$1"
case "$arch" in
  sm89) kokkos=ADA89 ;;
  sm86) kokkos=AMPERE86 ;;
  sm120) kokkos=BLACKWELL120 ;;
  *) exit 2 ;;
esac
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
source "${KANGD3_SITE:-$here/../site.sh}"
root=$(kangd3_mliap_dir "$arch")
src="${2:-$root/src}"
build="${3:-$root/build}"
jobs="${JOBS:-2}"

kangd3_load_env "$KANGD3_CONDA_MLIAP"
unset PYTHONPATH LD_PRELOAD CFLAGS CXXFLAGS CPPFLAGS LDFLAGS
export CUDA_HOME="$KANGD3_CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export NVCC_WRAPPER_DEFAULT_COMPILER=$KANGD3_HOST_CXX
export CUDAHOSTCXX=$KANGD3_HOST_CXX
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
torch_build="$(python -c 'import torch; print(torch.__version__, torch.version.cuda, int(torch.compiled_with_cxx11_abi()))')"
abi="${torch_build##* }"
printf 'Torch version, CUDA, C++ ABI: %s\n' "$torch_build"
grep -q 'pair_d3_kang.cu' "$src/cmake/CMakeLists.txt" || { echo "d3/kang is not registered in $src/cmake/CMakeLists.txt (run install.sh first)"; exit 1; }
cmake -S "$src/cmake" -B "$build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$root/install" \
  -DCMAKE_C_COMPILER=$KANGD3_HOST_CC \
  -DCMAKE_CXX_COMPILER="$src/lib/kokkos/bin/nvcc_wrapper" \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER=$KANGD3_HOST_CXX \
  -DCMAKE_CUDA_ARCHITECTURES="${arch#sm}" -DCMAKE_CXX_STANDARD=20 \
  -DCMAKE_CXX_FLAGS="-D_GLIBCXX_USE_CXX11_ABI=$abi" \
  -DCMAKE_CUDA_FLAGS="-D_GLIBCXX_USE_CXX11_ABI=$abi" \
  -DPython_EXECUTABLE="$CONDA_PREFIX/bin/python" \
  -DBUILD_MPI=ON -DMPI_CXX_COMPILER="$(command -v mpicxx)" \
  -DBUILD_SHARED_LIBS=ON -DLAMMPS_INSTALL_RPATH=ON \
  -DPKG_KOKKOS=ON -DKokkos_ENABLE_CUDA=ON -DKokkos_ENABLE_SERIAL=ON \
  -DKokkos_ENABLE_OPENMP=OFF -DKokkos_ARCH_NATIVE=OFF "-DKokkos_ARCH_$kokkos=ON" \
  -DPKG_ML-IAP=ON -DMLIAP_ENABLE_PYTHON=ON -DPKG_ML-SNAP=ON \
  -DPKG_PYTHON=ON -DPKG_MOLECULE=ON
cmake --build "$build" --parallel "$jobs"
cmake --install "$build"
printf '%s\n' "$torch_build" > "$root/install/torch-build.txt"
# liblammps.so is shared: the new install must come first, an older LD_LIBRARY_PATH entry must not win
export LD_LIBRARY_PATH="$root/install/lib64:$root/install/lib:$LD_LIBRARY_PATH"
lib="$(ldd "$root/install/bin/lmp" | awk '/liblammps/ {print $3}')"
echo "liblammps used: $lib"
case "$lib" in "$root"/install/*) ;; *) echo "lmp loads a liblammps from outside $root/install"; exit 1 ;; esac
"$root/install/bin/lmp" -help > "$root/lammps-help.txt"
grep -wF 'mliap/kk' "$root/lammps-help.txt"
grep -wq 'd3' "$root/lammps-help.txt" && echo "SevenNet pair d3 also present (used as reference by validate/)" || true
grep -wF 'd3/kang' "$root/lammps-help.txt"
echo "Installed and checked: $root/install/bin/lmp"
