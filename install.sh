#!/bin/bash
# Install pair style d3/kang (KANG-D3) into a LAMMPS source tree and register it with the
# CMake build.
#
#   bash install.sh /path/to/lammps            (the directory that contains src/ and cmake/)
#
# Three CMake layouts are handled:
#   A) plain LAMMPS: a block that enables CUDA and adds pair_d3_kang.cu to the lammps target
#      is appended to cmake/CMakeLists.txt. Configure with -D CMAKE_CUDA_ARCHITECTURES=<arch>.
#   B) a tree that already builds SevenNet's GPU pair d3 through a "# SevenNet GPU D3" block
#      (CUDA already enabled): pair_d3_kang.cu is added right after that block.
#   C) a tree patched with SevenNet's patch_lammps.sh (all src/*.cu are globbed): nothing to add.
# CMakeLists.txt is backed up to CMakeLists.txt.bak_kangd3 before it is changed.
# Running the script again only refreshes the source files.
#
# Afterwards configure and build LAMMPS as usual (re-run cmake on an existing build directory).
set -e
LMP=${1:?usage: bash install.sh /path/to/lammps   (directory with src/ and cmake/)}
HERE=$(cd "$(dirname "$0")" && pwd)
CM=$LMP/cmake/CMakeLists.txt
[ -f "$LMP/src/pair.h" ] || { echo "ERROR: $LMP/src/pair.h not found; is $LMP a LAMMPS source tree?"; exit 1; }
[ -f "$CM" ] || { echo "ERROR: $CM not found (only the CMake build is supported)"; exit 1; }

for f in pair_d3_kang.cu pair_d3_kang.h d3_kang_gpu.cuh d3_kang_core.h d3_kang_pars.h d3_kang_elempar.h d3_kang_funcpar.h d3_kang_funcpar_m.h; do
    if cmp -s "$HERE/src/$f" "$LMP/src/$f"; then
        echo "unchanged src/$f"
    else
        cp "$HERE/src/$f" "$LMP/src/"
        echo "copied src/$f"
    fi
done

if [ -d "$LMP/src/KOKKOS" ]; then
    for f in pair_d3_kang_kokkos.h pair_d3_kang_kokkos.cpp; do
        if cmp -s "$HERE/src/KOKKOS/$f" "$LMP/src/KOKKOS/$f"; then
            echo "unchanged src/KOKKOS/$f"
        else
            cp "$HERE/src/KOKKOS/$f" "$LMP/src/KOKKOS/"
            echo "copied src/KOKKOS/$f"
        fi
    done
fi

MARK='# KANG-D3 pair d3/kang'
# pair_d3_kang.cu is compiled with fused multiply-add (--fmad=true: up to 6 % faster on an RTX 4090,
# same fp32 accuracy against fp64). KANGD3_FMAD=false bash install.sh ... switches it off.
FMAD=${KANGD3_FMAD:-true}
case "$FMAD" in
    true|false) ;;
    *) echo "ERROR: KANGD3_FMAD must be true or false (got '$FMAD')" >&2; exit 1 ;;
esac
apply_fmad() {
    local tmp="$CM.tmp_kangd3"
    if ! sed -E "/^# KANG-D3 pair d3\/kang/,\$ s/--fmad=(true|false);--expt-relaxed-constexpr/--fmad=$FMAD;--expt-relaxed-constexpr/" "$CM" > "$tmp" ||
       ! mv "$tmp" "$CM"; then
        rm -f "$tmp"
        return 1
    fi
    echo "pair_d3_kang.cu: --fmad=$FMAD"
}
if grep -qF "$MARK" "$CM"; then
    apply_fmad
    echo "CMakeLists.txt: d3/kang block already present. Re-run cmake and rebuild LAMMPS."
    exit 0
fi

if grep -qF '# SevenNet GPU D3' "$CM" && grep -qF 'target_link_libraries(lammps PRIVATE CUDA::cudart CUDA::cuda_driver)' "$CM"; then
    cp "$CM" "$CM.bak_kangd3"
    python3 - "$CM" "$MARK" "$FMAD" <<'PY'
import sys
from pathlib import Path
p, mark, fmad = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
s = p.read_text()
anchor = 'target_link_libraries(lammps PRIVATE CUDA::cudart CUDA::cuda_driver)'
assert s.count(anchor) == 1, 'expected exactly one SevenNet D3 link line'
block = f'''
{mark}
target_sources(lammps PRIVATE ${{LAMMPS_SOURCE_DIR}}/pair_d3_kang.cu)
set_source_files_properties(${{LAMMPS_SOURCE_DIR}}/pair_d3_kang.cu
  PROPERTIES COMPILE_OPTIONS "--fmad={fmad};--expt-relaxed-constexpr")
'''
p.write_text(s.replace(anchor, anchor + '\n' + block))
PY
    echo "CMakeLists.txt: added pair_d3_kang.cu after the SevenNet GPU D3 block (backup: $CM.bak_kangd3)."
    echo "pair_d3_kang.cu: --fmad=$FMAD"
elif grep -qE '\$\{LAMMPS_SOURCE_DIR\}(/\*\.cu|/[^/)]*\]\*\.cu)"?\)' "$CM"; then
    echo "CMakeLists.txt globs src/*.cu: nothing to add."
else
    cp "$CM" "$CM.bak_kangd3"
    cat >> "$CM" <<CMAKE

# KANG-D3 pair d3/kang
# GPU DFT-D3 pair style (https://github.com/dilab-pnu/KANG-D3). Needs a CUDA compiler;
# auto-detects the local GPU via nvidia-smi when available, otherwise set -D CMAKE_CUDA_ARCHITECTURES=<arch> or CUDAARCHS=<arch>.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  if(DEFINED ENV{KANGD3_CUDA_ARCH} AND NOT "\$ENV{KANGD3_CUDA_ARCH}" STREQUAL "")
    string(REGEX REPLACE "^sm_?" "" _kangd3_arch "\$ENV{KANGD3_CUDA_ARCH}")
    set(CMAKE_CUDA_ARCHITECTURES "\${_kangd3_arch}")
  elseif(DEFINED ENV{CUDAARCHS} AND NOT "\$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "\$ENV{CUDAARCHS}")
  else()
    find_program(_KANGD3_NVIDIA_SMI nvidia-smi)
    if(_KANGD3_NVIDIA_SMI)
      execute_process(
        COMMAND "\${_KANGD3_NVIDIA_SMI}" --query-gpu=compute_cap --format=csv,noheader
        OUTPUT_VARIABLE _KANGD3_CC
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
      )
      if(_KANGD3_CC MATCHES "^([0-9]+)\\\\.([0-9]+)")
        set(CMAKE_CUDA_ARCHITECTURES "\${CMAKE_MATCH_1}\${CMAKE_MATCH_2}")
        message(STATUS "KANG-D3: auto-detected GPU architecture sm_\${CMAKE_CUDA_ARCHITECTURES} via nvidia-smi")
      endif()
    endif()
  endif()
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  message(FATAL_ERROR
    "pair d3/kang: could not auto-detect an NVIDIA GPU. Set -D CMAKE_CUDA_ARCHITECTURES=<arch> or CUDAARCHS=<arch> "
    "(V100=70, T4/RTX20=75, A100=80, RTX30/A6000=86, RTX40/L40S=89, H100/H200=90, RTX50/Blackwell=120)")
endif()
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
target_sources(lammps PRIVATE \${LAMMPS_SOURCE_DIR}/pair_d3_kang.cu)
set_property(TARGET lammps PROPERTY CUDA_STANDARD 17)
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
  set_source_files_properties(\${LAMMPS_SOURCE_DIR}/pair_d3_kang.cu
    PROPERTIES COMPILE_OPTIONS "--fmad=$FMAD;--expt-relaxed-constexpr")
endif()
target_link_libraries(lammps PRIVATE CUDA::cudart)
CMAKE
    echo "CMakeLists.txt: appended a block that enables CUDA and builds pair_d3_kang.cu (backup: $CM.bak_kangd3)."
    echo "pair_d3_kang.cu: --fmad=$FMAD"
    echo "Configure with -D CMAKE_CUDA_ARCHITECTURES=<arch>, e.g. 89 for RTX 4090."
fi
echo "Re-run cmake and rebuild LAMMPS."
