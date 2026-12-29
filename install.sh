#!/bin/bash
# Install (or uninstall) pair style d3/kang (KANG-D3) into a LAMMPS source tree and register it
# with the CMake build.
#
#   bash install.sh /path/to/lammps                    # GPU CUDA build (default, no CPU fallback)
#   KANGD3_CPU_ONLY=1 bash install.sh /path/to/lammps  # explicit opt-in CPU-only build (no CUDA)
#   bash install.sh --uninstall /path/to/lammps        # remove KANG-D3 files and restore backup
#
# Three CUDA CMake layouts are handled:
#   A) plain LAMMPS: enables CUDA, adds pair_d3_kang.cu + optional OpenMP.
#   B) SevenNet GPU D3 tree ("# SevenNet GPU D3"): adds pair_d3_kang.cu right after that block.
#   C) *.cu glob tree: copies sources only (CMakeLists.txt untouched).
# In CPU-only mode (KANGD3_CPU_ONLY=1), src/pair_d3_kang.cu is copied to lammps/src/pair_d3_kang.cpp
# with `#define KANGD3_CPU_ONLY 1` prepended, KOKKOS/* is NOT copied, and SevenNet / *.cu glob trees
# are rejected. CMakeLists.txt.bak_kangd3 is created once and never overwritten.
set -e

UNINSTALL=0
if [ "${1:-}" = "--uninstall" ]; then
    UNINSTALL=1
    shift
fi
LMP=${1:?usage: bash install.sh [--uninstall] /path/to/lammps   (directory with src/ and cmake/)}
HERE=$(cd "$(dirname "$0")" && pwd)
CM=$LMP/cmake/CMakeLists.txt
[ -f "$LMP/src/pair.h" ] || { echo "ERROR: $LMP/src/pair.h not found; is $LMP a LAMMPS source tree?" >&2; exit 1; }
[ -f "$CM" ] || { echo "ERROR: $CM not found (only the CMake build is supported)" >&2; exit 1; }

if [ "$UNINSTALL" -eq 1 ]; then
    for f in pair_d3_kang.cu pair_d3_kang.cpp pair_d3_kang.h d3_kang_gpu.cuh d3_kang_core.h d3_kang_pars.h d3_kang_elempar.h d3_kang_funcpar.h d3_kang_funcpar_m.h; do
        if [ -e "$LMP/src/$f" ]; then
            rm -f "$LMP/src/$f"
            echo "removed src/$f"
        fi
    done
    for f in pair_d3_kang_kokkos.h pair_d3_kang_kokkos.cpp; do
        if [ -e "$LMP/src/KOKKOS/$f" ]; then
            rm -f "$LMP/src/KOKKOS/$f"
            echo "removed src/KOKKOS/$f"
        fi
    done
    if [ -f "$CM.bak_kangd3" ]; then
        mv "$CM.bak_kangd3" "$CM"
        echo "restored $CM from $CM.bak_kangd3"
    else
        echo "note: no $CM.bak_kangd3 found; left $CM untouched"
    fi
    exit 0
fi

# ----------------------------------------------------------------------
# Read-only preflight: validate env vars and classify tree BEFORE any cp
# ----------------------------------------------------------------------
if [ "${KANGD3_CPU_ONLY+x}" = "x" ]; then
    _cpu_raw=$(printf '%s' "$KANGD3_CPU_ONLY" | tr '[:upper:]' '[:lower:]' | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')
    case "$_cpu_raw" in
        1|true|on|yes)  CPU_ONLY=1 ;;
        0|false|off|no) CPU_ONLY=0 ;;
        *) echo "ERROR: invalid KANGD3_CPU_ONLY='$KANGD3_CPU_ONLY'; expected 0/1/true/false/on/off/yes/no (or unset)" >&2; exit 1 ;;
    esac
else
    CPU_ONLY=0
fi

# pair_d3_kang.cu is compiled with fused multiply-add (--fmad=true: up to 6 % faster on an RTX 4090).
# KANGD3_FMAD=false bash install.sh ... switches it off (maps to -ffp-contract=off in CPU-only builds).
if [ "${KANGD3_FMAD+x}" = "x" ]; then
    FMAD="$KANGD3_FMAD"
else
    FMAD=true
fi
case "$FMAD" in
    true|false) ;;
    *) echo "ERROR: KANGD3_FMAD must be true or false (got '$FMAD')" >&2; exit 1 ;;
esac

MARK_GPU='# KANG-D3 pair d3/kang'
MARK_CPU='# KANG-D3 pair d3/kang (CPU-only)'

HAS_CU=0;       [ -f "$LMP/src/pair_d3_kang.cu" ] && HAS_CU=1
HAS_CPP=0;      [ -f "$LMP/src/pair_d3_kang.cpp" ] && HAS_CPP=1
HAS_KK=0;       { [ -f "$LMP/src/KOKKOS/pair_d3_kang_kokkos.h" ] || [ -f "$LMP/src/KOKKOS/pair_d3_kang_kokkos.cpp" ]; } && HAS_KK=1
HAS_GPU_MARK=0; grep -qE '^# KANG-D3 pair d3/kang$' "$CM" && HAS_GPU_MARK=1
HAS_CPU_MARK=0; grep -qF "$MARK_CPU" "$CM" && HAS_CPU_MARK=1
HAS_SEVENNET=0; { grep -qF '# SevenNet GPU D3' "$CM" && grep -qF 'target_link_libraries(lammps PRIVATE CUDA::cudart CUDA::cuda_driver)' "$CM"; } && HAS_SEVENNET=1
HAS_CU_GLOB=0;  grep -qE '\$\{LAMMPS_SOURCE_DIR\}(/\*\.cu|/[^/)]*\]\*\.cu)"?\)' "$CM" && HAS_CU_GLOB=1

if { [ "$HAS_CU" -eq 1 ] && [ "$HAS_CPP" -eq 1 ]; } || { [ "$HAS_GPU_MARK" -eq 1 ] && [ "$HAS_CPU_MARK" -eq 1 ]; }; then
    echo "ERROR: mixed GPU and CPU-only KANG-D3 state detected in $LMP; run 'bash install.sh --uninstall $LMP' first." >&2
    exit 1
fi

if [ "$CPU_ONLY" -eq 1 ]; then
    if [ "$HAS_CU" -eq 1 ] || [ "$HAS_GPU_MARK" -eq 1 ] || [ "$HAS_KK" -eq 1 ]; then
        echo "ERROR: $LMP already has GPU KANG-D3 installed; run 'bash install.sh --uninstall $LMP' before switching to KANGD3_CPU_ONLY=1." >&2
        exit 1
    fi
    if [ "$HAS_SEVENNET" -eq 1 ]; then
        echo "ERROR: KANGD3_CPU_ONLY=1 is not supported in a SevenNet GPU D3 LAMMPS tree." >&2
        exit 1
    fi
    if [ "$HAS_CU_GLOB" -eq 1 ]; then
        echo "ERROR: KANGD3_CPU_ONLY=1 is not supported in a *.cu glob LAMMPS tree." >&2
        exit 1
    fi
else
    if [ "$HAS_CPP" -eq 1 ] || [ "$HAS_CPU_MARK" -eq 1 ]; then
        echo "ERROR: $LMP already has CPU-only KANG-D3 installed; run 'bash install.sh --uninstall $LMP' before switching to GPU mode." >&2
        exit 1
    fi
fi

# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
backup_cmake() {
    if [ ! -e "$CM.bak_kangd3" ]; then
        cp "$CM" "$CM.bak_kangd3"
    fi
}

apply_fmad_gpu() {
    local tmp="$CM.tmp_kangd3"
    if ! sed -E "/^# KANG-D3 pair d3\/kang$/,\$ s/--fmad=(true|false);--expt-relaxed-constexpr/--fmad=$FMAD;--expt-relaxed-constexpr/" "$CM" > "$tmp" ||
       ! mv "$tmp" "$CM"; then
        rm -f "$tmp"
        return 1
    fi
    echo "pair_d3_kang.cu: --fmad=$FMAD"
}

apply_fmad_cpu() {
    local tmp="$CM.tmp_kangd3"
    local opt_flag=""
    if [ "$FMAD" = "false" ]; then
        opt_flag="-ffp-contract=off"
    fi
    if ! sed -E "/^# KANG-D3 pair d3\/kang \(CPU-only\)/,\$ s/set\(_kangd3_cpu_fmad \"[^\"]*\"\)/set(_kangd3_cpu_fmad \"$opt_flag\")/" "$CM" > "$tmp" ||
       ! mv "$tmp" "$CM"; then
        rm -f "$tmp"
        return 1
    fi
    echo "pair_d3_kang.cpp: KANGD3_FMAD=$FMAD (${opt_flag:-default contraction})"
}

# ----------------------------------------------------------------------
# Copy sources (preflight passed)
# ----------------------------------------------------------------------
for f in pair_d3_kang.h d3_kang_gpu.cuh d3_kang_core.h d3_kang_pars.h d3_kang_elempar.h d3_kang_funcpar.h d3_kang_funcpar_m.h; do
    if cmp -s "$HERE/src/$f" "$LMP/src/$f"; then
        echo "unchanged src/$f"
    else
        cp "$HERE/src/$f" "$LMP/src/"
        echo "copied src/$f"
    fi
done

if [ "$CPU_ONLY" -eq 1 ]; then
    tmp_cpp="$LMP/src/pair_d3_kang.cpp.tmp_kangd3"
    {
        printf '#ifndef KANGD3_CPU_ONLY\n#define KANGD3_CPU_ONLY 1\n#endif\n'
        cat "$HERE/src/pair_d3_kang.cu"
    } > "$tmp_cpp"
    if [ -f "$LMP/src/pair_d3_kang.cpp" ] && cmp -s "$tmp_cpp" "$LMP/src/pair_d3_kang.cpp"; then
        rm -f "$tmp_cpp"
        echo "unchanged src/pair_d3_kang.cpp"
    else
        if ! mv "$tmp_cpp" "$LMP/src/pair_d3_kang.cpp"; then
            rm -f "$tmp_cpp"
            exit 1
        fi
        echo "generated src/pair_d3_kang.cpp (KANGD3_CPU_ONLY=1)"
    fi
else
    if cmp -s "$HERE/src/pair_d3_kang.cu" "$LMP/src/pair_d3_kang.cu"; then
        echo "unchanged src/pair_d3_kang.cu"
    else
        cp "$HERE/src/pair_d3_kang.cu" "$LMP/src/"
        echo "copied src/pair_d3_kang.cu"
    fi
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
fi

# ----------------------------------------------------------------------
# Update cmake/CMakeLists.txt
# ----------------------------------------------------------------------
if [ "$CPU_ONLY" -eq 1 ]; then
    if [ "$HAS_CPU_MARK" -eq 1 ]; then
        apply_fmad_cpu
        echo "CMakeLists.txt: d3/kang CPU-only block already present. Re-run cmake and rebuild LAMMPS."
        exit 0
    fi
    backup_cmake
    _cpu_fmad_val=""
    [ "$FMAD" = "false" ] && _cpu_fmad_val="-ffp-contract=off"
    cat >> "$CM" <<CMAKE

$MARK_CPU
# Opt-in CPU-only DFT-D3 pair style (https://github.com/dilab-pnu/KANG-D3). No CUDA required.
if(DEFINED CMAKE_CXX_STANDARD AND NOT CMAKE_CXX_STANDARD STREQUAL "" AND CMAKE_CXX_STANDARD LESS 17)
  message(FATAL_ERROR "pair d3/kang (CPU-only) requires CMAKE_CXX_STANDARD >= 17 (got \${CMAKE_CXX_STANDARD})")
endif()
get_target_property(_kangd3_lmp_srcs lammps SOURCES)
if(NOT _kangd3_lmp_srcs OR NOT ("\${LAMMPS_SOURCE_DIR}/pair_d3_kang.cpp" IN_LIST _kangd3_lmp_srcs OR "pair_d3_kang.cpp" IN_LIST _kangd3_lmp_srcs))
  target_sources(lammps PRIVATE \${LAMMPS_SOURCE_DIR}/pair_d3_kang.cpp)
endif()
set_property(TARGET lammps PROPERTY CXX_STANDARD 17)
set(_kangd3_cpu_fmad "$_cpu_fmad_val")
if(NOT _kangd3_cpu_fmad STREQUAL "" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
  set_property(SOURCE \${LAMMPS_SOURCE_DIR}/pair_d3_kang.cpp APPEND PROPERTY COMPILE_OPTIONS "\${_kangd3_cpu_fmad}")
endif()
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(lammps PRIVATE OpenMP::OpenMP_CXX)
endif()
CMAKE
    echo "CMakeLists.txt: appended CPU-only d3/kang block (backup: $CM.bak_kangd3)."
    echo "pair_d3_kang.cpp: KANGD3_FMAD=$FMAD (${_cpu_fmad_val:-default contraction})"
    echo "Re-run cmake and rebuild LAMMPS (use 'device cpu' in pair_style d3/kang)."
    exit 0
fi

# GPU CUDA mode
if [ "$HAS_GPU_MARK" -eq 1 ]; then
    apply_fmad_gpu
    if ! grep -qF '# KANG-D3 OpenMP' "$CM"; then
        cat >> "$CM" <<'CMAKE'

# KANG-D3 OpenMP (host device cpu support)
find_package(OpenMP)
if(OpenMP_CXX_FOUND AND OpenMP_CXX_FLAGS AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
  string(STRIP "${OpenMP_CXX_FLAGS}" _kangd3_omp_xc)
  string(REGEX REPLACE "[ \t]+" "," _kangd3_omp_xc "${_kangd3_omp_xc}")
  set_property(SOURCE ${LAMMPS_SOURCE_DIR}/pair_d3_kang.cu APPEND PROPERTY COMPILE_OPTIONS "-Xcompiler=${_kangd3_omp_xc}")
  target_link_libraries(lammps PRIVATE OpenMP::OpenMP_CXX)
endif()
CMAKE
    fi
    echo "CMakeLists.txt: d3/kang block already present. Re-run cmake and rebuild LAMMPS."
    exit 0
fi

if [ "$HAS_SEVENNET" -eq 1 ]; then
    backup_cmake
    python3 - "$CM" "$MARK_GPU" "$FMAD" <<'PY'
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
# KANG-D3 OpenMP (host device cpu support)
find_package(OpenMP)
if(OpenMP_CXX_FOUND AND OpenMP_CXX_FLAGS AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
  string(STRIP "${{OpenMP_CXX_FLAGS}}" _kangd3_omp_xc)
  string(REGEX REPLACE "[ \t]+" "," _kangd3_omp_xc "${{_kangd3_omp_xc}}")
  set_property(SOURCE ${{LAMMPS_SOURCE_DIR}}/pair_d3_kang.cu APPEND PROPERTY COMPILE_OPTIONS "-Xcompiler=${{_kangd3_omp_xc}}")
  target_link_libraries(lammps PRIVATE OpenMP::OpenMP_CXX)
endif()
'''
p.write_text(s.replace(anchor, anchor + '\n' + block))
PY
    echo "CMakeLists.txt: added pair_d3_kang.cu after the SevenNet GPU D3 block (backup: $CM.bak_kangd3)."
    echo "pair_d3_kang.cu: --fmad=$FMAD"
elif [ "$HAS_CU_GLOB" -eq 1 ]; then
    echo "CMakeLists.txt globs src/*.cu: nothing to add."
else
    backup_cmake
    cat >> "$CM" <<CMAKE

$MARK_GPU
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
    "(V100=70, T4/RTX20=75, A100=80, RTX30/A6000=86, RTX40/L40S=89, H100/H200=90, RTX50/Blackwell=120), "
    "or set KANGD3_CPU_ONLY=1 explicitly for a CPU-only build.")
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
# KANG-D3 OpenMP (host device cpu support)
find_package(OpenMP)
if(OpenMP_CXX_FOUND AND OpenMP_CXX_FLAGS AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
  string(STRIP "\${OpenMP_CXX_FLAGS}" _kangd3_omp_xc)
  string(REGEX REPLACE "[ \t]+" "," _kangd3_omp_xc "\${_kangd3_omp_xc}")
  set_property(SOURCE \${LAMMPS_SOURCE_DIR}/pair_d3_kang.cu APPEND PROPERTY COMPILE_OPTIONS "-Xcompiler=\${_kangd3_omp_xc}")
  target_link_libraries(lammps PRIVATE OpenMP::OpenMP_CXX)
endif()
CMAKE
    echo "CMakeLists.txt: appended a block that enables CUDA and builds pair_d3_kang.cu (backup: $CM.bak_kangd3)."
    echo "pair_d3_kang.cu: --fmad=$FMAD"
    echo "Configure with -D CMAKE_CUDA_ARCHITECTURES=<arch>, e.g. 89 for RTX 4090."
fi
echo "Re-run cmake and rebuild LAMMPS."
