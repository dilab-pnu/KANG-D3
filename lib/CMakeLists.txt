# Standalone KANG-D3 library (libkangd3.so / libkangd3.dylib / kangd3.dll) for Python and other programs.
#   CUDA build (default): cmake -S lib -B build-lib -DKANGD3_CUDA=ON [-DCMAKE_CUDA_ARCHITECTURES=89]
#   CPU-only (opt-in):    cmake -S lib -B build-lib-cpu -DKANGD3_CUDA=OFF
#   cmake --build <build-dir> -j
# The library is also copied into python/kangd3/ when KANGD3_COPY_TO_PYTHON=ON.
cmake_minimum_required(VERSION 3.18)

set(KANGD3_CUDA "ON" CACHE STRING "Enable CUDA GPU backend (ON or OFF)")
if(NOT KANGD3_CUDA MATCHES "^(ON|OFF)$")
  message(FATAL_ERROR "KANG-D3: KANGD3_CUDA must be strictly 'ON' or 'OFF' (got '${KANGD3_CUDA}')")
endif()

if(KANGD3_CUDA STREQUAL "OFF")
  message(STATUS "KANG-D3: CPU-ONLY build (CUDA disabled explicitly via KANGD3_CUDA=OFF)")
  project(kangd3 LANGUAGES CXX)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
  endif()
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)

  find_package(OpenMP)

  add_library(kangd3 SHARED kangd3_capi_cpu.cpp)
  target_compile_definitions(kangd3 PRIVATE KANGD3_BUILDING_DLL)
  target_include_directories(kangd3 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src ${CMAKE_CURRENT_SOURCE_DIR})

  option(KANGD3_FMAD "allow fused multiply-add contraction in CPU-only builds" ON)
  if(NOT KANGD3_FMAD AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(kangd3 PRIVATE -ffp-contract=off)
  endif()
  if(OpenMP_CXX_FOUND)
    target_link_libraries(kangd3 PRIVATE OpenMP::OpenMP_CXX)
  else()
    message(STATUS "KANG-D3: OpenMP not found; CPU-only library will run single-threaded")
  endif()
else()
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    if(DEFINED ENV{KANGD3_CUDA_ARCH} AND NOT "$ENV{KANGD3_CUDA_ARCH}" STREQUAL "")
      string(REGEX REPLACE "^sm_?" "" _kangd3_arch "$ENV{KANGD3_CUDA_ARCH}")
      set(CMAKE_CUDA_ARCHITECTURES "${_kangd3_arch}")
    elseif(DEFINED ENV{CUDAARCHS} AND NOT "$ENV{CUDAARCHS}" STREQUAL "")
      set(CMAKE_CUDA_ARCHITECTURES "$ENV{CUDAARCHS}")
    else()
      find_program(_KANGD3_NVIDIA_SMI nvidia-smi)
      if(_KANGD3_NVIDIA_SMI)
        execute_process(
          COMMAND "${_KANGD3_NVIDIA_SMI}" --query-gpu=compute_cap --format=csv,noheader
          OUTPUT_VARIABLE _KANGD3_CC
          OUTPUT_STRIP_TRAILING_WHITESPACE
          ERROR_QUIET
        )
        if(_KANGD3_CC MATCHES "^([0-9]+)\\.([0-9]+)")
          set(CMAKE_CUDA_ARCHITECTURES "${CMAKE_MATCH_1}${CMAKE_MATCH_2}")
          message(STATUS "KANG-D3: auto-detected GPU architecture sm_${CMAKE_CUDA_ARCHITECTURES} via nvidia-smi")
        endif()
      endif()
    endif()
  endif()
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    message(FATAL_ERROR
      "KANG-D3: could not auto-detect an NVIDIA GPU (no nvidia-smi). Pass "
      "-D CMAKE_CUDA_ARCHITECTURES=<arch> or set CUDAARCHS=<arch> "
      "(V100=70, T4/RTX20=75, A100=80, RTX30/A6000=86, RTX40/L40S=89, H100/H200=90, RTX50/Blackwell=120), "
      "or pass -DKANGD3_CUDA=OFF explicitly for a CPU-only build.")
  endif()

  project(kangd3 LANGUAGES CXX CUDA)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
  endif()
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CUDA_STANDARD 17)

  find_package(CUDAToolkit REQUIRED)
  find_package(OpenMP)

  add_library(kangd3 SHARED kangd3_capi.cu)
  target_compile_definitions(kangd3 PRIVATE KANGD3_BUILDING_DLL)
  target_include_directories(kangd3 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(kangd3 PRIVATE CUDA::cudart_static)
  if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    # fused multiply-add: up to 6 % faster, same fp32 accuracy against fp64 (python/tests/compare_libs.py).
    # -D KANGD3_FMAD=OFF compiles with --fmad=false
    option(KANGD3_FMAD "compile with --fmad=true" ON)
    if(KANGD3_FMAD)
      target_compile_options(kangd3 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=true --expt-relaxed-constexpr>)
    else()
      target_compile_options(kangd3 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false --expt-relaxed-constexpr>)
    endif()
    if(OpenMP_CXX_FOUND)
      if(OpenMP_CXX_FLAGS)
        string(STRIP "${OpenMP_CXX_FLAGS}" _kangd3_omp_xc)
        string(REGEX REPLACE "[ \t]+" "," _kangd3_omp_xc "${_kangd3_omp_xc}")
        target_compile_options(kangd3 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${_kangd3_omp_xc}>)
      endif()
      target_link_libraries(kangd3 PRIVATE OpenMP::OpenMP_CXX)
    endif()
  endif()
endif()

set_target_properties(kangd3 PROPERTIES PUBLIC_HEADER kangd3.h WINDOWS_EXPORT_ALL_SYMBOLS ON)
install(TARGETS kangd3 LIBRARY DESTINATION lib PUBLIC_HEADER DESTINATION include)

option(KANGD3_COPY_TO_PYTHON "copy libkangd3 into python/kangd3/" ON)
if(KANGD3_COPY_TO_PYTHON)
  add_custom_command(TARGET kangd3 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:kangd3> ${CMAKE_CURRENT_SOURCE_DIR}/../python/kangd3/
    COMMENT "copy libkangd3 into python/kangd3/")
endif()
