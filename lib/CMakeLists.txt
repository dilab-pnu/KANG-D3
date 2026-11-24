# Standalone KANG-D3 library (libkangd3.so) for Python and other programs.
#   cmake -S lib -B build-lib -D CMAKE_CUDA_ARCHITECTURES=89
#   cmake --build build-lib -j
# The library is also copied into python/kangd3/ so that the Python package finds it.
cmake_minimum_required(VERSION 3.18)
project(kangd3 LANGUAGES CXX CUDA)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  message(FATAL_ERROR "set -D CMAKE_CUDA_ARCHITECTURES=<arch> (e.g. 80, 86, 89, 90, 120)")
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

find_package(CUDAToolkit REQUIRED)
find_package(OpenMP)

add_library(kangd3 SHARED kangd3_capi.cu)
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
    target_compile_options(kangd3 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${OpenMP_CXX_FLAGS}>)
    target_link_libraries(kangd3 PRIVATE OpenMP::OpenMP_CXX)
  endif()
endif()
set_target_properties(kangd3 PROPERTIES PUBLIC_HEADER kangd3.h)
install(TARGETS kangd3 LIBRARY DESTINATION lib PUBLIC_HEADER DESTINATION include)

add_custom_command(TARGET kangd3 POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:kangd3> ${CMAKE_CURRENT_SOURCE_DIR}/../python/kangd3/
  COMMENT "copy libkangd3 into python/kangd3/")
