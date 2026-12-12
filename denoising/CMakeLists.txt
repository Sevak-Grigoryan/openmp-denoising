cmake_minimum_required(VERSION 3.16)
project(denoise CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(denoise src/main.cpp src/filters.cpp src/sorting.cpp src/experiments.cpp)

if(MSVC)
  # Plain /openmp is OpenMP 2.0 only; the LLVM runtime supports tasks, simd and collapse.
  target_compile_options(denoise PRIVATE /openmp:llvm)
else()
  find_package(OpenMP REQUIRED)
  target_link_libraries(denoise PRIVATE OpenMP::OpenMP_CXX)
  target_compile_options(denoise PRIVATE -O3 -march=native)
endif()
