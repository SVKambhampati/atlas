cmake_minimum_required(VERSION 3.20)
project(atlas LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(ATLAS_SANITIZE "Build with ASan + UBSan" OFF)
option(ATLAS_TSAN "Build with ThreadSanitizer" OFF)
option(ATLAS_AVX2 "Enable AVX2/FMA kernels on x86-64" OFF)
option(ATLAS_TESTS "Build GoogleTest suite" ON)
option(ATLAS_BENCH "Build Google Benchmark microbenchmarks" ON)
option(ATLAS_PYTHON "Build pybind11 module" OFF)

add_compile_options(-Wall -Wextra)
if(ATLAS_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined)
  add_link_options(-fsanitize=address,undefined)
endif()
if(ATLAS_TSAN)
  add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
  add_link_options(-fsanitize=thread)
endif()
if(ATLAS_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  add_compile_options(-mavx2 -mfma)
endif()

find_package(Threads REQUIRED)

# The engine. No ANN library is linked here or anywhere below.
add_library(atlas_core STATIC cpp/src/kernels.cpp cpp/src/pool.cpp cpp/src/index.cpp cpp/src/snapshot.cpp)
target_include_directories(atlas_core PUBLIC cpp/include)
target_link_libraries(atlas_core PUBLIC Threads::Threads)

# Standalone offline benchmark CLI on seeded synthetic vectors.
add_executable(atlas_bench cpp/bench/atlas_bench.cpp)
target_link_libraries(atlas_bench PRIVATE atlas_core)
target_include_directories(atlas_bench PRIVATE cpp/bench)

include(FetchContent)
if(ATLAS_TESTS)
  FetchContent_Declare(googletest URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
                       DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  enable_testing()
  add_executable(atlas_tests cpp/tests/test_exact.cpp cpp/tests/test_hnsw.cpp cpp/tests/test_snapshot.cpp
                             cpp/tests/test_concurrency.cpp)
  target_link_libraries(atlas_tests PRIVATE atlas_core GTest::gtest_main)
  target_include_directories(atlas_tests PRIVATE cpp/bench)
  include(GoogleTest)
  gtest_discover_tests(atlas_tests DISCOVERY_TIMEOUT 60)
endif()

if(ATLAS_BENCH)
  FetchContent_Declare(benchmark URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz
                       DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(benchmark)
  add_executable(atlas_microbench cpp/bench/microbench.cpp)
  target_include_directories(atlas_microbench PRIVATE cpp/bench)
  target_link_libraries(atlas_microbench PRIVATE atlas_core benchmark::benchmark)
endif()

if(ATLAS_PYTHON)
  find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
  # get_cmake_dir() is unquoted; `-m pybind11 --cmakedir` quotes paths containing spaces.
  execute_process(COMMAND ${Python_EXECUTABLE} -c "import pybind11; print(pybind11.get_cmake_dir())"
                  OUTPUT_VARIABLE _pb11 OUTPUT_STRIP_TRAILING_WHITESPACE)
  set(pybind11_DIR "${_pb11}" CACHE PATH "" FORCE)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_atlas bindings/module.cpp)
  target_link_libraries(_atlas PRIVATE atlas_core)
  set_target_properties(_atlas PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/atlas)
endif()
