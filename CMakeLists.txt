cmake_minimum_required(VERSION 3.20)
project(sparse_recompute LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Benchmarks are meaningless in Debug; default to Release.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Threads REQUIRED)
find_package(OpenMP REQUIRED)

# ---- hash dependencies --------------------------------------------------------

include(FetchContent)

# BLAKE3: the official C implementation (BLAKE3-team/BLAKE3, c/ directory),
# built from a pinned release. URL_HASH makes the download fail loudly if the
# archive ever changes. To upgrade: change the version, then update the hash
# (sha256 of the new tarball).
set(BLAKE3_USE_TBB OFF CACHE BOOL "" FORCE)  # single-threaded hash: the project measures its own parallelism
FetchContent_Declare(blake3
  URL https://github.com/BLAKE3-team/BLAKE3/archive/refs/tags/1.8.9.tar.gz
  URL_HASH SHA256=e5c4e4cc0cf38530aa34ed9db3579e0bcfb8a130029f724196a7e8ec9be69748
  SOURCE_SUBDIR c
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(blake3)

# SHA-256 from OpenSSL: disabled for now (see include/hashes.hpp). To bring
# it back, uncomment this and add OpenSSL::Crypto to sr's libraries below.
# find_package(OpenSSL 3.0 REQUIRED COMPONENTS Crypto)

# Core library: hashes, transfer_log, workload generation and recomputation algorithms. The tree
# itself is a header-only template (include/tree.hpp).
add_library(sr
  src/hashes.cpp
  src/transfers.cpp
  src/workload.cpp
  src/topdown.cpp
  src/parallel.cpp
  # Reference algorithms (naive, bottom-up dedup), kept for comparison.
  src/baselines/naive.cpp
  src/baselines/bottom_up.cpp
)
target_include_directories(sr PUBLIC include)
target_link_libraries(sr PUBLIC Threads::Threads OpenMP::OpenMP_CXX BLAKE3::blake3)
if(MSVC)
  target_compile_options(sr PRIVATE /W4)
else()
  target_compile_options(sr PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Small driver for manual experiments.
add_executable(sr_main src/main.cpp)
target_link_libraries(sr_main PRIVATE sr)

# Correctness tests (plain asserts, run via ctest).
enable_testing()
add_executable(correctness tests/correctness.cpp)
target_link_libraries(correctness PRIVATE sr)
# Keep asserts active even in Release builds of the test binary.
target_compile_options(correctness PRIVATE -UNDEBUG)
add_test(NAME correctness COMMAND correctness)

# Checks that BLAKE3 links and gives the published test vector.
add_executable(hash_deps tests/hash_deps.cpp)
target_link_libraries(hash_deps PRIVATE sr)
target_compile_options(hash_deps PRIVATE -UNDEBUG)
add_test(NAME hash_deps COMMAND hash_deps)

# Benchmark harness -> writes CSV to results/.
add_executable(benchmark benchmarks/benchmark.cpp)
target_link_libraries(benchmark PRIVATE sr)
