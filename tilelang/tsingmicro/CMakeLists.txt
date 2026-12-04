# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.20)
project(TsingMicroMLIR LANGUAGES CXX)

# Emit compile_commands.json so clangd can index this standalone build the same
# way it indexes the main tree (which sets this in the top-level CMakeLists.txt).
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Reuse compiler results across clean rebuilds when ccache is available. The
# main build already does this at the top level; mirror it for the standalone
# tsm-opt build and the vendored CRT cross-compilation.
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
  message(STATUS "Using ccache: ${CCACHE_PROGRAM}")
  if(NOT CMAKE_C_COMPILER_LAUNCHER)
    set(CMAKE_C_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
  endif()
  if(NOT CMAKE_CXX_COMPILER_LAUNCHER)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
  endif()
endif()

find_package(MLIR REQUIRED CONFIG)
find_package(LLVM REQUIRED CONFIG)

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(AddLLVM)
include(AddMLIR)

# Roots used by the TX81 dialect/conversion CMake files so the same targets
# work in this standalone tree and when nested under the main TileLang build.
set(TSM_TX81_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(TSM_TX81_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}")

include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${TSM_TX81_SOURCE_DIR}/include)
include_directories(${TSM_TX81_BINARY_DIR}/include)

# Reuse the main xta dialect sources in the tsm-opt build so the
# xta-to-tx81 pass can be tested without the full TileLang build.
add_subdirectory(
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src/tsingmicro/dialect
  ${CMAKE_CURRENT_BINARY_DIR}/xta_dialect
)

add_subdirectory(include/tx81/Dialect/IR)
add_subdirectory(lib)
add_subdirectory(bin)

include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/Tx81Crt.cmake)
tsm_add_tx81_crt(${CMAKE_CURRENT_SOURCE_DIR}/crt)
