# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.20)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(TsmInterfaceMLIR LANGUAGES CXX)
  set(TSM_MLIR_STANDALONE ON)
else()
  set(TSM_MLIR_STANDALONE OFF)
endif()

# Emit compile_commands.json so clangd can index this standalone build the same
# way it indexes the main tree (which sets this in the top-level CMakeLists.txt).
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# The main build enables ccache at the top level. Enable it here too when this
# project is configured on its own (for example the native-layer build).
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
find_package(Python COMPONENTS Interpreter Development.Module QUIET)

find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND AND Python_EXECUTABLE)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE _tsm_pybind11_cmakedir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  if(_tsm_pybind11_cmakedir)
    list(APPEND CMAKE_PREFIX_PATH "${_tsm_pybind11_cmakedir}")
    find_package(pybind11 CONFIG REQUIRED)
  endif()
endif()
if(NOT pybind11_FOUND)
  message(FATAL_ERROR
    "The TSM MLIR layer requires pybind11. Install it and pass "
    "-Dpybind11_DIR=$(python3 -m pybind11 --cmakedir), or disable TSM_USE_MLIR.")
endif()

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(AddLLVM)
include(AddMLIR)

include_directories(${MLIR_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/dialect)

if(TSM_MLIR_STANDALONE)
  set(_tsm_mlir_test_default ON)
else()
  set(_tsm_mlir_test_default OFF)
endif()
option(TSM_MLIR_BUILD_TEST
  "Build the TSM MLIR C++ smoke test"
  ${_tsm_mlir_test_default})

add_subdirectory(dialect)
add_subdirectory(builder)

# TX81 dialect + conversion used by the in-process JIT pipeline inside
# tilelang_tsm_exchange (same targets as the standalone tsm-opt build).
set(TSM_TX81_SOURCE_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}/../../tilelang/tsingmicro")
set(TSM_TX81_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/tx81")
include_directories(
  "${TSM_TX81_SOURCE_DIR}/include"
  "${TSM_TX81_BINARY_DIR}/include"
)
add_subdirectory(
  "${TSM_TX81_SOURCE_DIR}/include/tx81/Dialect/IR"
  "${TSM_TX81_BINARY_DIR}/include/tx81/Dialect/IR"
)
add_subdirectory(
  "${TSM_TX81_SOURCE_DIR}/lib"
  "${TSM_TX81_BINARY_DIR}/lib"
)

add_subdirectory(python)
if(TSM_MLIR_BUILD_TEST)
  add_subdirectory(test)
endif()

include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/Tx81Crt.cmake)
tsm_add_tx81_crt(${CMAKE_CURRENT_SOURCE_DIR}/../../tilelang/tsingmicro/crt)
