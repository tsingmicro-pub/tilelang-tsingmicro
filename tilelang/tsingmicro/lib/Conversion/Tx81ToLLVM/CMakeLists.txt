# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

add_mlir_library(Tx81ToLLVM
  Tx81ToLLVM.cpp

  LINK_LIBS PUBLIC
  Tx81IR
  MLIRIR
  MLIRLLVMDialect
  MLIRTransforms
  MLIRFuncDialect
  MLIRArithDialect
  MLIRSupport
)

target_include_directories(Tx81ToLLVM PUBLIC
  ${TSM_TX81_SOURCE_DIR}/include
)
