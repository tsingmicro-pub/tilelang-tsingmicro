# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

add_mlir_library(Tx81InsertBarrier
  InsertBarrier.cpp

  LINK_LIBS PUBLIC
  Tx81Analysis
  Tx81IR
  MLIRIR
  MLIRFuncDialect
  MLIRArithDialect
  MLIRLLVMDialect
  MLIRSCFDialect
  MLIRSupport
)

target_include_directories(Tx81InsertBarrier PUBLIC
  ${TSM_TX81_SOURCE_DIR}/include
)
