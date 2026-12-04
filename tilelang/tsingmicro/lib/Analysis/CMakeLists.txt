# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

add_mlir_library(Tx81Analysis
  SpmAccess.cpp
  SpmSlack.cpp

  LINK_LIBS PUBLIC
  Tx81IR
  MLIRIR
  MLIRFuncDialect
  MLIRArithDialect
  MLIRLLVMDialect
  MLIRPass
  MLIRSupport
)

target_include_directories(Tx81Analysis PUBLIC
  ${TSM_TX81_SOURCE_DIR}/include
)
