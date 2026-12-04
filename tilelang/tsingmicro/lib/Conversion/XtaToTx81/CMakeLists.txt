# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

add_mlir_library(XtaToTx81
  XtaToTx81.cpp
  XtaSpmAllocate.cpp

  LINK_LIBS PUBLIC
  XtaDialect
  Tx81IR
  MLIRIR
  MLIRLLVMDialect
  MLIRFuncDialect
  MLIRArithDialect
  MLIRSCFDialect
  MLIRSupport
)

target_include_directories(XtaToTx81 PUBLIC
  ${TSM_TX81_SOURCE_DIR}/include
)
