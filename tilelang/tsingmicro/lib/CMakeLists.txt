# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

add_subdirectory(Analysis)
add_subdirectory(Dialect/IR)
add_subdirectory(Conversion/Tx81ToLLVM)
add_subdirectory(Conversion/XtaToTx81)
add_subdirectory(Conversion/XtaToCpu)
add_subdirectory(Transforms)

add_mlir_library(TsmInitAll
  InitAll.cpp

  LINK_LIBS PUBLIC
  Tx81IR
  XtaToTx81
  Tx81ToLLVM
  Tx81InsertBarrier
  Tx81Analysis
  XtaToCpu
  XtaDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRSCFDialect
  MLIRMemRefDialect
  MLIRMathDialect
  MLIRLLVMDialect
  MLIRIR
  MLIRSupport
)

target_include_directories(TsmInitAll PUBLIC
  ${TSM_TX81_SOURCE_DIR}/include
)
