# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

add_mlir_library(XtaToCpu
  XtaToCpu.cpp

  LINK_LIBS PUBLIC
  XtaDialect
  MLIRIR
  MLIRFuncDialect
  MLIRArithDialect
  MLIRSCFDialect
  MLIRMemRefDialect
  MLIRMathDialect
  MLIRSupport
)

target_include_directories(XtaToCpu PUBLIC
  ${TSM_TX81_SOURCE_DIR}/include
)
