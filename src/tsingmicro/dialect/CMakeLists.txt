# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

set(LLVM_TARGET_DEFINITIONS XtaOps.td)

mlir_tablegen(XtaOps.h.inc -gen-op-decls)
mlir_tablegen(XtaOps.cpp.inc -gen-op-defs)
mlir_tablegen(XtaAttrs.h.inc -gen-attrdef-decls)
mlir_tablegen(XtaAttrs.cpp.inc -gen-attrdef-defs)
mlir_tablegen(XtaDialect.h.inc -gen-dialect-decls)
mlir_tablegen(XtaDialect.cpp.inc -gen-dialect-defs)
mlir_tablegen(XtaEnums.h.inc -gen-enum-decls)
mlir_tablegen(XtaEnums.cpp.inc -gen-enum-defs)

add_public_tablegen_target(XtaIncGen)

add_mlir_dialect_library(XtaDialect
  XtaDialect.cpp

  ADDITIONAL_HEADER_DIRS
  ${CMAKE_CURRENT_SOURCE_DIR}

  DEPENDS
  XtaIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSupport
)

target_include_directories(XtaDialect PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_BINARY_DIR}
)
