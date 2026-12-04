# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

add_mlir_dialect_library(Tx81IR
  Tx81Dialect.cpp

  DEPENDS
  Tx81IncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSupport
)

target_include_directories(Tx81IR PUBLIC
  ${TSM_TX81_SOURCE_DIR}/include
  ${TSM_TX81_BINARY_DIR}/include
)
