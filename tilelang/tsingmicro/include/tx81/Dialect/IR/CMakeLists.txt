# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

set(LLVM_TARGET_DEFINITIONS Tx81Ops.td)

mlir_tablegen(Tx81Ops.h.inc -gen-op-decls)
mlir_tablegen(Tx81Ops.cpp.inc -gen-op-defs)
mlir_tablegen(Tx81Dialect.h.inc -gen-dialect-decls)
mlir_tablegen(Tx81Dialect.cpp.inc -gen-dialect-defs)

add_public_tablegen_target(Tx81IncGen)
