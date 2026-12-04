// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- Tx81Dialect.h - Minimal TX81 dialect declarations --------*- C++ -*-===//

#ifndef TX81_DIALECT_H
#define TX81_DIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "tx81/Dialect/IR/Tx81Dialect.h.inc"

#define GET_OP_CLASSES
#include "tx81/Dialect/IR/Tx81Ops.h.inc"

#endif // TX81_DIALECT_H
