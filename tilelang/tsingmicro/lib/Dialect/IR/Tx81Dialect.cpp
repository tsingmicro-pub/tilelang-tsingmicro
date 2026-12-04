// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- Tx81Dialect.cpp - Minimal TX81 dialect implementation ----*- C++ -*-===//

#include "tx81/Dialect/IR/Tx81Dialect.h"

#include "mlir/IR/DialectImplementation.h"

#include "tx81/Dialect/IR/Tx81Dialect.cpp.inc"

using namespace mlir;
using namespace mlir::tx81;

#define GET_OP_CLASSES
#include "tx81/Dialect/IR/Tx81Ops.cpp.inc"

void Tx81Dialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "tx81/Dialect/IR/Tx81Ops.cpp.inc"
      >();
}
