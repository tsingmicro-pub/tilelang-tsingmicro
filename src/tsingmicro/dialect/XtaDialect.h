// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- XtaDialect.h - xta dialect declarations -------------*- C++ -*-===//

#ifndef XTA_DIALECT_H
#define XTA_DIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "XtaDialect.h.inc"

#include "XtaEnums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "XtaAttrs.h.inc"

#define GET_OP_CLASSES
#include "XtaOps.h.inc"

#endif // XTA_DIALECT_H
