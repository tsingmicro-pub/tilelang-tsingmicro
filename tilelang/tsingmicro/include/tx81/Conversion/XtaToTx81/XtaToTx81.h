// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- XtaToTx81.h - xta to TX81 lowering -------------*- C++ -*-===//

#ifndef TX81_CONVERSION_XTATOTX81_H
#define TX81_CONVERSION_XTATOTX81_H

#include <memory>

namespace mlir {
class Pass;

namespace tx81 {

std::unique_ptr<Pass> createXtaSpmAllocatePass();
void registerXtaSpmAllocatePasses();

std::unique_ptr<Pass> createXtaToTx81Pass();
void registerXtaToTx81Passes();

} // namespace tx81
} // namespace mlir

#endif // TX81_CONVERSION_XTATOTX81_H
