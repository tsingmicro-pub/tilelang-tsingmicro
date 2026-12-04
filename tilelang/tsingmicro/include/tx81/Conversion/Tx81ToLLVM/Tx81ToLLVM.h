// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- Tx81ToLLVM.h - TX81 to CRT call lowering -----------------*- C++ -*-===//

#ifndef TX81_CONVERSION_TX81TOLLVM_H
#define TX81_CONVERSION_TX81TOLLVM_H

#include <memory>

namespace mlir {
class Pass;

namespace tx81 {

std::unique_ptr<Pass> createTx81ToLLVMPass();
void registerTx81ToLLVMPasses();

} // namespace tx81
} // namespace mlir

#endif // TX81_CONVERSION_TX81TOLLVM_H
