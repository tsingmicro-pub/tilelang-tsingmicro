// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- InsertBarrier.h - TX81 barrier analysis/insertion ------*- C++ -*-===//

#ifndef TX81_TRANSFORMS_INSERTBARRIER_H
#define TX81_TRANSFORMS_INSERTBARRIER_H

#include <memory>

namespace mlir {
class Pass;

namespace tx81 {

std::unique_ptr<Pass> createTx81InsertBarrierPass();
void registerTx81InsertBarrierPasses();

} // namespace tx81
} // namespace mlir

#endif // TX81_TRANSFORMS_INSERTBARRIER_H
