// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- SpmSlack.h - TX81 SPM placement slack report ------------*- C++ -*-===//
//
// Read-only analysis: how much of the allocated SPM high water is placement
// slack (holes inside a barrier-delimited region) rather than a genuinely
// simultaneous live set? This is the P0' gate for the SPM lifetime design: if
// the peak region already tiles the high water, no compaction can help.
//
//===----------------------------------------------------------------------===//

#ifndef TX81_ANALYSIS_SPMSLACK_H
#define TX81_ANALYSIS_SPMSLACK_H

#include <memory>

namespace mlir {
class Pass;

namespace tx81 {

std::unique_ptr<Pass> createTx81SpmSlackPass();
void registerTx81SpmSlackPasses();

} // namespace tx81
} // namespace mlir

#endif // TX81_ANALYSIS_SPMSLACK_H
