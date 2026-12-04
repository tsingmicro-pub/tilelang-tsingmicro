// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- SpmAccess.h - TX81 SPM access model ---------------------*- C++ -*-===//
//
// The single SPM access model shared by the barrier pass and the SPM
// placement analysis. Both passes must agree on what an op touches; keeping
// one implementation is what makes the barrier report and the placement
// report comparable (see
// docs/compiler_internals/tsm_mlir_tx81_spm_lifetime.md).
//
//===----------------------------------------------------------------------===//

#ifndef TX81_ANALYSIS_SPMACCESS_H
#define TX81_ANALYSIS_SPMACCESS_H

#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>

namespace mlir {
class Operation;

namespace tx81 {
namespace spm {

// SPM geometry. Every SPM address the backend emits is `kSpmBase + offset`;
// the allocator may hand out at most kSpmAllocatableBytes starting at offset
// 0, and the global-fill staging owns the fixed window above it.
constexpr int64_t kSpmBase = 0x10000;
constexpr int64_t kSpmTotalBytes = 3 * 1024 * 1024;
constexpr int64_t kSpmWindowBytes = 0x10000;
constexpr int64_t kFillScratchBytes = kSpmWindowBytes;
constexpr int64_t kSpmAllocatableBytes =
    kSpmTotalBytes - 2 * kSpmWindowBytes - kFillScratchBytes;
constexpr int64_t kFillScratchAddress = kSpmBase + kSpmAllocatableBytes;

/// The command engine an op dispatches to. The engine decides which NCC queue
/// orders the access; see the barrier design.
enum class Engine { NE, CT, DMA, Software, Scalar, Semantic, Other };

const char *engineName(Engine engine);

/// One SPM access. `bytes` is a conservative extent: when only a base range is
/// known (a dynamic offset inside a buffer) the whole buffer is reported.
struct Access {
  int64_t addr;
  int64_t bytes;
  bool write;
};

/// What one op touches, in the form both passes consume.
struct OpAccess {
  Engine engine = Engine::Other;
  bool data = false;
  bool gap = false;
  bool cpu = false;
  bool unknownCpu = false;
  bool semanticBarrier = false;
  SmallVector<Access, 6> spm;
  Value ddrOrigin;
  bool ddrRead = false;
  bool ddrWrite = false;
};

/// Classify one op. SPM accesses whose address cannot be resolved are omitted
/// and counted in `unknown`.
OpAccess analyzeOp(Operation *op, bool gatherScatterAsync, int64_t &unknown);

} // namespace spm
} // namespace tx81
} // namespace mlir

#endif // TX81_ANALYSIS_SPMACCESS_H
