// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- GemmChannelLayout.h - GEMM channel alignment rules -----*- C++ -*-===//
//
// The NE has no stride register: the innermost stored axis of each GEMM operand
// is its channel axis, and the engine reads it as whole alignment blocks plus,
// when the extent is not a whole number of blocks, one padded remainder block.
// These helpers are shared by xta-spm-allocate (scratch sizing) and
// xta-to-tx81 (norm decision and c0_align argument).
//
//===----------------------------------------------------------------------===//

#ifndef TX81_CONVERSION_XTATOTX81_GEMMCHANNELLAYOUT_H
#define TX81_CONVERSION_XTATOTX81_GEMMCHANNELLAYOUT_H

#include <algorithm>
#include <cstdint>

namespace mlir::tx81 {

// The engine's channel layout uses 128-wide blocks for int8 and 64-wide blocks
// for the 16/32-bit formats.
inline int64_t channelAlignBase(int64_t elementBytes) {
  return elementBytes == 1 ? 128 : 64;
}

// The alignment tier (4/8/16/32/64, or 128 for int8) of a remainder width.
inline int64_t channelAlignTier(int64_t value, int64_t base) {
  if (value <= 0)
    return 0;
  int64_t tier = 4;
  while (tier < value)
    tier <<= 1;
  return std::min(tier, base);
}

// Whole blocks plus the padded remainder block.
inline int64_t alignedChannelExtent(int64_t extent, int64_t base) {
  return (extent / base) * base + channelAlignTier(extent % base, base);
}

// A direct (row-major) operand must be exactly one alignment tier; everything
// else is re-laid through channel norm into an aligned scratch.
inline bool needsChannelNorm(int64_t extent, int64_t base) {
  return extent > base || alignedChannelExtent(extent, base) != extent;
}

// Width of the padded remainder block, or 0 when the extent divides evenly.
inline int64_t channelRemainderAlign(int64_t extent, int64_t base) {
  return channelAlignTier(extent % base, base);
}

} // namespace mlir::tx81

#endif // TX81_CONVERSION_XTATOTX81_GEMMCHANNELLAYOUT_H
