// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- BlockedLayout.h - engine blocked layout on buffers ---------*- C++
//-*-===//
//
// A buffer is in the engine's channel-blocked layout when either its
// `xta.alloc` says so, or it is a kernel parameter annotated with
// `xta.layout = #xta.layout<"channel_blocked">` (a pre-packed weight, see
// tsm_mlir_tx81_blocked_prepack.md). The allocator and the lowering must use
// the same predicate: one reserves the channel-norm scratch, the other fills
// it, and a mismatch leaves SPM reserved but untouched.
//
//===----------------------------------------------------------------------===//

#ifndef TX81_CONVERSION_XTATOTX81_BLOCKEDLAYOUT_H
#define TX81_CONVERSION_XTATOTX81_BLOCKEDLAYOUT_H

#include "XtaDialect.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir {
namespace tx81 {

/// The layout kind of a buffer, from its alloc or its parameter annotation.
inline StringRef layoutKind(Value value) {
  if (auto alloc = value.getDefiningOp<xta::AllocOp>()) {
    if (auto layout = alloc.getLayoutAttr())
      return layout.getKind().getValue();
    return {};
  }
  auto argument = dyn_cast<BlockArgument>(value);
  if (!argument)
    return {};
  auto func = dyn_cast<func::FuncOp>(argument.getOwner()->getParentOp());
  if (!func)
    return {};
  auto layout = dyn_cast_or_null<xta::LayoutAttr>(
      func.getArgAttr(argument.getArgNumber(), "xta.layout"));
  if (!layout)
    return {};
  return layout.getKind().getValue();
}

inline bool isBlockedLayout(Value value) {
  return layoutKind(value) == "channel_blocked";
}

} // namespace tx81
} // namespace mlir

#endif // TX81_CONVERSION_XTATOTX81_BLOCKEDLAYOUT_H
