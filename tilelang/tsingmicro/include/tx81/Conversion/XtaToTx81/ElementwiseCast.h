// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- ElementwiseCast.h - pure narrowing cast detection -------*- C++ -*-===//
//
// The emitter writes a plain `cast(x)` store as `xta.elementwise add 0` into
// the output buffer. When the single input is already f32 and the output is
// f16/bf16, the lowering can convert the input directly: computing through an
// f32 result shadow would reserve a full-size temp for an operation that has
// no arithmetic. Both the allocator and the lowering must agree on this
// predicate, or the allocator reserves a shadow the lowering never writes.
//
//===----------------------------------------------------------------------===//

#ifndef TX81_CONVERSION_XTATOTX81_ELEMENTWISECAST_H
#define TX81_CONVERSION_XTATOTX81_ELEMENTWISECAST_H

#include "XtaDialect.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"

namespace mlir {
namespace tx81 {

inline bool isZeroScalar(Attribute value) {
  if (auto floatValue = dyn_cast<FloatAttr>(value))
    return floatValue.getValue().isZero();
  if (auto intValue = dyn_cast<IntegerAttr>(value))
    return intValue.getInt() == 0;
  return false;
}

/// True when the op only narrows one f32 input (`add` of scalar 0).
inline bool isPureNarrowCast(xta::ElementwiseOp op) {
  if (op.getOp() != xta::ElementwiseKind::Add)
    return false;
  if (op.getBroadcast().value_or(xta::BroadcastKind::None) !=
      xta::BroadcastKind::Scalar)
    return false;
  if (op.getInputs().size() != 1)
    return false;
  auto value = op.getValue();
  if (!value || !isZeroScalar(*value))
    return false;
  auto outputType = dyn_cast<MemRefType>(op.getOutput().getType());
  if (!outputType || !(outputType.getElementType().isF16() ||
                       outputType.getElementType().isBF16()))
    return false;
  auto inputType = dyn_cast<MemRefType>(op.getInputs()[0].getType());
  return inputType && inputType.getElementType().isF32();
}

} // namespace tx81
} // namespace mlir

#endif // TX81_CONVERSION_XTATOTX81_ELEMENTWISECAST_H
