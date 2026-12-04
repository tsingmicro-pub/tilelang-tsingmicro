// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- XtaToCpu.cpp - xta to host MLIR lowering (second-backend spike) ---===//
//
// Lowers the backend-neutral xta tile interface to host memref/SCF/arith/math
// operations. The pass is deliberately small: it accepts the alloc/copy/fill/
// elementwise/unary/program_id/sync subset and rejects every other xta
// operation, layout, and attribute with an explicit diagnostic. It exists to
// prove that the xta interface is not TX81-specific.
//
//===----------------------------------------------------------------------===//

#include "xta/Conversion/XtaToCpu/XtaToCpu.h"

#include "XtaDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <functional>

using namespace mlir;

namespace {

constexpr const char *kSupportedOps =
    "the CPU spike supports alloc, copy, fill, elementwise, unary, "
    "program_id, and sync";

bool isXtaOp(Operation *op) {
  return op->getDialect() && op->getDialect()->getNamespace() == "xta";
}

/// Create a nested scf.for nest over `shape` and run `body` with the
/// induction variables.
void emitLoopNest(OpBuilder &builder, Location loc, ArrayRef<int64_t> shape,
                  unsigned dim, SmallVectorImpl<Value> &indices,
                  llvm::function_ref<void(OpBuilder &, ArrayRef<Value>)> body) {
  if (dim == shape.size()) {
    body(builder, indices);
    return;
  }
  Value lower = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value upper = builder.create<arith::ConstantIndexOp>(loc, shape[dim]);
  Value step = builder.create<arith::ConstantIndexOp>(loc, 1);
  builder.create<scf::ForOp>(
      loc, lower, upper, step, ValueRange{},
      [&](OpBuilder &nested, Location nestedLoc, Value induction, ValueRange) {
        indices.push_back(induction);
        emitLoopNest(nested, nestedLoc, shape, dim + 1, indices, body);
        indices.pop_back();
        nested.create<scf::YieldOp>(nestedLoc);
      });
}

/// Emit `lhs op rhs` for the elementwise kind.
Value applyBinary(OpBuilder &builder, Location loc, xta::ElementwiseKind kind,
                  Value lhs, Value rhs) {
  Type type = lhs.getType();
  if (isa<FloatType>(type)) {
    switch (kind) {
    case xta::ElementwiseKind::Add:
      return builder.create<arith::AddFOp>(loc, lhs, rhs);
    case xta::ElementwiseKind::Sub:
      return builder.create<arith::SubFOp>(loc, lhs, rhs);
    case xta::ElementwiseKind::Mul:
      return builder.create<arith::MulFOp>(loc, lhs, rhs);
    case xta::ElementwiseKind::Div:
      return builder.create<arith::DivFOp>(loc, lhs, rhs);
    case xta::ElementwiseKind::Max:
      return builder.create<arith::MaximumFOp>(loc, lhs, rhs);
    case xta::ElementwiseKind::Min:
      return builder.create<arith::MinimumFOp>(loc, lhs, rhs);
    }
  }
  if (type.isInteger()) {
    switch (kind) {
    case xta::ElementwiseKind::Add:
      return builder.create<arith::AddIOp>(loc, lhs, rhs);
    case xta::ElementwiseKind::Sub:
      return builder.create<arith::SubIOp>(loc, lhs, rhs);
    case xta::ElementwiseKind::Mul:
      return builder.create<arith::MulIOp>(loc, lhs, rhs);
    case xta::ElementwiseKind::Div:
      return builder.create<arith::DivSIOp>(loc, lhs, rhs);
    case xta::ElementwiseKind::Max:
      return builder.create<arith::MaxSIOp>(loc, lhs, rhs);
    case xta::ElementwiseKind::Min:
      return builder.create<arith::MinSIOp>(loc, lhs, rhs);
    }
  }
  return Value();
}

/// Emit the unary op. The CPU spike keeps unary to f32 where the math dialect
/// has a direct mapping.
Value applyUnary(OpBuilder &builder, Location loc, xta::UnaryKind kind,
                 Value input) {
  Type type = input.getType();
  switch (kind) {
  case xta::UnaryKind::Abs:
    return builder.create<math::AbsFOp>(loc, input);
  case xta::UnaryKind::Sqrt:
    return builder.create<math::SqrtOp>(loc, input);
  case xta::UnaryKind::Rsqrt:
    return builder.create<math::RsqrtOp>(loc, input);
  case xta::UnaryKind::Exp:
    return builder.create<math::ExpOp>(loc, input);
  case xta::UnaryKind::Exp2:
    return builder.create<math::Exp2Op>(loc, input);
  case xta::UnaryKind::Log2:
    return builder.create<math::Log2Op>(loc, input);
  case xta::UnaryKind::Ln:
    return builder.create<math::LogOp>(loc, input);
  case xta::UnaryKind::Tanh:
    return builder.create<math::TanhOp>(loc, input);
  case xta::UnaryKind::Neg:
    return builder.create<arith::NegFOp>(loc, input);
  case xta::UnaryKind::Recip: {
    Value one =
        builder.create<arith::ConstantOp>(loc, builder.getFloatAttr(type, 1.0));
    return builder.create<arith::DivFOp>(loc, one, input);
  }
  case xta::UnaryKind::Sigmoid: {
    Value one =
        builder.create<arith::ConstantOp>(loc, builder.getFloatAttr(type, 1.0));
    Value negated = builder.create<arith::NegFOp>(loc, input);
    Value exponent = builder.create<math::ExpOp>(loc, negated);
    Value shifted = builder.create<arith::AddFOp>(loc, one, exponent);
    return builder.create<arith::DivFOp>(loc, one, shifted);
  }
  }
  return Value();
}

/// Map output loop indices to the operand indices for a broadcast kind.
/// The caller validates the shapes first.
void mapOperandIndices(ArrayRef<Value> outputIndices, int64_t operandRank,
                       xta::BroadcastKind broadcast, ArrayRef<int64_t> axes,
                       SmallVectorImpl<Value> &indices) {
  switch (broadcast) {
  case xta::BroadcastKind::Inner:
    indices.append(outputIndices.end() - operandRank, outputIndices.end());
    break;
  case xta::BroadcastKind::Outer:
    indices.append(outputIndices.begin(), outputIndices.begin() + operandRank);
    break;
  case xta::BroadcastKind::Axes:
    for (int64_t axis : axes)
      indices.push_back(outputIndices[axis]);
    break;
  default:
    indices.append(outputIndices.begin(), outputIndices.end());
    break;
  }
}

LogicalResult verifyBroadcastShape(Operation *op, MemRefType operandType,
                                   xta::BroadcastKind broadcast,
                                   ArrayRef<int64_t> axes,
                                   ArrayRef<int64_t> outputShape) {
  ArrayRef<int64_t> operandShape = operandType.getShape();
  if (broadcast == xta::BroadcastKind::Inner) {
    if (operandType.getRank() >= static_cast<int64_t>(outputShape.size()) ||
        !outputShape.take_back(operandType.getRank()).equals(operandShape))
      return op->emitError(
          "inner broadcast operand must match the output suffix");
    return success();
  }
  if (broadcast == xta::BroadcastKind::Outer) {
    if (operandType.getRank() >= static_cast<int64_t>(outputShape.size()) ||
        !outputShape.take_front(operandType.getRank()).equals(operandShape))
      return op->emitError(
          "outer broadcast operand must match the output prefix");
    return success();
  }
  if (broadcast == xta::BroadcastKind::Axes) {
    if (static_cast<int64_t>(axes.size()) != operandType.getRank())
      return op->emitError("axes broadcast operand rank does not match axes");
    for (size_t index = 0; index < axes.size(); ++index) {
      if (axes[index] < 0 ||
          axes[index] >= static_cast<int64_t>(outputShape.size()))
        return op->emitError("axes broadcast axis is out of range");
      if (outputShape[axes[index]] != operandShape[index])
        return op->emitError(
            "axes broadcast operand shape does not match the axes");
    }
  }
  return success();
}

class XtaToCpuPass : public PassWrapper<XtaToCpuPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(XtaToCpuPass)

  StringRef getArgument() const final { return "xta-to-cpu"; }
  StringRef getDescription() const final {
    return "Lower the xta tile interface to host memref/SCF/arith (second "
           "backend spike)";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, scf::SCFDialect, memref::MemRefDialect,
                    math::MathDialect>();
  }

  void runOnOperation() override {
    bool failed = false;
    for (auto func : getOperation().getOps<func::FuncOp>()) {
      if (!lowerFunction(func)) {
        failed = true;
        break;
      }
      // Any remaining xta op is outside the spike subset.
      func.walk([&](Operation *op) {
        if (failed || !isXtaOp(op))
          return;
        op->emitError("xta-to-cpu does not support '")
            << op->getName() << "'; " << kSupportedOps;
        failed = true;
      });
      if (failed)
        break;
    }
    if (failed)
      signalPassFailure();
  }

private:
  static std::optional<StringRef> layoutKind(Operation *op) {
    if (auto alloc = dyn_cast<xta::AllocOp>(op)) {
      if (auto layout = alloc.getLayout())
        return layout->getKind().getValue();
      return std::nullopt;
    }
    if (auto copy = dyn_cast<xta::CopyOp>(op)) {
      if (auto layout = copy.getLayout())
        return layout->getKind().getValue();
      return std::nullopt;
    }
    return std::nullopt;
  }

  bool checkLayout(Operation *op) {
    if (auto kind = layoutKind(op)) {
      if (*kind != "row_major") {
        op->emitError("xta-to-cpu supports only the row_major layout, got '")
            << *kind << "'";
        return false;
      }
    }
    return true;
  }

  bool lowerFunction(func::FuncOp func) {
    IRRewriter rewriter(&getContext());
    for (Operation &op :
         llvm::make_early_inc_range(func.getBody().front().getOperations())) {
      if (auto alloc = dyn_cast<xta::AllocOp>(op)) {
        if (!lowerAlloc(alloc, rewriter))
          return false;
      } else if (auto copy = dyn_cast<xta::CopyOp>(op)) {
        if (!lowerCopy(copy, rewriter))
          return false;
      } else if (auto fill = dyn_cast<xta::FillOp>(op)) {
        if (!lowerFill(fill, rewriter))
          return false;
      } else if (auto elementwise = dyn_cast<xta::ElementwiseOp>(op)) {
        if (!lowerElementwise(elementwise, rewriter))
          return false;
      } else if (auto unary = dyn_cast<xta::UnaryOp>(op)) {
        if (!lowerUnary(unary, rewriter))
          return false;
      } else if (auto programId = dyn_cast<xta::ProgramIdOp>(op)) {
        rewriter.setInsertionPoint(programId);
        Value zero = rewriter.create<arith::ConstantOp>(
            programId.getLoc(),
            rewriter.getIntegerAttr(programId.getResult().getType(), 0));
        programId.getResult().replaceAllUsesWith(zero);
        rewriter.eraseOp(programId);
      } else if (isa<xta::SyncOp>(op)) {
        rewriter.eraseOp(&op);
      }
    }
    return true;
  }

  bool lowerAlloc(xta::AllocOp alloc, IRRewriter &rewriter) {
    if (!checkLayout(alloc))
      return false;
    auto memrefType = dyn_cast<MemRefType>(alloc.getResult().getType());
    if (!memrefType || !memrefType.hasStaticShape() ||
        !memrefType.getLayout().isIdentity()) {
      alloc.emitError(
          "xta-to-cpu requires a static identity-layout allocation");
      return false;
    }
    rewriter.setInsertionPoint(alloc);
    auto newAlloc =
        rewriter.create<memref::AllocOp>(alloc.getLoc(), memrefType);
    if (auto alignment = alloc.getAlignmentAttr()) {
      newAlloc->setAttr("alignment", alignment);
    }
    alloc.getResult().replaceAllUsesWith(newAlloc.getResult());
    rewriter.eraseOp(alloc);
    return true;
  }

  bool lowerCopy(xta::CopyOp copy, IRRewriter &rewriter) {
    if (!checkLayout(copy))
      return false;
    auto srcType = dyn_cast<MemRefType>(copy.getSrc().getType());
    auto dstType = dyn_cast<MemRefType>(copy.getDst().getType());
    if (!srcType || !dstType || !srcType.hasStaticShape() ||
        !dstType.hasStaticShape() || !srcType.getLayout().isIdentity() ||
        !dstType.getLayout().isIdentity()) {
      copy.emitError("xta-to-cpu requires static identity-layout copies");
      return false;
    }
    if (srcType.getShape() != dstType.getShape() ||
        srcType.getElementType() != dstType.getElementType()) {
      copy.emitError(
          "xta-to-cpu copy requires matching shapes and element types");
      return false;
    }
    rewriter.setInsertionPoint(copy);
    rewriter.create<memref::CopyOp>(copy.getLoc(), copy.getSrc(),
                                    copy.getDst());
    rewriter.eraseOp(copy);
    return true;
  }

  bool lowerFill(xta::FillOp fill, IRRewriter &rewriter) {
    auto dstType = dyn_cast<MemRefType>(fill.getDst().getType());
    if (!dstType || !dstType.hasStaticShape() ||
        !dstType.getLayout().isIdentity()) {
      fill.emitError("xta-to-cpu fill requires a static memref");
      return false;
    }
    rewriter.setInsertionPoint(fill);
    SmallVector<Value> indices;
    emitLoopNest(rewriter, fill.getLoc(), dstType.getShape(), 0, indices,
                 [&](OpBuilder &builder, ArrayRef<Value> loopIndices) {
                   builder.create<memref::StoreOp>(fill.getLoc(),
                                                   fill.getValue(),
                                                   fill.getDst(), loopIndices);
                 });
    rewriter.eraseOp(fill);
    return true;
  }

  bool lowerElementwise(xta::ElementwiseOp op, IRRewriter &rewriter) {
    auto outType = dyn_cast<MemRefType>(op.getOutput().getType());
    if (!outType || !outType.hasStaticShape() ||
        !outType.getLayout().isIdentity()) {
      op.emitError("xta-to-cpu elementwise requires a static memref");
      return false;
    }
    auto broadcast = op.getBroadcast().value_or(xta::BroadcastKind::None);
    SmallVector<Value, 2> inputs(op.getInputs().begin(), op.getInputs().end());
    auto outputShape = outType.getShape();

    if (broadcast == xta::BroadcastKind::Scalar) {
      if (inputs.size() != 1 || !op.getValue()) {
        op.emitError("scalar broadcast requires one input and a value");
        return false;
      }
      rewriter.setInsertionPoint(op);
      Value scalar = rewriter.create<arith::ConstantOp>(
          op.getLoc(), cast<TypedAttr>(*op.getValue()));
      SmallVector<Value> indices;
      emitLoopNest(rewriter, op.getLoc(), outputShape, 0, indices,
                   [&](OpBuilder &builder, ArrayRef<Value> loopIndices) {
                     Value lhs = builder.create<memref::LoadOp>(
                         op.getLoc(), inputs[0], loopIndices);
                     Value result = applyBinary(builder, op.getLoc(),
                                                op.getOp(), lhs, scalar);
                     builder.create<memref::StoreOp>(
                         op.getLoc(), result, op.getOutput(), loopIndices);
                   });
      rewriter.eraseOp(op);
      return true;
    }

    if (inputs.size() != 2) {
      op.emitError("elementwise requires two inputs");
      return false;
    }
    auto type0 = dyn_cast<MemRefType>(inputs[0].getType());
    auto type1 = dyn_cast<MemRefType>(inputs[1].getType());
    if (!type0 || !type1 || !type0.hasStaticShape() ||
        !type1.hasStaticShape()) {
      op.emitError("elementwise inputs must be static memrefs");
      return false;
    }
    bool full0 = type0.getShape().equals(outputShape);
    bool full1 = type1.getShape().equals(outputShape);
    if (broadcast == xta::BroadcastKind::None) {
      if (!full0 || !full1) {
        op.emitError("no-broadcast elementwise requires two full buffers");
        return false;
      }
    } else if (full0 == full1) {
      op.emitError("elementwise requires exactly one full-shape input");
      return false;
    }
    unsigned fullIndex = full0 ? 0 : 1;
    unsigned broadcastIndex = 1 - fullIndex;
    auto broadcastType = cast<MemRefType>(inputs[broadcastIndex].getType());
    SmallVector<int64_t, 4> axes;
    if (broadcast == xta::BroadcastKind::Axes) {
      if (!op.getAxes()) {
        op.emitError("axes broadcast requires an axes attribute");
        return false;
      }
      axes.assign(op.getAxes()->begin(), op.getAxes()->end());
    }
    if (broadcast != xta::BroadcastKind::None &&
        failed(verifyBroadcastShape(op, broadcastType, broadcast, axes,
                                    outputShape)))
      return false;

    rewriter.setInsertionPoint(op);
    SmallVector<Value> indices;
    int64_t broadcastRank = broadcastType.getRank();
    emitLoopNest(rewriter, op.getLoc(), outputShape, 0, indices,
                 [&](OpBuilder &builder, ArrayRef<Value> loopIndices) {
                   SmallVector<Value> broadcastIndices;
                   mapOperandIndices(loopIndices, broadcastRank, broadcast,
                                     axes, broadcastIndices);
                   Value lhs = builder.create<memref::LoadOp>(
                       op.getLoc(), inputs[fullIndex], loopIndices);
                   Value rhs = builder.create<memref::LoadOp>(
                       op.getLoc(), inputs[broadcastIndex], broadcastIndices);
                   Value result =
                       applyBinary(builder, op.getLoc(), op.getOp(), lhs, rhs);
                   builder.create<memref::StoreOp>(op.getLoc(), result,
                                                   op.getOutput(), loopIndices);
                 });
    rewriter.eraseOp(op);
    return true;
  }

  bool lowerUnary(xta::UnaryOp op, IRRewriter &rewriter) {
    auto inType = dyn_cast<MemRefType>(op.getInput().getType());
    auto outType = dyn_cast<MemRefType>(op.getOutput().getType());
    if (!inType || !outType || !inType.hasStaticShape() ||
        !outType.hasStaticShape() || !inType.getLayout().isIdentity() ||
        !outType.getLayout().isIdentity()) {
      op.emitError("xta-to-cpu unary requires static memrefs");
      return false;
    }
    if (inType.getShape() != outType.getShape()) {
      op.emitError("xta-to-cpu unary requires matching shapes");
      return false;
    }
    if (!inType.getElementType().isF32()) {
      op.emitError("xta-to-cpu supports f32 unary only (second-backend "
                   "spike); got ")
          << inType.getElementType();
      return false;
    }
    rewriter.setInsertionPoint(op);
    SmallVector<Value> indices;
    emitLoopNest(rewriter, op.getLoc(), inType.getShape(), 0, indices,
                 [&](OpBuilder &builder, ArrayRef<Value> loopIndices) {
                   Value input = builder.create<memref::LoadOp>(
                       op.getLoc(), op.getInput(), loopIndices);
                   Value result =
                       applyUnary(builder, op.getLoc(), op.getOp(), input);
                   builder.create<memref::StoreOp>(op.getLoc(), result,
                                                   op.getOutput(), loopIndices);
                 });
    rewriter.eraseOp(op);
    return true;
  }
};

} // namespace

namespace mlir::xta {

std::unique_ptr<Pass> createXtaToCpuPass() {
  return std::make_unique<XtaToCpuPass>();
}

void registerXtaToCpuPasses() { PassRegistration<XtaToCpuPass>(); }

} // namespace mlir::xta
