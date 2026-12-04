// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- XtaDialect.cpp - xta dialect implementation --------*- C++ -*-===//

#include "XtaDialect.h"

#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

#include "XtaDialect.cpp.inc"
#include "XtaEnums.cpp.inc"

using namespace mlir;
using namespace mlir::xta;

#define GET_ATTRDEF_CLASSES
#include "XtaAttrs.cpp.inc"

#define GET_OP_CLASSES
#include "XtaOps.cpp.inc"

namespace {
// Comparisons share the elementwise op but write a numeric 1.0/0.0 mask in an
// f32 output. Their operands stay floating point; an integer comparison would
// have to round through f32 and is refused at this layer.
bool isCompareKind(ElementwiseKind kind) {
  switch (kind) {
  case ElementwiseKind::Eq:
  case ElementwiseKind::Ne:
  case ElementwiseKind::Lt:
  case ElementwiseKind::Le:
  case ElementwiseKind::Gt:
  case ElementwiseKind::Ge:
    return true;
  default:
    return false;
  }
}
} // namespace

LogicalResult ProgramIdOp::verify() {
  if (getAxis() > 2)
    return emitOpError("axis must be 0, 1, or 2");
  return success();
}

void LoopOp::build(OpBuilder &builder, OperationState &state, Value upper) {
  state.addOperands(upper);
  Region *body = state.addRegion();
  Block *block = new Block();
  block->addArgument(builder.getI64Type(), state.location);
  body->push_back(block);
}

LogicalResult LoopOp::verify() {
  Block &body = getBody().front();
  if (body.getNumArguments() != 1 ||
      !body.getArgument(0).getType().isInteger(64))
    return emitOpError("body must take one i64 induction variable");
  if (!isa<YieldOp>(body.getTerminator()))
    return emitOpError("body must end with xta.yield");
  return success();
}

LogicalResult AllocOp::verify() {
  if (auto alignment = getAlignmentAttr(); alignment && alignment.getInt() <= 0)
    return emitOpError("alignment must be positive");
  if (auto layout = getLayoutAttr();
      layout && layout.getKind().getValue().empty())
    return emitOpError("layout kind must not be empty");
  return success();
}

LogicalResult CopyOp::verify() {
  auto src = cast<MemRefType>(getSrc().getType());
  auto dst = cast<MemRefType>(getDst().getType());
  if (src.getElementType() != dst.getElementType())
    return emitOpError("source and destination element types must match");
  return success();
}

LogicalResult CopyRegionOp::verify() {
  auto src = cast<MemRefType>(getSrc().getType());
  auto dst = cast<MemRefType>(getDst().getType());
  if (src.getElementType() != dst.getElementType())
    return emitOpError("source and destination element types must match");
  auto extents = getExtents();
  auto srcStrides = getSrcStrides();
  auto dstStrides = getDstStrides();
  if (extents.empty())
    return emitOpError("copy_region requires at least one extent");
  if (srcStrides.size() != extents.size() ||
      dstStrides.size() != extents.size())
    return emitOpError("copy_region strides must match the extent rank");
  for (int64_t extent : extents)
    if (extent <= 0)
      return emitOpError("copy_region extents must be positive");
  // One side is usually the whole SPM tile (its buffer shape equals the
  // extents) and the other a region of a larger row-major buffer. When the
  // tile covers a whole extent on both sides the copy is fully contiguous and
  // still needs the offsets (the start index can be dynamic), so accept it.
  // A leading axis of extent one carries no data, so a [1, H, W] tile and the
  // [H, W] extents of a plane it copies describe the same region.
  auto stripUnits = [](llvm::ArrayRef<int64_t> shape) {
    size_t first = 0;
    while (first + 1 < shape.size() && shape[first] == 1)
      ++first;
    return shape.drop_front(first);
  };
  auto matchesShape = [&](MemRefType type) {
    return stripUnits(llvm::ArrayRef<int64_t>(type.getShape())) ==
           stripUnits(llvm::ArrayRef<int64_t>(extents));
  };
  if (matchesShape(src) == matchesShape(dst)) {
    if (matchesShape(src) && matchesShape(dst))
      return success();
    return emitOpError(
        "copy_region requires exactly one side whose buffer shape equals "
        "the extents (the contiguous tile)");
  }
  return success();
}

LogicalResult Copy1dOp::verify() {
  auto src = cast<MemRefType>(getSrc().getType());
  auto dst = cast<MemRefType>(getDst().getType());
  if (src.getElementType() != dst.getElementType())
    return emitOpError("source and destination element types must match");
  if (!getCount().getType().isInteger(32))
    return emitOpError("count must be i32");
  return success();
}

LogicalResult LoadScalarOp::verify() {
  auto src = cast<MemRefType>(getSrc().getType());
  if (!src.getElementType().isInteger())
    return emitOpError("load_scalar requires an integer element type");
  return success();
}

LogicalResult FillOp::verify() {
  auto dst = cast<MemRefType>(getDst().getType());
  if (dst.getElementType() != getValue().getType())
    return emitOpError(
        "fill value type must match the destination element type");
  return success();
}

LogicalResult ElementwiseOp::verify() {
  auto output = cast<MemRefType>(getOutput().getType());
  auto elementType = output.getElementType();
  auto broadcast = getBroadcast().value_or(BroadcastKind::None);
  auto inputs = getInputs();

  if (isCompareKind(getOp())) {
    if (!elementType.isF32())
      return emitOpError("compare requires an f32 output mask");
    for (Value input : inputs) {
      auto inputType = cast<MemRefType>(input.getType());
      Type inputElement = inputType.getElementType();
      if (!inputElement.isF16() && !inputElement.isBF16() &&
          !inputElement.isF32() && !inputElement.isInteger(8))
        return emitOpError("compare supports float16, bfloat16, float32, and "
                           "int8 operands only");
    }
  }

  auto value = getValue();
  if (broadcast == BroadcastKind::Scalar) {
    if (inputs.size() != 1)
      return emitOpError("scalar broadcast requires exactly one input buffer");
    if (!value)
      return emitOpError("scalar broadcast requires a value attribute");
    if (auto floatAttr = dyn_cast<FloatAttr>(*value)) {
      if (floatAttr.getType() != elementType)
        return emitOpError(
            "scalar value type must match the output element type");
    } else if (auto intAttr = dyn_cast<IntegerAttr>(*value)) {
      if (intAttr.getType() != elementType)
        return emitOpError(
            "scalar value type must match the output element type");
    } else {
      return emitOpError("scalar broadcast value must be a float or integer");
    }
  } else {
    if (inputs.size() != 2)
      return emitOpError("elementwise requires two input buffers");
    if (value)
      return emitOpError("only scalar broadcast carries a value attribute");
  }

  if (broadcast == BroadcastKind::Axes) {
    auto axes = getAxes();
    if (!axes || axes->empty())
      return emitOpError("axes broadcast requires a non-empty axes attribute");
    int64_t outputRank = output.getRank();
    SmallVector<int64_t, 4> expectedShape;
    int64_t previous = -1;
    for (int64_t axis : *axes) {
      if (axis <= previous || axis >= outputRank)
        return emitOpError(
            "axes broadcast axes must be strictly increasing and in range");
      previous = axis;
      expectedShape.push_back(output.getShape()[axis]);
    }
    // Exactly one input is the full-shape operand; the other one must match
    // the output shape restricted to `axes`.
    int broadcastInputs = 0;
    for (Value input : inputs) {
      auto inputType = cast<MemRefType>(input.getType());
      if (inputType.getShape().equals(expectedShape))
        ++broadcastInputs;
    }
    if (broadcastInputs != 1)
      return emitOpError(
          "axes broadcast requires exactly one operand with the axes shape");
    int fullInputs = 0;
    for (Value input : inputs) {
      auto inputType = cast<MemRefType>(input.getType());
      if (inputType.getShape().equals(output.getShape()))
        ++fullInputs;
    }
    if (fullInputs != 1)
      return emitOpError(
          "axes broadcast requires exactly one full-shape operand");
  } else if (getAxes()) {
    return emitOpError("axes are only valid for an axes broadcast");
  }

  for (Value input : inputs) {
    auto inputType = cast<MemRefType>(input.getType());
    Type inputElement = inputType.getElementType();
    if (inputElement == elementType)
      continue;
    // The CT engine has no integer vector arithmetic: an integer input to an
    // f32 elementwise op is converted into an f32 shadow during lowering (the
    // dequant epilogue), and an integer output converts the f32 result back
    // (the requantized epilogue). Other mixed types are rejected.
    bool integerToFloat = elementType.isF32() && (inputElement.isInteger(8) ||
                                                  inputElement.isInteger(32));
    bool floatToInteger =
        (elementType.isInteger(8) || elementType.isInteger(32)) &&
        (inputElement.isF32() || inputElement.isInteger(8) ||
         inputElement.isInteger(32));
    bool floatNarrowing =
        (elementType.isF16() || elementType.isBF16()) && inputElement.isF32();
    bool floatWidening =
        elementType.isF32() && (inputElement.isF16() || inputElement.isBF16());
    if (!integerToFloat && !floatToInteger && !floatNarrowing && !floatWidening)
      return emitOpError("input and output element types must match");
  }
  return success();
}

LogicalResult SelectOp::verify() {
  auto condition = cast<MemRefType>(getCondition().getType());
  auto trueValue = cast<MemRefType>(getTrueValue().getType());
  auto falseValue = cast<MemRefType>(getFalseValue().getType());
  auto output = cast<MemRefType>(getOutput().getType());
  if (!condition.getElementType().isF32() ||
      !trueValue.getElementType().isF32() ||
      !falseValue.getElementType().isF32() || !output.getElementType().isF32())
    return emitOpError("select requires f32 buffers");
  if (!condition.hasStaticShape() || !trueValue.hasStaticShape() ||
      !falseValue.hasStaticShape() || !output.hasStaticShape())
    return emitOpError("select requires static shapes");
  if (condition.getShape() != output.getShape() ||
      trueValue.getShape() != output.getShape() ||
      falseValue.getShape() != output.getShape())
    return emitOpError("select operands must share the output shape");
  return success();
}

LogicalResult UnaryOp::verify() {
  auto input = cast<MemRefType>(getInput().getType());
  auto output = cast<MemRefType>(getOutput().getType());
  auto elementType = input.getElementType();
  if (elementType != output.getElementType())
    return emitOpError("input and output element types must match");
  if (!elementType.isF16() && !elementType.isBF16() && !elementType.isF32())
    return emitOpError("unary operations require a float16, bfloat16, or "
                       "float32 element type");
  if (input.getShape() != output.getShape())
    return emitOpError("input and output shapes must match");
  return success();
}

LogicalResult ReduceOp::verify() {
  auto src = cast<MemRefType>(getSrc().getType());
  auto dst = cast<MemRefType>(getDst().getType());
  auto axis = getAxis();
  if (axis < 0 || axis >= src.getRank())
    return emitOpError("axis must be within the source rank");
  auto elementType = src.getElementType();
  if (elementType != dst.getElementType())
    return emitOpError("source and destination element types must match");
  if (!elementType.isF32() && !elementType.isF16() && !elementType.isBF16())
    return emitOpError("reduce supports float16, bfloat16, and float32 only");
  // The non-innermost engine path treats the trailing axes as its channel
  // dimension and rounds the extent up to the next 4/8/16/32/64 tier, so any
  // other trailing extent reads the wrong stride. reduce_mul runs a
  // stride-generic CRT software loop and is exempt.
  if (getKind() != ReduceKind::Mul && axis != src.getRank() - 1) {
    int64_t trailing = 1;
    for (int64_t i = axis + 1; i < src.getRank(); ++i)
      trailing *= src.getShape()[i];
    if (trailing != 4 && trailing != 8 && trailing != 16 && trailing != 32 &&
        trailing != 64)
      return emitOpError("non-innermost reduce requires a trailing extent of "
                         "4, 8, 16, 32, or 64, got ")
             << trailing;
  }
  int64_t expected = 1;
  for (int64_t i = 0; i < src.getRank(); ++i)
    if (i != axis)
      expected *= src.getShape()[i];
  if (dst.getNumElements() != expected)
    return emitOpError("destination element count must equal the source size "
                       "without the reduced axis");
  return success();
}

LogicalResult PadOp::verify() {
  auto src = cast<MemRefType>(getSrc().getType());
  auto dst = cast<MemRefType>(getDst().getType());
  if (src.getElementType() != dst.getElementType())
    return emitOpError("source and destination element types must match");
  auto elementType = src.getElementType();
  if (!elementType.isF32() && !elementType.isF16() && !elementType.isBF16())
    return emitOpError("pad supports float16, bfloat16, and float32 only");
  if (getInner() <= 0)
    return emitOpError("inner must be positive");
  int64_t srcElements = src.getNumElements();
  int64_t dstElements = dst.getNumElements();
  if (srcElements % getInner() != 0)
    return emitOpError("inner must divide the source element count");
  int64_t lanes = srcElements / getInner();
  if (lanes == 0 || dstElements % lanes != 0)
    return emitOpError(
        "the destination element count must be a multiple of the lane count");
  int64_t dstInner = dstElements / lanes;
  auto fill = getFill();
  if (dstInner > getInner() && !fill)
    return emitOpError("padding a wider destination requires a fill value");
  if (dstInner <= getInner() && fill)
    return emitOpError("a fill value is only valid when padding wider");
  if (fill) {
    if (auto floatAttr = dyn_cast<FloatAttr>(*fill)) {
      if (floatAttr.getType() != elementType)
        return emitOpError("fill value type must match the element type");
    } else if (auto intAttr = dyn_cast<IntegerAttr>(*fill)) {
      if (intAttr.getType() != elementType)
        return emitOpError("fill value type must match the element type");
    } else {
      return emitOpError("fill value must be a float or integer");
    }
  }
  return success();
}

LogicalResult CumsumOp::verify() {
  auto src = cast<MemRefType>(getSrc().getType());
  auto dst = cast<MemRefType>(getDst().getType());
  if (src.getShape() != dst.getShape())
    return emitOpError("source and destination shapes must match");
  auto elementType = src.getElementType();
  if (elementType != dst.getElementType())
    return emitOpError("source and destination element types must match");
  if (!elementType.isF32() && !elementType.isF16() && !elementType.isBF16())
    return emitOpError("cumsum supports float16, bfloat16, and float32 only");
  if (getAxis() < 0 || getAxis() >= src.getRank())
    return emitOpError("cumsum axis is out of range");
  return success();
}

namespace {

// The NE instruction accepts M/N/K up to 16384. The per-tile SPM capacity check
// is the practical gate: any combination that does not fit is rejected at
// compile time.
constexpr int64_t kMaxGemmExtent = 16384;

// M is a non-channel axis: it neither needs channel normalization nor an
// alignment base, so it is bounded only by the engine limit and SPM capacity.
bool isSupportedGemmDim(int64_t dim) {
  return dim >= 4 && dim <= kMaxGemmExtent;
}

// K and N may be any extent in range. When one is an operand's channel axis it
// is re-laid through channel norm: whole alignment blocks plus, when the extent
// is not a multiple of the base, a padded remainder block (c0_align != 0).
bool isSupportedGemmK(int64_t dim) { return dim >= 4 && dim <= kMaxGemmExtent; }
bool isSupportedGemmN(int64_t dim) { return dim >= 4 && dim <= kMaxGemmExtent; }

// A channel extent is consumed directly when it already matches an alignment
// tier (4/8/16/32/64); every other extent is re-laid through channel norm,
// including extents that are not multiples of the base (the padded remainder
// block).
bool isSupportedGemmChannel(int64_t dim) {
  return dim >= 4 && dim <= kMaxGemmExtent;
}

// int8 uses a 128-element channel alignment base with the same tier rules, so
// any extent in range is re-laid through the 128-wide channel norm, including
// a padded remainder block.
bool isSupportedInt8GemmChannel(int64_t dim) {
  return dim >= 4 && dim <= kMaxGemmExtent;
}

} // namespace

LogicalResult GemmOp::verify() {
  auto aType = cast<MemRefType>(getSrcA().getType());
  auto bType = cast<MemRefType>(getSrcB().getType());
  auto cType = cast<MemRefType>(getDst().getType());
  if (!aType.hasStaticShape() || !bType.hasStaticShape() ||
      !cType.hasStaticShape())
    return emitOpError("gemm requires static buffer shapes");
  if (aType.getRank() < 2 || bType.getRank() < 2 || cType.getRank() < 2)
    return emitOpError("gemm requires rank-2 or higher buffers");

  for (int64_t i = 0; i < aType.getRank() - 2; ++i)
    if (aType.getShape()[i] != 1)
      return emitOpError("gemm requires all leading A dimensions to be 1");
  for (int64_t i = 0; i < bType.getRank() - 2; ++i)
    if (bType.getShape()[i] != 1)
      return emitOpError("gemm requires all leading B dimensions to be 1");
  for (int64_t i = 0; i < cType.getRank() - 2; ++i)
    if (cType.getShape()[i] != 1)
      return emitOpError("gemm requires all leading C dimensions to be 1");

  auto aElement = aType.getElementType();
  auto bElement = bType.getElementType();
  auto cElement = cType.getElementType();
  if (aElement != bElement)
    return emitOpError("gemm requires A and B to share one element type");
  bool int8Inputs = aElement.isInteger(8);
  bool f32Inputs = aElement.isF32();
  if (!aElement.isF16() && !aElement.isBF16() && !int8Inputs && !f32Inputs)
    return emitOpError("gemm supports float16, bfloat16, int8, or float32 "
                       "inputs; other element types are not supported");
  if (int8Inputs) {
    if (!cElement.isInteger(32))
      return emitOpError("int8 gemm requires an int32 accumulator/output");
  } else if (!cElement.isF32()) {
    return emitOpError("gemm v1 requires a float32 accumulator/output");
  }

  int64_t m = getM();
  int64_t n = getN();
  int64_t k = getK();
  bool transposeA = getTransposeAAttr().getValue();
  bool transposeB = getTransposeBAttr().getValue();

  // int8 has no functional transpose path in the engine, so xta-to-tx81
  // materializes the native layouts with a gather-scatter when the stored
  // layouts are transposed (T4-B). The native channel axis of both operands is
  // K in that case.

  // The engine has no stride register: the innermost stored axis of each
  // operand is its channel axis. Transposes move the channel axis: A's is K
  // (M when transposed), B's is N (K when transposed), and C's is always N.
  // Each operand is normalized independently when its own channel extent does
  // not already match an alignment tier, so all transpose combinations are
  // legal. Each operand has its own alignment base: 128 for int8, 64 for the
  // 16/32-bit formats. C is the accumulator (f32 or int32), so it always uses
  // 64. The int8 native layout is materialized in 128-wide blocks, including a
  // padded remainder block when K is not a multiple of 128.
  auto checkChannel = [&](StringRef operand, StringRef axis, int64_t extent,
                          bool int8Channel) -> LogicalResult {
    if (int8Channel) {
      if (isSupportedInt8GemmChannel(extent))
        return success();
      return emitOpError()
             << "gemm " << operand << " channel axis " << axis << " = "
             << extent
             << " must be in [4, 16384] for int8; extents that match an "
                "alignment tier (4/8/16/32/64/128) are consumed directly, and "
                "every other extent is re-laid through the 128-wide channel "
                "norm with a padded remainder block";
    }
    if (isSupportedGemmChannel(extent))
      return success();
    return emitOpError()
           << "gemm " << operand << " channel axis " << axis << " = " << extent
           << " must be in [4, 16384]; extents that match an alignment tier "
              "(4/8/16/32/64) are consumed directly, and every other extent "
              "is re-laid through channel norm with a padded remainder block";
  };
  // int8 materializes both operands in the native layout, whose channel is K;
  // f16/bf16 keep the stored channel axis. C is always N.
  if (failed(checkChannel("A", int8Inputs ? "K" : (transposeA ? "M" : "K"),
                          int8Inputs ? k : (transposeA ? m : k), int8Inputs)) ||
      failed(checkChannel("B", int8Inputs ? "K" : (transposeB ? "K" : "N"),
                          int8Inputs ? k : (transposeB ? k : n), int8Inputs)) ||
      failed(checkChannel("C", "N", n, /*int8Channel=*/false)))
    return failure();
  if (!isSupportedGemmDim(m))
    return emitOpError("gemm requires M to be in [4, 16384]");
  if (!isSupportedGemmN(n))
    return emitOpError("gemm requires N to be in [4, 16384]");
  if (!isSupportedGemmK(k))
    return emitOpError("gemm requires K to be in [4, 16384]");

  auto aShape = aType.getShape();
  auto bShape = bType.getShape();
  auto cShape = cType.getShape();
  auto aRows = aShape[aType.getRank() - 2];
  auto aCols = aShape[aType.getRank() - 1];
  auto bRows = bShape[bType.getRank() - 2];
  auto bCols = bShape[bType.getRank() - 1];
  if (transposeA ? (aRows != k || aCols != m) : (aRows != m || aCols != k))
    return emitOpError() << "gemm A stored shape must be "
                         << (transposeA ? "KxM" : "MxK") << ", got " << aRows
                         << "x" << aCols;
  if (transposeB ? (bRows != n || bCols != k) : (bRows != k || bCols != n))
    return emitOpError() << "gemm B stored shape must be "
                         << (transposeB ? "NxK" : "KxN") << ", got " << bRows
                         << "x" << bCols;
  if (cShape[cType.getRank() - 2] != m || cShape[cType.getRank() - 1] != n)
    return emitOpError("gemm C shape must be MxN");
  return success();
}

LogicalResult AtomicOp::verify() {
  auto src = cast<MemRefType>(getSrc().getType());
  auto dst = cast<MemRefType>(getDst().getType());
  if (src.getShape() != dst.getShape())
    return emitOpError("source and destination shapes must match");
  auto elementType = src.getElementType();
  if (elementType != dst.getElementType())
    return emitOpError("source and destination element types must match");
  if (!elementType.isF16() && !elementType.isBF16() && !elementType.isF32())
    return emitOpError(
        "atomic add/min/max/mul supports float16, bfloat16, and float32 only");
  return success();
}

void XtaDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "XtaOps.cpp.inc"
      >();
  addAttributes<
#define GET_ATTRDEF_LIST
#include "XtaAttrs.cpp.inc"
      >();
}
