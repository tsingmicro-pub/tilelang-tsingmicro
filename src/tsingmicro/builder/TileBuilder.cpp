// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- TileBuilder.cpp - C++ builder for the xta dialect ---------===//

#include "TileBuilder.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <stdexcept>

using namespace mlir;
using namespace mlir::xta;

TileBuilder::TileBuilder() : builder(&context) {
  context.loadDialect<XtaDialect, func::FuncDialect, arith::ArithDialect,
                      scf::SCFDialect>();

  module = ModuleOp::create(builder.getUnknownLoc());
  builder.setInsertionPointToStart(module->getBody());

  function = builder.create<func::FuncOp>(builder.getUnknownLoc(), "kernel",
                                          builder.getFunctionType({}, {}));
  builder.setInsertionPointToStart(function.addEntryBlock());
}

TileBuilder::ValueHandle TileBuilder::addValue(Value value) {
  values.push_back(value);
  return static_cast<ValueHandle>(values.size() - 1);
}

Value TileBuilder::value(ValueHandle handle) const {
  if (handle < 0 || static_cast<size_t>(handle) >= values.size())
    throw std::runtime_error("tilelang builder: invalid value handle");
  return values[static_cast<size_t>(handle)];
}

TileBuilder::ValueHandle TileBuilder::addArgument(Type type) {
  Block &entry = function.getBody().front();
  BlockArgument argument = entry.addArgument(type, builder.getUnknownLoc());

  llvm::SmallVector<Type> inputs(function.getFunctionType().getInputs());
  inputs.push_back(type);
  function.setType(
      builder.getFunctionType(inputs, function.getFunctionType().getResults()));
  return addValue(argument);
}

TileBuilder::ValueHandle TileBuilder::bufferParam(llvm::ArrayRef<int64_t> shape,
                                                  Type elementType) {
  if (shape.empty())
    throw std::runtime_error(
        "tilelang builder: buffer parameter requires rank >= 1");
  for (int64_t dim : shape) {
    // kDynamic marks an extent the kernel receives as a scalar parameter; the
    // other dimensions still have to be positive.
    if (dim <= 0 && dim != ShapedType::kDynamic)
      throw std::runtime_error(
          "tilelang builder: buffer parameter dimensions must be positive");
  }
  if (!BaseMemRefType::isValidElementType(elementType))
    throw std::runtime_error(
        "tilelang builder: unsupported buffer parameter element type");
  return addArgument(MemRefType::get(shape, elementType));
}

TileBuilder::ValueHandle TileBuilder::scalarParam(Type type) {
  if (!type.isIntOrFloat())
    throw std::runtime_error(
        "tilelang builder: scalar parameter must be an integer or float");
  return addArgument(type);
}

TileBuilder::ValueHandle TileBuilder::programId(int32_t axis) {
  auto op = builder.create<ProgramIdOp>(builder.getUnknownLoc(),
                                        builder.getI32Type(), axis);
  return addValue(op.getResult());
}

TileBuilder::ValueHandle TileBuilder::alloc(llvm::ArrayRef<int64_t> shape,
                                            Type elementType,
                                            MemorySpace memorySpace,
                                            int64_t alignment,
                                            llvm::StringRef layoutKind) {
  auto memrefType = MemRefType::get(shape, elementType);
  auto spaceAttr = MemorySpaceAttr::get(&context, memorySpace);
  auto alignmentAttr =
      alignment > 0 ? builder.getI64IntegerAttr(alignment) : IntegerAttr();
  auto layoutAttr =
      layoutKind.empty()
          ? LayoutAttr()
          : LayoutAttr::get(&context, builder.getStringAttr(layoutKind));

  auto op = builder.create<AllocOp>(builder.getUnknownLoc(), memrefType,
                                    spaceAttr, alignmentAttr, layoutAttr);
  return addValue(op.getResult());
}

void TileBuilder::copy(ValueHandle src, ValueHandle dst,
                       llvm::StringRef layoutKind) {
  auto layoutAttr =
      layoutKind.empty()
          ? LayoutAttr()
          : LayoutAttr::get(&context, builder.getStringAttr(layoutKind));
  builder.create<CopyOp>(builder.getUnknownLoc(), value(src), value(dst),
                         layoutAttr);
}

TileBuilder::ValueHandle TileBuilder::indexLinear(
    int64_t constant, llvm::ArrayRef<std::pair<ValueHandle, int64_t>> terms) {
  auto loc = builder.getUnknownLoc();
  auto i64Type = builder.getI64Type();
  Value total = builder.create<arith::ConstantOp>(
      loc, i64Type, builder.getI64IntegerAttr(constant));
  for (const auto &[handle, coefficient] : terms) {
    if (coefficient == 1) {
      Value term = value(handle);
      if (!term.getType().isInteger(64))
        term = builder.create<arith::ExtSIOp>(loc, i64Type, term);
      total = builder.create<arith::AddIOp>(loc, total, term);
      continue;
    }
    Value term = value(handle);
    if (!term.getType().isInteger(64))
      term = builder.create<arith::ExtSIOp>(loc, i64Type, term);
    Value factor = builder.create<arith::ConstantOp>(
        loc, i64Type, builder.getI64IntegerAttr(coefficient));
    Value scaled = builder.create<arith::MulIOp>(loc, term, factor);
    total = builder.create<arith::AddIOp>(loc, total, scaled);
  }
  return addValue(total);
}

TileBuilder::ValueHandle TileBuilder::indexDiv(ValueHandle value,
                                               int64_t divisor) {
  if (divisor <= 0)
    throw std::runtime_error(
        "tilelang builder: index divisor must be positive");
  auto loc = builder.getUnknownLoc();
  auto i64Type = builder.getI64Type();
  Value index = this->value(value);
  if (!index.getType().isInteger(64))
    index = builder.create<arith::ExtSIOp>(loc, i64Type, index);
  Value factor = builder.create<arith::ConstantOp>(
      loc, i64Type, builder.getI64IntegerAttr(divisor));
  return addValue(builder.create<arith::DivSIOp>(loc, index, factor));
}

TileBuilder::ValueHandle TileBuilder::indexMod(ValueHandle value,
                                               int64_t divisor) {
  if (divisor <= 0)
    throw std::runtime_error(
        "tilelang builder: index divisor must be positive");
  auto loc = builder.getUnknownLoc();
  auto i64Type = builder.getI64Type();
  Value index = this->value(value);
  if (!index.getType().isInteger(64))
    index = builder.create<arith::ExtSIOp>(loc, i64Type, index);
  Value factor = builder.create<arith::ConstantOp>(
      loc, i64Type, builder.getI64IntegerAttr(divisor));
  return addValue(builder.create<arith::RemSIOp>(loc, index, factor));
}

TileBuilder::ValueHandle TileBuilder::loopBegin(ValueHandle upper) {
  auto loc = builder.getUnknownLoc();
  auto i64Type = builder.getI64Type();
  Value bound = value(upper);
  if (!bound.getType().isInteger(64))
    bound = builder.create<arith::ExtSIOp>(loc, i64Type, bound);
  auto loop = builder.create<LoopOp>(loc, bound);
  loopStack.push_back({loop, builder.saveInsertionPoint()});
  builder.setInsertionPointToStart(&loop.getBody().front());
  return addValue(loop.getBody().front().getArgument(0));
}

void TileBuilder::loopEnd() {
  if (loopStack.empty())
    throw std::runtime_error("tilelang builder: loopEnd without loopBegin");
  auto [loop, saved] = loopStack.back();
  loopStack.pop_back();
  builder.setInsertionPointToEnd(&loop.getBody().front());
  builder.create<YieldOp>(loop.getLoc());
  builder.restoreInsertionPoint(saved);
}

TileBuilder::ValueHandle TileBuilder::compareInt(ValueHandle lhs,
                                                 ValueHandle rhs,
                                                 llvm::StringRef kind) {
  auto loc = builder.getUnknownLoc();
  auto i64Type = builder.getI64Type();
  auto asI64 = [&](Value value) {
    return value.getType().isInteger(64)
               ? value
               : builder.create<arith::ExtSIOp>(loc, i64Type, value);
  };
  arith::CmpIPredicate predicate;
  if (kind == "eq")
    predicate = arith::CmpIPredicate::eq;
  else if (kind == "ne")
    predicate = arith::CmpIPredicate::ne;
  else if (kind == "lt")
    predicate = arith::CmpIPredicate::slt;
  else if (kind == "le")
    predicate = arith::CmpIPredicate::sle;
  else if (kind == "gt")
    predicate = arith::CmpIPredicate::sgt;
  else if (kind == "ge")
    predicate = arith::CmpIPredicate::sge;
  else
    throw std::runtime_error("tilelang builder: unsupported compare kind " +
                             kind.str());
  return addValue(builder.create<arith::CmpIOp>(
      loc, predicate, asI64(value(lhs)), asI64(value(rhs))));
}

TileBuilder::ValueHandle TileBuilder::boolAnd(ValueHandle lhs,
                                              ValueHandle rhs) {
  return addValue(builder.create<arith::AndIOp>(builder.getUnknownLoc(),
                                                value(lhs), value(rhs)));
}

TileBuilder::ValueHandle TileBuilder::boolOr(ValueHandle lhs, ValueHandle rhs) {
  return addValue(builder.create<arith::OrIOp>(builder.getUnknownLoc(),
                                               value(lhs), value(rhs)));
}

TileBuilder::ValueHandle TileBuilder::boolNot(ValueHandle value) {
  auto loc = builder.getUnknownLoc();
  Value yes = builder.create<arith::ConstantOp>(loc, builder.getI1Type(),
                                                builder.getBoolAttr(true));
  return addValue(builder.create<arith::XOrIOp>(loc, this->value(value), yes));
}

void TileBuilder::ifBegin(ValueHandle condition, bool withElse) {
  auto loc = builder.getUnknownLoc();
  Value cond = value(condition);
  if (!cond.getType().isInteger(1))
    throw std::runtime_error(
        "tilelang builder: if condition must be an i1 value");
  auto op = builder.create<scf::IfOp>(loc, cond, withElse);
  ifStack.push_back({op, builder.saveInsertionPoint()});
  builder.setInsertionPointToStart(op.thenBlock());
}

void TileBuilder::elseBegin() {
  if (ifStack.empty())
    throw std::runtime_error("tilelang builder: elseBegin without ifBegin");
  auto &[op, saved] = ifStack.back();
  if (Block *thenBlock = op.thenBlock();
      thenBlock->getTerminator() == nullptr) {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToEnd(thenBlock);
    builder.create<scf::YieldOp>(op.getLoc());
  }
  builder.setInsertionPointToStart(op.elseBlock());
}

void TileBuilder::ifEnd() {
  if (ifStack.empty())
    throw std::runtime_error("tilelang builder: ifEnd without ifBegin");
  auto [op, saved] = ifStack.back();
  ifStack.pop_back();
  for (Block *block : {op.thenBlock(), op.elseBlock()}) {
    if (block == nullptr || block->getTerminator() != nullptr)
      continue;
    builder.setInsertionPointToEnd(block);
    builder.create<scf::YieldOp>(op.getLoc());
  }
  builder.restoreInsertionPoint(saved);
}

void TileBuilder::copyTile(ValueHandle src, ValueHandle dst,
                           ValueHandle srcOffset, ValueHandle dstOffset,
                           llvm::ArrayRef<int64_t> extents,
                           llvm::ArrayRef<int64_t> srcStrides,
                           llvm::ArrayRef<int64_t> dstStrides,
                           llvm::StringRef layoutKind) {
  auto layoutAttr =
      layoutKind.empty()
          ? LayoutAttr()
          : LayoutAttr::get(&context, builder.getStringAttr(layoutKind));
  builder.create<CopyRegionOp>(
      builder.getUnknownLoc(), value(src), value(dst), value(srcOffset),
      value(dstOffset), builder.getDenseI64ArrayAttr(extents),
      builder.getDenseI64ArrayAttr(srcStrides),
      builder.getDenseI64ArrayAttr(dstStrides), layoutAttr);
}

void TileBuilder::copy1d(ValueHandle src, ValueHandle dst,
                         ValueHandle srcOffset, ValueHandle dstOffset,
                         ValueHandle count, llvm::StringRef layoutKind) {
  auto loc = builder.getUnknownLoc();
  auto layoutAttr =
      layoutKind.empty()
          ? LayoutAttr()
          : LayoutAttr::get(&context, builder.getStringAttr(layoutKind));
  // Index arithmetic produces i64; the DMA descriptors take an i32 count.
  Value countValue = value(count);
  if (!countValue.getType().isInteger(32))
    countValue =
        builder.create<arith::TruncIOp>(loc, builder.getI32Type(), countValue);
  builder.create<Copy1dOp>(loc, value(src), value(dst), value(srcOffset),
                           value(dstOffset), countValue, layoutAttr);
}

TileBuilder::ValueHandle
TileBuilder::loadScalar(ValueHandle src, ValueHandle offset, bool shared) {
  auto op = builder.create<LoadScalarOp>(
      builder.getUnknownLoc(), builder.getI64Type(), value(src), value(offset),
      builder.getBoolAttr(shared));
  return addValue(op.getResult());
}

TileBuilder::ValueHandle TileBuilder::indexMin(ValueHandle lhs,
                                               ValueHandle rhs) {
  auto loc = builder.getUnknownLoc();
  auto i64Type = builder.getI64Type();
  auto asI64 = [&](ValueHandle handle) {
    Value value = this->value(handle);
    return value.getType().isInteger(64)
               ? value
               : builder.create<arith::ExtSIOp>(loc, i64Type, value);
  };
  return addValue(builder.create<arith::MinSIOp>(loc, asI64(lhs), asI64(rhs)));
}

TileBuilder::ValueHandle TileBuilder::indexMax(ValueHandle lhs,
                                               ValueHandle rhs) {
  auto loc = builder.getUnknownLoc();
  auto i64Type = builder.getI64Type();
  auto asI64 = [&](ValueHandle handle) {
    Value value = this->value(handle);
    return value.getType().isInteger(64)
               ? value
               : builder.create<arith::ExtSIOp>(loc, i64Type, value);
  };
  return addValue(builder.create<arith::MaxSIOp>(loc, asI64(lhs), asI64(rhs)));
}

void TileBuilder::fill(ValueHandle dst, double value) {
  auto dstValue = this->value(dst);
  auto memrefType = llvm::cast<MemRefType>(dstValue.getType());
  auto elementType = memrefType.getElementType();
  auto loc = builder.getUnknownLoc();

  Value constant;
  if (auto floatType = llvm::dyn_cast<FloatType>(elementType)) {
    constant = builder.create<arith::ConstantOp>(
        loc, FloatAttr::get(floatType, value));
  } else if (auto intType = llvm::dyn_cast<IntegerType>(elementType)) {
    constant = builder.create<arith::ConstantOp>(
        loc, IntegerAttr::get(intType, static_cast<int64_t>(value)));
  } else {
    throw std::runtime_error(
        "tilelang builder: fill supports only float and integer elements");
  }
  builder.create<FillOp>(loc, dstValue, constant);
}

void TileBuilder::elementwise(llvm::ArrayRef<ValueHandle> inputs,
                              ValueHandle output, ElementwiseKind op,
                              BroadcastKind broadcast,
                              std::optional<double> value,
                              llvm::ArrayRef<int64_t> axes) {
  llvm::SmallVector<Value> inputValues;
  inputValues.reserve(inputs.size());
  for (ValueHandle handle : inputs)
    inputValues.push_back(this->value(handle));

  Value outputValue = this->value(output);
  auto memrefType = llvm::cast<MemRefType>(outputValue.getType());
  Type elementType = memrefType.getElementType();

  Attribute valueAttr;
  if (value) {
    if (auto floatType = llvm::dyn_cast<FloatType>(elementType)) {
      valueAttr = builder.getFloatAttr(floatType, *value);
    } else if (auto intType = llvm::dyn_cast<IntegerType>(elementType)) {
      valueAttr = builder.getIntegerAttr(intType, static_cast<int64_t>(*value));
    } else {
      throw std::runtime_error(
          "tilelang builder: elementwise scalar requires a float or integer "
          "output");
    }
  }

  DenseI64ArrayAttr axesAttr;
  if (!axes.empty())
    axesAttr = builder.getDenseI64ArrayAttr(axes);

  builder.create<ElementwiseOp>(
      builder.getUnknownLoc(), inputValues, outputValue,
      ElementwiseKindAttr::get(&context, op),
      BroadcastKindAttr::get(&context, broadcast), valueAttr, axesAttr);
}

void TileBuilder::pad(ValueHandle src, ValueHandle dst, int64_t inner,
                      std::optional<double> fill) {
  Value srcValue = value(src);
  Value dstValue = value(dst);
  auto memrefType = llvm::cast<MemRefType>(dstValue.getType());
  Type elementType = memrefType.getElementType();

  Attribute fillAttr;
  if (fill) {
    if (auto floatType = llvm::dyn_cast<FloatType>(elementType)) {
      fillAttr = builder.getFloatAttr(floatType, *fill);
    } else if (auto intType = llvm::dyn_cast<IntegerType>(elementType)) {
      fillAttr = builder.getIntegerAttr(intType, static_cast<int64_t>(*fill));
    } else {
      throw std::runtime_error(
          "tilelang builder: pad fill requires a float or integer element "
          "type");
    }
  }

  builder.create<PadOp>(builder.getUnknownLoc(), srcValue, dstValue,
                        builder.getI64IntegerAttr(inner), fillAttr);
}

void TileBuilder::select(ValueHandle condition, ValueHandle trueValue,
                         ValueHandle falseValue, ValueHandle output) {
  builder.create<SelectOp>(builder.getUnknownLoc(), value(condition),
                           value(trueValue), value(falseValue), value(output));
}

void TileBuilder::unary(ValueHandle input, ValueHandle output, UnaryKind op) {
  builder.create<UnaryOp>(builder.getUnknownLoc(), value(input), value(output),
                          UnaryKindAttr::get(&context, op));
}

void TileBuilder::reduce(ValueHandle src, ValueHandle dst, ReduceKind kind,
                         int32_t axis) {
  builder.create<ReduceOp>(builder.getUnknownLoc(), value(src), value(dst),
                           ReduceKindAttr::get(&context, kind),
                           builder.getI32IntegerAttr(axis));
}

void TileBuilder::cumsum(ValueHandle src, ValueHandle dst, int32_t axis,
                         bool reverse) {
  builder.create<CumsumOp>(builder.getUnknownLoc(), value(src), value(dst),
                           builder.getI32IntegerAttr(axis),
                           builder.getI32IntegerAttr(reverse ? 1 : 0));
}

void TileBuilder::atomic(ValueHandle src, ValueHandle dst, AtomicKind kind) {
  builder.create<AtomicOp>(builder.getUnknownLoc(), value(src), value(dst),
                           AtomicKindAttr::get(&context, kind));
}

void TileBuilder::gemm(ValueHandle srcA, ValueHandle srcB, ValueHandle dst,
                       int64_t m, int64_t n, int64_t k, bool transposeA,
                       bool transposeB, bool accumulate, bool cPrime,
                       bool cDrain) {
  auto loc = builder.getUnknownLoc();
  builder.create<GemmOp>(
      loc, value(srcA), value(srcB), value(dst), builder.getI64IntegerAttr(m),
      builder.getI64IntegerAttr(n), builder.getI64IntegerAttr(k),
      builder.getBoolAttr(transposeA), builder.getBoolAttr(transposeB),
      builder.getBoolAttr(accumulate), builder.getBoolAttr(cPrime),
      builder.getBoolAttr(cDrain));
}

void TileBuilder::sync() { builder.create<SyncOp>(builder.getUnknownLoc()); }

void TileBuilder::ensureTerminator() {
  Block &block = function.getBody().front();
  if (!block.empty() && block.back().hasTrait<OpTrait::IsTerminator>())
    return;

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(&block);
  builder.create<func::ReturnOp>(builder.getUnknownLoc());
}

std::string TileBuilder::print() {
  ensureTerminator();
  std::string text;
  llvm::raw_string_ostream os(text);
  module->print(os);
  return text;
}

std::string TileBuilder::verifyAndPrint() {
  ensureTerminator();
  if (failed(verify(module->getOperation())))
    throw std::runtime_error("tilelang builder: module verification failed");
  return print();
}

std::string TileBuilder::runPipeline(const std::vector<std::string> &passes) {
  ensureTerminator();
  PassManager passManager(&context);
  passManager.enableVerifier(true);
  for (const auto &pass : passes) {
    if (failed(parsePassPipeline(pass, passManager)))
      throw std::runtime_error(
          "tilelang builder: cannot parse pass pipeline: " + pass);
  }
  if (failed(passManager.run(module->getOperation())))
    throw std::runtime_error("tilelang builder: pass pipeline failed");
  return print();
}
