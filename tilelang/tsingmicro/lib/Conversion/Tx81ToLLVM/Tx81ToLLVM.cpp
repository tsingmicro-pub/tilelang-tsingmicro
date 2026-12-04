// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- Tx81ToLLVM.cpp - Lower minimal TX81 ops to CRT calls -----*- C++ -*-===//

#include "tx81/Conversion/Tx81ToLLVM/Tx81ToLLVM.h"

#include "tx81/Dialect/IR/Tx81Dialect.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;
using namespace mlir::tx81;

namespace {

LLVM::LLVMFuncOp getOrCreateFunction(ModuleOp module, PatternRewriter &rewriter,
                                     StringRef name, Type result,
                                     ArrayRef<Type> argumentTypes) {
  if (auto existing = module.lookupSymbol<LLVM::LLVMFuncOp>(name))
    return existing;
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToEnd(module.getBody());
  auto functionType = LLVM::LLVMFunctionType::get(result, argumentTypes);
  return rewriter.create<LLVM::LLVMFuncOp>(rewriter.getUnknownLoc(), name,
                                           functionType);
}

Value intToPtr(PatternRewriter &rewriter, Location loc, Value address) {
  Type pointerType = LLVM::LLVMPointerType::get(rewriter.getContext());
  return rewriter.create<LLVM::IntToPtrOp>(loc, pointerType, address);
}

Value zero(PatternRewriter &rewriter, Location loc, Type type) {
  return rewriter.create<LLVM::ZeroOp>(loc, type);
}

Value constant(PatternRewriter &rewriter, Location loc, Type type,
               int64_t value) {
  return rewriter.create<LLVM::ConstantOp>(
      loc, type, rewriter.getIntegerAttr(type, value));
}

struct BarrierLowering : OpRewritePattern<BarrierOp> {
  using OpRewritePattern<BarrierOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(BarrierOp op,
                                PatternRewriter &rewriter) const override {
    auto module = op->getParentOfType<ModuleOp>();
    auto voidType = LLVM::LLVMVoidType::get(rewriter.getContext());
    getOrCreateFunction(module, rewriter, "__Barrier", voidType, {});
    rewriter.create<LLVM::CallOp>(op.getLoc(), TypeRange{}, "__Barrier",
                                  ValueRange{});
    rewriter.eraseOp(op);
    return success();
  }
};

struct MemsetLowering : OpRewritePattern<MemsetOp> {
  using OpRewritePattern<MemsetOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(MemsetOp op,
                                PatternRewriter &rewriter) const override {
    auto module = op->getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    auto i16Type = rewriter.getI16Type();
    auto i32Type = rewriter.getI32Type();
    auto i64Type = rewriter.getI64Type();
    auto ptrType = LLVM::LLVMPointerType::get(context);

    getOrCreateFunction(module, rewriter, "__Memset", voidType,
                        {ptrType, i32Type, ptrType, ptrType, i32Type, i16Type});

    Value shape = rewriter.create<LLVM::AllocaOp>(
        loc, ptrType, i32Type, constant(rewriter, loc, i64Type, 1));
    rewriter.create<LLVM::StoreOp>(loc, op.getCount(), shape);
    Value stride = rewriter.create<LLVM::AllocaOp>(
        loc, ptrType, i32Type, constant(rewriter, loc, i64Type, 1));
    rewriter.create<LLVM::StoreOp>(loc, constant(rewriter, loc, i32Type, 1),
                                   stride);

    rewriter.create<LLVM::CallOp>(
        loc, TypeRange{}, "__Memset",
        ValueRange{intToPtr(rewriter, loc, op.getDst()), op.getValue(), shape,
                   stride, constant(rewriter, loc, i32Type, 1),
                   constant(rewriter, loc, i16Type, op.getFmt())});
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename OpT> struct CopyLowering : OpRewritePattern<OpT> {
  using OpRewritePattern<OpT>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    auto module = op->template getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    auto i16Type = rewriter.getI16Type();
    auto i32Type = rewriter.getI32Type();
    auto ptrType = LLVM::LLVMPointerType::get(context);

    getOrCreateFunction(module, rewriter, "__Memcpy", voidType,
                        {ptrType, ptrType, i32Type, i16Type});
    rewriter.create<LLVM::CallOp>(
        loc, TypeRange{}, "__Memcpy",
        ValueRange{intToPtr(rewriter, loc, op.getSrc()),
                   intToPtr(rewriter, loc, op.getDst()), op.getCount(),
                   constant(rewriter, loc, i16Type, op.getFmt())});
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename OpT> struct Dma1dLowering : OpRewritePattern<OpT> {
  using OpRewritePattern<OpT>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    auto module = op->template getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    auto i32Type = rewriter.getI32Type();
    auto ptrType = LLVM::LLVMPointerType::get(context);

    StringRef name = std::is_same_v<OpT, Rdma1dOp> ? "__Rdma1d" : "__Wdma1d";
    getOrCreateFunction(module, rewriter, name, voidType,
                        {ptrType, ptrType, i32Type, i32Type, i32Type, ptrType,
                         ptrType, ptrType});

    rewriter.create<LLVM::CallOp>(
        loc, TypeRange{}, name,
        ValueRange{intToPtr(rewriter, loc, op.getDst()),
                   intToPtr(rewriter, loc, op.getSrc()), op.getCount(),
                   constant(rewriter, loc, i32Type, op.getFmt()),
                   constant(rewriter, loc, i32Type, 0),
                   zero(rewriter, loc, ptrType), zero(rewriter, loc, ptrType),
                   zero(rewriter, loc, ptrType)});
    rewriter.eraseOp(op);
    return success();
  }
};

// Lowers the 4-D strided DMA forms to the CRT entry points that take three
// (stride, iteration) pairs. The CRT expects the innermost run first, so the
// descriptor's outermost pair is emitted last.
template <typename OpT> struct Dma4dLowering : OpRewritePattern<OpT> {
  using OpRewritePattern<OpT>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    auto module = op->template getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    auto i32Type = rewriter.getI32Type();
    auto ptrType = LLVM::LLVMPointerType::get(context);

    StringRef name = std::is_same_v<OpT, Rdma4dOp> ? "__Rdma4d" : "__Wdma4d";
    getOrCreateFunction(module, rewriter, name, voidType,
                        {ptrType, ptrType, i32Type, i32Type, i32Type, i32Type,
                         i32Type, i32Type, i32Type, i32Type});

    // Both CRT entry points take (dest, src) for the DMA direction; for WDMA
    // the destination is SPM, for RDMA it is SPM as well (dest first).
    SmallVector<Value> args{intToPtr(rewriter, loc, op.getDst()),
                            intToPtr(rewriter, loc, op.getSrc()),
                            op.getCount()};
    auto strides = op.getStrides();
    auto iterations = op.getIterations();
    if (strides.size() != 3 || iterations.size() != 3) {
      op.emitError("strided DMA requires exactly three (stride, iteration) "
                   "pairs");
      return failure();
    }
    // The descriptor stores the innermost outer pair first, which is the
    // order the CRT expects.
    for (int64_t index = 0; index < 3; ++index) {
      args.push_back(constant(rewriter, loc, i32Type,
                              static_cast<int32_t>(strides[index])));
      args.push_back(constant(rewriter, loc, i32Type,
                              static_cast<int32_t>(iterations[index])));
    }
    args.push_back(constant(rewriter, loc, i32Type, op.getFmt()));
    rewriter.create<LLVM::CallOp>(loc, TypeRange{}, name, args);
    rewriter.eraseOp(op);
    return success();
  }
};

struct ProgramIdLowering : OpRewritePattern<ProgramIdOp> {
  using OpRewritePattern<ProgramIdOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ProgramIdOp op,
                                PatternRewriter &rewriter) const override {
    auto module = op->getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto i32Type = rewriter.getI32Type();
    getOrCreateFunction(module, rewriter, "__get_pid", i32Type, {i32Type});
    auto call = rewriter.create<LLVM::CallOp>(
        loc, TypeRange{i32Type}, "__get_pid",
        ValueRange{rewriter.create<LLVM::ConstantOp>(
            loc, i32Type, rewriter.getI32IntegerAttr(op.getAxis()))});
    rewriter.replaceOp(op, call.getResult());
    return success();
  }
};

// tx81.mask_move lowers to the runtime entry that copies the lanes whose mask
// element is nonzero: target[lane] = src[lane] when mask[lane] != 0, and the
// target lane is left unchanged otherwise.
struct MaskMoveLowering : OpRewritePattern<MaskMoveOp> {
  using OpRewritePattern<MaskMoveOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(MaskMoveOp op,
                                PatternRewriter &rewriter) const override {
    auto module = op->getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    auto i32Type = rewriter.getI32Type();
    auto ptrType = LLVM::LLVMPointerType::get(context);
    getOrCreateFunction(module, rewriter, "__MaskMove", voidType,
                        {ptrType, ptrType, i32Type, ptrType, i32Type});
    rewriter.create<LLVM::CallOp>(
        loc, TypeRange{}, "__MaskMove",
        ValueRange{intToPtr(rewriter, loc, op.getSrc()),
                   intToPtr(rewriter, loc, op.getTarget()), op.getCount(),
                   intToPtr(rewriter, loc, op.getMask()),
                   constant(rewriter, loc, i32Type, op.getFmt())});
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename OpT> struct BinaryVVLowering : OpRewritePattern<OpT> {
  using OpRewritePattern<OpT>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    auto module = op->template getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    auto i32Type = rewriter.getI32Type();
    auto ptrType = LLVM::LLVMPointerType::get(context);

    StringRef name;
    if constexpr (std::is_same_v<OpT, AddVVOp>)
      name = "__AddVV";
    else if constexpr (std::is_same_v<OpT, SubVVOp>)
      name = "__SubVV";
    else if constexpr (std::is_same_v<OpT, MulVVOp>)
      name = "__MulVV";
    else if constexpr (std::is_same_v<OpT, DivVVOp>)
      name = "__DivVV";
    else if constexpr (std::is_same_v<OpT, MaxVVOp>)
      name = "__MaxVV";
    else
      name = "__MinVV";
    getOrCreateFunction(module, rewriter, name, voidType,
                        {ptrType, ptrType, ptrType, i32Type, i32Type, i32Type});
    rewriter.create<LLVM::CallOp>(
        loc, TypeRange{}, name,
        ValueRange{intToPtr(rewriter, loc, op.getSrc0()),
                   intToPtr(rewriter, loc, op.getSrc1()),
                   intToPtr(rewriter, loc, op.getDst()), op.getCount(),
                   constant(rewriter, loc, i32Type, 0),
                   constant(rewriter, loc, i32Type, op.getFmt())});
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename OpT> struct BinaryVSLowering : OpRewritePattern<OpT> {
  using OpRewritePattern<OpT>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    auto module = op->template getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    auto i32Type = rewriter.getI32Type();
    auto ptrType = LLVM::LLVMPointerType::get(context);

    StringRef name;
    if constexpr (std::is_same_v<OpT, AddVSOp>)
      name = "__AddVS";
    else if constexpr (std::is_same_v<OpT, SubVSOp>)
      name = "__SubVS";
    else if constexpr (std::is_same_v<OpT, MulVSOp>)
      name = "__MulVS";
    else if constexpr (std::is_same_v<OpT, DivVSOp>)
      name = "__DivVS";
    else if constexpr (std::is_same_v<OpT, MaxVSOp>)
      name = "__MaxVS";
    else
      name = "__MinVS";
    getOrCreateFunction(module, rewriter, name, voidType,
                        {ptrType, i32Type, ptrType, i32Type, i32Type, i32Type});
    rewriter.create<LLVM::CallOp>(
        loc, TypeRange{}, name,
        ValueRange{intToPtr(rewriter, loc, op.getSrc0()), op.getValue(),
                   intToPtr(rewriter, loc, op.getDst()), op.getCount(),
                   constant(rewriter, loc, i32Type, 0),
                   constant(rewriter, loc, i32Type, op.getFmt())});
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename OpT> constexpr const char *crtRelationSymbol() {
  if constexpr (std::is_same_v<OpT, EqVVOp>)
    return "__EqualVV";
  else if constexpr (std::is_same_v<OpT, NeVVOp>)
    return "__UnEqualVV";
  else if constexpr (std::is_same_v<OpT, LtVVOp>)
    return "__LessThenVV";
  else if constexpr (std::is_same_v<OpT, LeVVOp>)
    return "__LessEqualVV";
  else if constexpr (std::is_same_v<OpT, GtVVOp>)
    return "__GreaterVV";
  else
    return "__GreaterEqualVV";
}

template <typename OpT> constexpr const char *crtRelationScalarSymbol() {
  if constexpr (std::is_same_v<OpT, EqVSOp>)
    return "__EqualVS";
  else if constexpr (std::is_same_v<OpT, NeVSOp>)
    return "__UnEqualVS";
  else if constexpr (std::is_same_v<OpT, LtVSOp>)
    return "__LessThenVS";
  else if constexpr (std::is_same_v<OpT, LeVSOp>)
    return "__LessEqualVS";
  else if constexpr (std::is_same_v<OpT, GtVSOp>)
    return "__GreaterVS";
  else
    return "__GreaterEqualVS";
}

// The relation entries take (src0, src1, dst, count, fmt) and write a numeric
// 1.0 / 0.0 result in the operand format.
template <typename OpT> struct RelationVVLowering : OpRewritePattern<OpT> {
  using OpRewritePattern<OpT>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    auto module = op->template getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    auto i32Type = rewriter.getI32Type();
    auto ptrType = LLVM::LLVMPointerType::get(context);
    StringRef name = crtRelationSymbol<OpT>();
    getOrCreateFunction(module, rewriter, name, voidType,
                        {ptrType, ptrType, ptrType, i32Type, i32Type});
    rewriter.create<LLVM::CallOp>(
        loc, TypeRange{}, name,
        ValueRange{intToPtr(rewriter, loc, op.getSrc0()),
                   intToPtr(rewriter, loc, op.getSrc1()),
                   intToPtr(rewriter, loc, op.getDst()), op.getCount(),
                   constant(rewriter, loc, i32Type, op.getFmt())});
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename OpT> struct RelationVSLowering : OpRewritePattern<OpT> {
  using OpRewritePattern<OpT>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    auto module = op->template getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    auto i32Type = rewriter.getI32Type();
    auto ptrType = LLVM::LLVMPointerType::get(context);
    StringRef name = crtRelationScalarSymbol<OpT>();
    getOrCreateFunction(module, rewriter, name, voidType,
                        {ptrType, i32Type, ptrType, i32Type, i32Type});
    rewriter.create<LLVM::CallOp>(
        loc, TypeRange{}, name,
        ValueRange{intToPtr(rewriter, loc, op.getSrc0()), op.getValue(),
                   intToPtr(rewriter, loc, op.getDst()), op.getCount(),
                   constant(rewriter, loc, i32Type, op.getFmt())});
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename OpT> constexpr const char *crtUnarySymbol() {
  if constexpr (std::is_same_v<OpT, AbsVVOp>)
    return "__AbsVV";
  else if constexpr (std::is_same_v<OpT, SqrtVVOp>)
    return "__SqrtVV";
  else if constexpr (std::is_same_v<OpT, RsqrtVVOp>)
    return "__RsqrtVV";
  else if constexpr (std::is_same_v<OpT, ExpOp>)
    return "__Exp";
  else if constexpr (std::is_same_v<OpT, Exp2Op>)
    return "__Pow2";
  else if constexpr (std::is_same_v<OpT, Log2Op>)
    return "__Log2";
  else if constexpr (std::is_same_v<OpT, LnOp>)
    return "__Ln";
  else if constexpr (std::is_same_v<OpT, TanhOp>)
    return "__Tanh";
  else if constexpr (std::is_same_v<OpT, SigmoidOp>)
    return "__Sigmoid";
  else if constexpr (std::is_same_v<OpT, NegVVOp>)
    return "__NegVV";
  else if constexpr (std::is_same_v<OpT, RecipVVOp>)
    return "__RecipVV";
  else if constexpr (std::is_same_v<OpT, SinOp>)
    return "__Sin";
  else if constexpr (std::is_same_v<OpT, CosOp>)
    return "__Cos";
  else if constexpr (std::is_same_v<OpT, ErfOp>)
    return "__Erf";
  else
    static_assert(!std::is_same_v<OpT, OpT>, "unsupported unary lowering op");
}

template <typename OpT> struct UnaryVVLowering : OpRewritePattern<OpT> {
  using OpRewritePattern<OpT>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    auto module = op->template getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    auto i32Type = rewriter.getI32Type();
    auto ptrType = LLVM::LLVMPointerType::get(context);

    StringRef name = crtUnarySymbol<OpT>();
    getOrCreateFunction(module, rewriter, name, voidType,
                        {ptrType, ptrType, i32Type, i32Type});
    rewriter.create<LLVM::CallOp>(
        loc, TypeRange{}, name,
        ValueRange{intToPtr(rewriter, loc, op.getSrc()),
                   intToPtr(rewriter, loc, op.getDst()), op.getCount(),
                   constant(rewriter, loc, i32Type, op.getFmt())});
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename OpT> struct ReduceLowering : OpRewritePattern<OpT> {
  using OpRewritePattern<OpT>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    auto module = op->template getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    auto i32Type = rewriter.getI32Type();
    auto ptrType = LLVM::LLVMPointerType::get(context);

    StringRef name;
    if constexpr (std::is_same_v<OpT, ReduceSumOp>)
      name = "__ReduceSum";
    else if constexpr (std::is_same_v<OpT, ReduceAvgOp>)
      name = "__ReduceAvg";
    else if constexpr (std::is_same_v<OpT, ReduceMaxOp>)
      name = "__ReduceMax";
    else if constexpr (std::is_same_v<OpT, ReduceMinOp>)
      name = "__ReduceMin";
    else
      name = "__ReduceMul";
    getOrCreateFunction(module, rewriter, name, voidType,
                        {ptrType, ptrType, i32Type, i32Type, i32Type, i32Type,
                         i32Type, i32Type});

    auto shape = op.getShape();
    SmallVector<Value> arguments{intToPtr(rewriter, loc, op.getSrc()),
                                 intToPtr(rewriter, loc, op.getDst()),
                                 constant(rewriter, loc, i32Type, op.getDim())};
    for (Attribute element : shape)
      arguments.push_back(constant(rewriter, loc, i32Type,
                                   cast<IntegerAttr>(element).getInt()));
    arguments.push_back(constant(rewriter, loc, i32Type, op.getFmt()));
    rewriter.create<LLVM::CallOp>(loc, TypeRange{}, name, arguments);
    rewriter.eraseOp(op);
    return success();
  }
};

struct GatherScatterLowering : OpRewritePattern<GatherScatterOp> {
  GatherScatterLowering(MLIRContext *context, bool async)
      : OpRewritePattern<GatherScatterOp>(context), async(async) {}

  LogicalResult matchAndRewrite(GatherScatterOp op,
                                PatternRewriter &rewriter) const override {
    auto module = op->getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    auto i32Type = rewriter.getI32Type();
    auto ptrType = LLVM::LLVMPointerType::get(context);

    SmallVector<Type> argumentTypes{ptrType, ptrType};
    argumentTypes.append(14, i32Type);
    argumentTypes.push_back(ptrType);
    auto symbol = async ? "__GatherScatterAsync" : "__GatherScatter";
    getOrCreateFunction(module, rewriter, symbol, voidType, argumentTypes);

    auto value = [&](int32_t attribute) {
      return constant(rewriter, loc, i32Type, attribute);
    };
    rewriter.create<LLVM::CallOp>(
        loc, TypeRange{}, symbol,
        ValueRange{intToPtr(rewriter, loc, op.getSrc()),
                   intToPtr(rewriter, loc, op.getDst()), value(op.getBytes()),
                   value(op.getSrcStrideN()), value(op.getSrcStrideH()),
                   value(op.getSrcStrideW()), value(op.getSrcIterN()),
                   value(op.getSrcIterH()), value(op.getSrcIterW()),
                   value(op.getDstStrideN()), value(op.getDstStrideH()),
                   value(op.getDstStrideW()), value(op.getDstIterN()),
                   value(op.getDstIterH()), value(op.getDstIterW()), value(0),
                   zero(rewriter, loc, ptrType)});
    rewriter.eraseOp(op);
    return success();
  }

private:
  bool async;
};

struct CumsumLowering : OpRewritePattern<CumsumOp> {
  using OpRewritePattern<CumsumOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(CumsumOp op,
                                PatternRewriter &rewriter) const override {
    auto module = op->getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    auto i32Type = rewriter.getI32Type();
    auto i64Type = rewriter.getI64Type();
    auto ptrType = LLVM::LLVMPointerType::get(context);

    getOrCreateFunction(module, rewriter, "__CumsumPad", voidType,
                        {ptrType, ptrType, ptrType, ptrType, i32Type, i32Type,
                         ptrType, i32Type, i32Type, i32Type});

    int64_t rank = op.getRank();
    Value shape = rewriter.create<LLVM::AllocaOp>(
        loc, ptrType, i32Type, constant(rewriter, loc, i64Type, rank));
    int64_t index = 0;
    for (Attribute dim : op.getShape()) {
      SmallVector<LLVM::GEPArg, 1> indices{
          LLVM::GEPArg(static_cast<int32_t>(index))};
      Value slot =
          rewriter.create<LLVM::GEPOp>(loc, ptrType, i32Type, shape, indices);
      rewriter.create<LLVM::StoreOp>(
          loc,
          constant(rewriter, loc, i32Type, cast<IntegerAttr>(dim).getInt()),
          slot);
      ++index;
    }

    rewriter.create<LLVM::CallOp>(
        loc, TypeRange{}, "__CumsumPad",
        ValueRange{intToPtr(rewriter, loc, op.getSrc()),
                   intToPtr(rewriter, loc, op.getExclusive()),
                   intToPtr(rewriter, loc, op.getTotal()),
                   intToPtr(rewriter, loc, op.getScratch()),
                   constant(rewriter, loc, i32Type, rank),
                   constant(rewriter, loc, i32Type, op.getAxis()), shape,
                   constant(rewriter, loc, i32Type, op.getPad()),
                   constant(rewriter, loc, i32Type, op.getFmt()),
                   constant(rewriter, loc, i32Type, op.getReverse())});
    rewriter.eraseOp(op);
    return success();
  }
};

struct SpmInvalidateLowering : OpRewritePattern<SpmInvalidateOp> {
  using OpRewritePattern<SpmInvalidateOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SpmInvalidateOp op,
                                PatternRewriter &rewriter) const override {
    auto module = op->getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    auto i64Type = rewriter.getI64Type();
    auto i32Type = rewriter.getI32Type();

    // __SpmInvalidate(addr, bytes) drops stale RISC-V data-cache lines.
    getOrCreateFunction(module, rewriter, "__SpmInvalidate", voidType,
                        {i64Type, i32Type});
    rewriter.create<LLVM::CallOp>(loc, TypeRange{}, "__SpmInvalidate",
                                  ValueRange{op.getAddr(), op.getBytes()});
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename OpT> struct AtomicBarrierLowering : OpRewritePattern<OpT> {
  using OpRewritePattern<OpT>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    auto module = op->template getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto voidType = LLVM::LLVMVoidType::get(rewriter.getContext());
    StringRef name = std::is_same_v<OpT, AtomicBarrierInOp>
                         ? "__AtomicBarrierIn"
                         : "__AtomicBarrierOut";
    getOrCreateFunction(module, rewriter, name, voidType, {});
    rewriter.create<LLVM::CallOp>(loc, TypeRange{}, name, ValueRange{});
    rewriter.eraseOp(op);
    return success();
  }
};

struct Int8ToFp32Lowering : OpRewritePattern<Int8ToFp32Op> {
  using OpRewritePattern<Int8ToFp32Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(Int8ToFp32Op op,
                                PatternRewriter &rewriter) const override {
    auto module = op->getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    auto i32Type = rewriter.getI32Type();
    auto ptrType = LLVM::LLVMPointerType::get(context);

    // __INT8_FP32(src, dst, zero_point, elem_count)
    getOrCreateFunction(module, rewriter, "__INT8_FP32", voidType,
                        {ptrType, ptrType, i32Type, i32Type});
    rewriter.create<LLVM::CallOp>(
        loc, TypeRange{}, "__INT8_FP32",
        ValueRange{intToPtr(rewriter, loc, op.getSrc()),
                   intToPtr(rewriter, loc, op.getDst()),
                   constant(rewriter, loc, i32Type, op.getZeroPoint()),
                   op.getCount()});
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename OpT> struct RoundConvertLowering : OpRewritePattern<OpT> {
  using OpRewritePattern<OpT>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    auto module = op->template getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    auto i32Type = rewriter.getI32Type();
    auto ptrType = LLVM::LLVMPointerType::get(context);

    StringRef name;
    if constexpr (std::is_same_v<OpT, Int32ToFp32Op>)
      name = "__INT32_FP32";
    else if constexpr (std::is_same_v<OpT, Fp32ToInt8Op>)
      name = "__FP32_INT8";
    else if constexpr (std::is_same_v<OpT, Fp32ToFp16Op>)
      name = "__FP32_FP16";
    else if constexpr (std::is_same_v<OpT, Fp32ToBf16Op>)
      name = "__FP32_BF16";
    else
      name = "__FP32_INT32";
    // __INT32_FP32(src, dst, elem_count, rnd_mode) and the FP32 -> X forms.
    getOrCreateFunction(module, rewriter, name, voidType,
                        {ptrType, ptrType, i32Type, i32Type});
    rewriter.create<LLVM::CallOp>(
        loc, TypeRange{}, name,
        ValueRange{intToPtr(rewriter, loc, op.getSrc()),
                   intToPtr(rewriter, loc, op.getDst()), op.getCount(),
                   constant(rewriter, loc, i32Type, op.getRnd())});
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename OpT> struct WidenConvertLowering : OpRewritePattern<OpT> {
  using OpRewritePattern<OpT>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    auto module = op->template getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    auto i32Type = rewriter.getI32Type();
    auto ptrType = LLVM::LLVMPointerType::get(context);

    StringRef name;
    if constexpr (std::is_same_v<OpT, Fp16ToFp32Op>)
      name = "__FP16_FP32";
    else
      name = "__BF16_FP32";
    // __FP16_FP32(src, dst, elem_count) and __BF16_FP32.
    getOrCreateFunction(module, rewriter, name, voidType,
                        {ptrType, ptrType, i32Type});
    rewriter.create<LLVM::CallOp>(
        loc, TypeRange{}, name,
        ValueRange{intToPtr(rewriter, loc, op.getSrc()),
                   intToPtr(rewriter, loc, op.getDst()), op.getCount()});
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename OpT> struct ChannelNormLowering : OpRewritePattern<OpT> {
  using OpRewritePattern<OpT>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    auto module = op->template getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    auto i16Type = rewriter.getI16Type();
    auto ptrType = LLVM::LLVMPointerType::get(context);

    // __ChannelNorm(src, dst, n, h, w, c, c0_align, bit_width). Every scalar
    // parameter is uint16_t in the CRT ABI. __DechannelNorm has the same ABI
    // and reverses the data movement.
    StringRef name = std::is_same_v<OpT, ChannelNormOp> ? "__ChannelNorm"
                                                        : "__DechannelNorm";
    getOrCreateFunction(module, rewriter, name, voidType,
                        {ptrType, ptrType, i16Type, i16Type, i16Type, i16Type,
                         i16Type, i16Type});

    SmallVector<Value> arguments{intToPtr(rewriter, loc, op.getSrc()),
                                 intToPtr(rewriter, loc, op.getDst())};
    for (Attribute dim : op.getShape())
      arguments.push_back(
          constant(rewriter, loc, i16Type, cast<IntegerAttr>(dim).getInt()));
    arguments.push_back(constant(rewriter, loc, i16Type, op.getC0Align()));
    arguments.push_back(constant(rewriter, loc, i16Type, op.getBitWidth()));

    rewriter.create<LLVM::CallOp>(loc, TypeRange{}, name, arguments);
    rewriter.eraseOp(op);
    return success();
  }
};

struct Nchw2NhwcLowering : OpRewritePattern<Nchw2NhwcOp> {
  using OpRewritePattern<Nchw2NhwcOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(Nchw2NhwcOp op,
                                PatternRewriter &rewriter) const override {
    auto module = op->getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    auto i16Type = rewriter.getI16Type();
    auto i32Type = rewriter.getI32Type();
    auto i64Type = rewriter.getI64Type();
    auto ptrType = LLVM::LLVMPointerType::get(context);

    // __Nchw2nhwc(src, dst, int32_t *src_shape, int32_t *dst_shape,
    //              uint16_t fmt). The CRT receives both four-element shape
    // arrays: the source in NCHW order and the destination in NHWC order.
    getOrCreateFunction(module, rewriter, "__Nchw2nhwc", voidType,
                        {ptrType, ptrType, ptrType, ptrType, i16Type});

    auto shapeArray = [&](ArrayAttr shape) {
      Value array = rewriter.create<LLVM::AllocaOp>(
          loc, ptrType, i32Type, constant(rewriter, loc, i64Type, 4));
      int32_t index = 0;
      for (Attribute dim : shape) {
        SmallVector<LLVM::GEPArg, 1> indices{LLVM::GEPArg(index)};
        Value slot =
            rewriter.create<LLVM::GEPOp>(loc, ptrType, i32Type, array, indices);
        rewriter.create<LLVM::StoreOp>(
            loc,
            constant(rewriter, loc, i32Type, cast<IntegerAttr>(dim).getInt()),
            slot);
        ++index;
      }
      return array;
    };

    rewriter.create<LLVM::CallOp>(
        loc, TypeRange{}, "__Nchw2nhwc",
        ValueRange{intToPtr(rewriter, loc, op.getSrc()),
                   intToPtr(rewriter, loc, op.getDst()),
                   shapeArray(op.getSrcShape()), shapeArray(op.getDstShape()),
                   constant(rewriter, loc, i16Type, op.getFmt())});
    rewriter.eraseOp(op);
    return success();
  }
};

struct GemmLowering : OpRewritePattern<GemmOp> {
  using OpRewritePattern<GemmOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(GemmOp op,
                                PatternRewriter &rewriter) const override {
    auto module = op->getParentOfType<ModuleOp>();
    auto loc = op.getLoc();
    auto *context = rewriter.getContext();
    auto voidType = LLVM::LLVMVoidType::get(context);
    // C bool is one byte; batch sizes and formats are int64_t in the CRT ABI.
    auto i8Type = rewriter.getI8Type();
    auto i32Type = rewriter.getI32Type();
    auto i64Type = rewriter.getI64Type();
    auto ptrType = LLVM::LLVMPointerType::get(context);

    // __Gemm(srcA, srcB, srcBias, dst, dims, enPsum, psum, enTransA, enTransB,
    //        batchA, batchB, reluMode, enBias, enNegScale, negScale,
    //        enPosScale, posScale, srcFmt, dstFmt)
    getOrCreateFunction(module, rewriter, "__Gemm", voidType,
                        {ptrType, ptrType, ptrType, ptrType, ptrType, i8Type,
                         ptrType, i8Type, i8Type, i64Type, i64Type, i32Type,
                         i8Type, i8Type, ptrType, i8Type, ptrType, i64Type,
                         i64Type});

    // dims is passed as an int32_t[3] in memory.
    Value dims = rewriter.create<LLVM::AllocaOp>(
        loc, ptrType, i32Type, constant(rewriter, loc, i64Type, 3));
    int32_t index = 0;
    for (Attribute dim : op.getDims()) {
      SmallVector<LLVM::GEPArg, 1> indices{LLVM::GEPArg(index)};
      Value slot =
          rewriter.create<LLVM::GEPOp>(loc, ptrType, i32Type, dims, indices);
      rewriter.create<LLVM::StoreOp>(
          loc,
          constant(rewriter, loc, i32Type, cast<IntegerAttr>(dim).getInt()),
          slot);
      ++index;
    }

    Value dst = intToPtr(rewriter, loc, op.getDst());
    rewriter.create<LLVM::CallOp>(
        loc, TypeRange{}, "__Gemm",
        ValueRange{intToPtr(rewriter, loc, op.getSrcA()),
                   intToPtr(rewriter, loc, op.getSrcB()),
                   // Bias is unused (enBias = false); the reference passes dst.
                   dst, dst, dims,
                   constant(rewriter, loc, i8Type, op.getEnPsum()),
                   intToPtr(rewriter, loc, op.getPsum()),
                   constant(rewriter, loc, i8Type, op.getEnTransA()),
                   constant(rewriter, loc, i8Type, op.getEnTransB()),
                   constant(rewriter, loc, i64Type, op.getBatchA()),
                   constant(rewriter, loc, i64Type, op.getBatchB()),
                   constant(rewriter, loc, i32Type, op.getRelu()),
                   constant(rewriter, loc, i8Type, op.getEnBias()),
                   constant(rewriter, loc, i8Type, op.getEnNegScale()),
                   zero(rewriter, loc, ptrType),
                   constant(rewriter, loc, i8Type, op.getEnPosScale()),
                   zero(rewriter, loc, ptrType),
                   constant(rewriter, loc, i64Type, op.getSrcFmt()),
                   constant(rewriter, loc, i64Type, op.getDstFmt())});
    rewriter.eraseOp(op);
    return success();
  }
};

struct Tx81ToLLVMPass : PassWrapper<Tx81ToLLVMPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Tx81ToLLVMPass)

  Tx81ToLLVMPass() = default;
  Tx81ToLLVMPass(const Tx81ToLLVMPass &other) : PassWrapper(other) {}

  StringRef getArgument() const final { return "tx81-to-llvm"; }
  StringRef getDescription() const final {
    return "Lower minimal TX81 operations to TX81 CRT calls";
  }

  Option<bool> asyncGatherScatter{
      *this, "async-gather-scatter",
      llvm::cl::desc("Call __GatherScatterAsync instead of __GatherScatter; "
                     "requires the barrier pass to protect the result"),
      llvm::cl::init(false)};

  void runOnOperation() override {
    getContext().getOrLoadDialect<LLVM::LLVMDialect>();
    RewritePatternSet patterns(&getContext());
    patterns.add<BarrierLowering>(&getContext());
    patterns.add<MemsetLowering>(&getContext());
    patterns.add<CopyLowering<MemcpyOp>>(&getContext());
    patterns.add<MaskMoveLowering>(&getContext());
    patterns.add<Dma1dLowering<Rdma1dOp>>(&getContext());
    patterns.add<Dma4dLowering<Rdma4dOp>>(&getContext());
    patterns.add<Dma4dLowering<Wdma4dOp>>(&getContext());
    patterns.add<Dma1dLowering<Wdma1dOp>>(&getContext());
    patterns.add<ProgramIdLowering>(&getContext());
    patterns.add<BinaryVVLowering<AddVVOp>>(&getContext());
    patterns.add<BinaryVVLowering<SubVVOp>>(&getContext());
    patterns.add<BinaryVVLowering<MulVVOp>>(&getContext());
    patterns.add<BinaryVVLowering<DivVVOp>>(&getContext());
    patterns.add<BinaryVVLowering<MaxVVOp>>(&getContext());
    patterns.add<BinaryVVLowering<MinVVOp>>(&getContext());
    patterns.add<BinaryVSLowering<AddVSOp>>(&getContext());
    patterns.add<BinaryVSLowering<SubVSOp>>(&getContext());
    patterns.add<BinaryVSLowering<MulVSOp>>(&getContext());
    patterns.add<BinaryVSLowering<DivVSOp>>(&getContext());
    patterns.add<BinaryVSLowering<MaxVSOp>>(&getContext());
    patterns.add<BinaryVSLowering<MinVSOp>>(&getContext());
    patterns.add<RelationVVLowering<EqVVOp>>(&getContext());
    patterns.add<RelationVVLowering<NeVVOp>>(&getContext());
    patterns.add<RelationVVLowering<LtVVOp>>(&getContext());
    patterns.add<RelationVVLowering<LeVVOp>>(&getContext());
    patterns.add<RelationVVLowering<GtVVOp>>(&getContext());
    patterns.add<RelationVVLowering<GeVVOp>>(&getContext());
    patterns.add<RelationVSLowering<EqVSOp>>(&getContext());
    patterns.add<RelationVSLowering<NeVSOp>>(&getContext());
    patterns.add<RelationVSLowering<LtVSOp>>(&getContext());
    patterns.add<RelationVSLowering<LeVSOp>>(&getContext());
    patterns.add<RelationVSLowering<GtVSOp>>(&getContext());
    patterns.add<RelationVSLowering<GeVSOp>>(&getContext());
    patterns.add<UnaryVVLowering<AbsVVOp>>(&getContext());
    patterns.add<UnaryVVLowering<SqrtVVOp>>(&getContext());
    patterns.add<UnaryVVLowering<RsqrtVVOp>>(&getContext());
    patterns.add<UnaryVVLowering<ExpOp>>(&getContext());
    patterns.add<UnaryVVLowering<Exp2Op>>(&getContext());
    patterns.add<UnaryVVLowering<Log2Op>>(&getContext());
    patterns.add<UnaryVVLowering<LnOp>>(&getContext());
    patterns.add<UnaryVVLowering<TanhOp>>(&getContext());
    patterns.add<UnaryVVLowering<SigmoidOp>>(&getContext());
    patterns.add<UnaryVVLowering<NegVVOp>>(&getContext());
    patterns.add<UnaryVVLowering<RecipVVOp>>(&getContext());
    patterns.add<UnaryVVLowering<SinOp>>(&getContext());
    patterns.add<UnaryVVLowering<CosOp>>(&getContext());
    patterns.add<UnaryVVLowering<ErfOp>>(&getContext());
    patterns.add<ReduceLowering<ReduceSumOp>>(&getContext());
    patterns.add<ReduceLowering<ReduceAvgOp>>(&getContext());
    patterns.add<ReduceLowering<ReduceMaxOp>>(&getContext());
    patterns.add<ReduceLowering<ReduceMinOp>>(&getContext());
    patterns.add<ReduceLowering<ReduceMulOp>>(&getContext());
    patterns.add<GatherScatterLowering>(&getContext(), asyncGatherScatter);
    patterns.add<CumsumLowering>(&getContext());
    patterns.add<SpmInvalidateLowering>(&getContext());
    patterns.add<AtomicBarrierLowering<AtomicBarrierInOp>>(&getContext());
    patterns.add<AtomicBarrierLowering<AtomicBarrierOutOp>>(&getContext());
    patterns.add<Int8ToFp32Lowering>(&getContext());
    patterns.add<RoundConvertLowering<Int32ToFp32Op>>(&getContext());
    patterns.add<RoundConvertLowering<Fp32ToInt8Op>>(&getContext());
    patterns.add<RoundConvertLowering<Fp32ToInt32Op>>(&getContext());
    patterns.add<RoundConvertLowering<Fp32ToFp16Op>>(&getContext());
    patterns.add<RoundConvertLowering<Fp32ToBf16Op>>(&getContext());
    patterns.add<WidenConvertLowering<Fp16ToFp32Op>>(&getContext());
    patterns.add<WidenConvertLowering<Bf16ToFp32Op>>(&getContext());
    patterns.add<ChannelNormLowering<ChannelNormOp>>(&getContext());
    patterns.add<ChannelNormLowering<DechannelNormOp>>(&getContext());
    patterns.add<Nchw2NhwcLowering>(&getContext());
    patterns.add<GemmLowering>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

namespace mlir::tx81 {

std::unique_ptr<Pass> createTx81ToLLVMPass() {
  return std::make_unique<Tx81ToLLVMPass>();
}

void registerTx81ToLLVMPasses() { PassRegistration<Tx81ToLLVMPass>(); }

} // namespace mlir::tx81
