// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- XtaToTx81.cpp - Minimal TileLang to TX81 lowering ---*- C++ -*-===//
//
// T1 lowering. It supports contiguous buffers allocated by xta.alloc or
// passed as kernel arguments, plus the copy/fill/barrier/program_id
// operations.
//
// SPM addresses use a simple bump allocator per function, starting at 0x10000.
// Kernel arguments are loaded from the Kuiper void *args buffer: parameter i
// occupies an 8-byte slot. Global xta.alloc buffers keep a temporary DDR base
// (0x1000000) until a runtime workspace allocator exists. Global fills stage
// through a 64 KiB SPM scratch window before the WDMA.
//
//===----------------------------------------------------------------------===//

#include "tx81/Conversion/XtaToTx81/XtaToTx81.h"

#include "tx81/Analysis/SpmAccess.h"
#include "tx81/Conversion/XtaToTx81/BlockedLayout.h"
#include "tx81/Conversion/XtaToTx81/ElementwiseCast.h"

#include "tx81/Conversion/XtaToTx81/GemmChannelLayout.h"
#include "tx81/Dialect/IR/Tx81Dialect.h"

#include "XtaDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include <algorithm>
#include <climits>
#include <optional>

using namespace mlir;
using namespace mlir::tx81::spm;

namespace {

constexpr int64_t kDdrBase = 0x1000000;
// An innermost non-mul reduce writes one minimum channel-tier slot per leading
// output: 4 elements (16 bytes for f32, 8 bytes for f16/bf16).
constexpr int64_t kReduceSlotElements = 4;

struct BufferInfo {
  Value address;
  xta::MemorySpace space = xta::MemorySpace::Global;
  int64_t count = 0;
  int64_t fmt = 0;
  // A kernel-parameter global buffer may keep a symbolic outer extent, so its
  // element count is not a compile-time constant. Only a region copy can move
  // such a buffer: every other op is handed a whole-buffer count here.
  bool dynamic = false;
};

int64_t formatCode(Type type) {
  // TX81 Data_Format: INT8=0, INT16=1, FP16=2, BF16=3, INT32=4, FP32=5.
  if (type.isF16())
    return 2;
  if (type.isBF16())
    return 3;
  if (type.isF32())
    return 5;
  if (type.isInteger(8))
    return 0;
  if (type.isInteger(16))
    return 1;
  if (type.isInteger(32))
    return 4;
  return -1;
}

int64_t formatBytes(int64_t fmt) {
  switch (fmt) {
  case 0:
    return 1;
  case 1:
  case 2:
  case 3:
    return 2;
  case 4:
  case 5:
    return 4;
  default:
    return 0;
  }
}

int64_t channelBase(int64_t fmt) {
  return tx81::channelAlignBase(formatBytes(fmt));
}

class XtaToTx81Pass
    : public PassWrapper<XtaToTx81Pass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(XtaToTx81Pass)

  XtaToTx81Pass() = default;
  XtaToTx81Pass(const XtaToTx81Pass &other) : PassWrapper(other) {}

  StringRef getArgument() const final { return "xta-to-tx81"; }
  StringRef getDescription() const final {
    return "Lower the T1 TileLang operation subset to tx81";
  }

  /// A strided tile copy lowers to one 4-D DMA descriptor. The descriptor
  /// takes the innermost element count plus three (stride, iteration) pairs
  /// on the DDR side; an unused pair is (0, 1), never (0, 0), because
  /// `iteration` is a block count and the vendor's own `__Rdma4d` call always
  /// passes an axis extent (>= 1). This switch falls back to one 1-D DMA per
  /// outer row for comparison and for diagnosis.
  Option<bool> stridedDmaRows{
      *this, "strided-dma-rows",
      llvm::cl::desc("Lower a strided tile copy to one 1-D DMA per outer row "
                     "instead of a single 4-D descriptor"),
      llvm::cl::init(false)};

  /// f32 -> int8 conversions truncate toward zero by default, matching
  /// arith.fptosi. Quantization needs round-to-nearest-even, which the
  /// conversion instruction takes as an operand (0 = nearest even, 1 =
  /// truncate).
  Option<bool> int8RoundNearest{
      *this, "int8-round-nearest",
      llvm::cl::desc("Round f32 -> int8 to nearest even instead of truncating"),
      llvm::cl::init(false)};

  void runOnOperation() override {
    getContext().getOrLoadDialect<arith::ArithDialect>();
    getContext().getOrLoadDialect<func::FuncDialect>();
    getContext().getOrLoadDialect<scf::SCFDialect>();
    getContext().getOrLoadDialect<tx81::Tx81Dialect>();
    getContext().getOrLoadDialect<LLVM::LLVMDialect>();
    ModuleOp module = getOperation();
    bool failed = false;

    for (auto func : module.getOps<func::FuncOp>()) {
      if (!lowerFunction(func)) {
        failed = true;
        break;
      }
    }
    if (failed)
      signalPassFailure();
  }

private:
  /// Lowers one `xta.loop` to an `scf.for` with induction variable 0..upper.
  ///
  /// The body block already has the same shape as an scf.for body without iter
  /// arguments (one i64 argument), so the lowered operations move over as-is
  /// and the old induction variable is replaced by the scf.for one. All state
  /// crosses iterations through tile buffers, so no iter_args are needed.
  bool lowerLoop(xta::LoopOp loop, IRRewriter &rewriter) {
    Block &body = loop.getBody().front();
    auto loc = loop.getLoc();
    rewriter.setInsertionPoint(loop);
    Value zero =
        rewriter.create<arith::ConstantOp>(loc, rewriter.getI64IntegerAttr(0));
    Value one =
        rewriter.create<arith::ConstantOp>(loc, rewriter.getI64IntegerAttr(1));
    auto forOp = rewriter.create<scf::ForOp>(loc, zero, loop.getUpper(), one);
    Block *dstBlock = forOp.getBody();
    Operation *yield = dstBlock->getTerminator();
    body.getTerminator()->erase();
    dstBlock->getOperations().splice(yield->getIterator(),
                                     body.getOperations());
    body.getArgument(0).replaceAllUsesWith(forOp.getInductionVar());
    loop.erase();
    return true;
  }

  /// Lowers `xta.copy_1d` to one DMA descriptor with the SSA element count.
  bool lowerCopy1d(xta::Copy1dOp op, IRRewriter &rewriter,
                   DenseMap<Value, BufferInfo> &buffers,
                   SmallVectorImpl<Operation *> &toErase) {
    auto srcIt = buffers.find(op.getSrc());
    auto dstIt = buffers.find(op.getDst());
    if (srcIt == buffers.end() || dstIt == buffers.end()) {
      op.emitError("copy_1d operands must be xta.alloc results or kernel "
                   "parameters");
      return false;
    }
    const BufferInfo &src = srcIt->second;
    const BufferInfo &dst = dstIt->second;
    if (src.fmt != dst.fmt) {
      op.emitError("copy_1d requires matching dtypes");
      return false;
    }
    bool srcShared = src.space == xta::MemorySpace::Shared;
    bool dstShared = dst.space == xta::MemorySpace::Shared;
    if (!srcShared && !dstShared) {
      op.emitError("copy_1d does not support DDR to DDR copies");
      return false;
    }
    rewriter.setInsertionPoint(op);
    auto loc = op.getLoc();
    int64_t elementBytes = formatBytes(src.fmt);
    auto scaleOffset = [&](Value base, Value elements) -> Value {
      Value bytes = rewriter.create<arith::ConstantOp>(
          loc, rewriter.getI64IntegerAttr(elementBytes));
      Value scaled = rewriter.create<arith::MulIOp>(loc, elements, bytes);
      return rewriter.create<arith::AddIOp>(loc, base, scaled);
    };
    Value srcAddress = scaleOffset(src.address, op.getSrcOffset());
    Value dstAddress = scaleOffset(dst.address, op.getDstOffset());
    if (srcShared && dstShared) {
      rewriter.create<tx81::MemcpyOp>(loc, srcAddress, dstAddress,
                                      op.getCount(), src.fmt);
    } else if (!srcShared) {
      rewriter.create<tx81::Rdma1dOp>(loc, srcAddress, dstAddress,
                                      op.getCount(), src.fmt);
    } else {
      rewriter.create<tx81::Wdma1dOp>(loc, srcAddress, dstAddress,
                                      op.getCount(), src.fmt);
    }
    toErase.push_back(op);
    return true;
  }

  /// Lowers `xta.load_scalar` to an optional SPM invalidate plus a CPU load.
  bool lowerLoadScalar(xta::LoadScalarOp op, IRRewriter &rewriter,
                       DenseMap<Value, BufferInfo> &buffers,
                       SmallVectorImpl<Operation *> &toErase) {
    auto srcIt = buffers.find(op.getSrc());
    if (srcIt == buffers.end()) {
      op.emitError("load_scalar source must be a xta.alloc result or a kernel "
                   "parameter");
      return false;
    }
    const BufferInfo &src = srcIt->second;
    auto memrefType = dyn_cast<MemRefType>(op.getSrc().getType());
    if (!memrefType || !memrefType.getElementType().isInteger()) {
      op.emitError("load_scalar requires an integer memref");
      return false;
    }
    Type elementType = memrefType.getElementType();
    int64_t elementBytes = elementType.getIntOrFloatBitWidth() / 8;
    rewriter.setInsertionPoint(op);
    auto loc = op.getLoc();
    Value bytes = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI64IntegerAttr(elementBytes));
    Value scaled = rewriter.create<arith::MulIOp>(loc, op.getOffset(), bytes);
    Value address = rewriter.create<arith::AddIOp>(loc, src.address, scaled);
    if (op.getShared())
      emitSpmInvalidate(rewriter, loc, address, elementBytes);
    Value ptr = rewriter.create<LLVM::IntToPtrOp>(
        loc, LLVM::LLVMPointerType::get(&getContext()), address);
    Value loaded = rewriter.create<LLVM::LoadOp>(loc, elementType, ptr);
    Value result = loaded;
    if (!elementType.isInteger(64))
      result =
          rewriter.create<arith::ExtSIOp>(loc, rewriter.getI64Type(), loaded);
    op.getResult().replaceAllUsesWith(result);
    toErase.push_back(op);
    return true;
  }

  bool lowerFunction(func::FuncOp func) {
    bool failed = false;
    IRRewriter rewriter(&getContext());
    DenseMap<Value, BufferInfo> buffers;
    SmallVector<Operation *> allocations;

    Block &entry = func.getBody().front();
    const unsigned oldArgCount = entry.getNumArguments();

    // Kernel parameters arrive through the Kuiper void *args buffer. Slot i
    // holds the 64-bit pointer for a buffer parameter and the value itself for
    // an integer scalar: `runtime.py` packs both as 64-bit slots, so the kernel
    // loads the slot and either uses it as an address or reinterprets it at the
    // declared integer width.
    bool hasKernelArgs = false;
    if (oldArgCount > 0) {
      for (unsigned i = 0; i < oldArgCount; ++i) {
        Type type = entry.getArgument(i).getType();
        if (auto memrefType = dyn_cast<MemRefType>(type)) {
          // A global buffer may keep a symbolic outer extent (Phase 3). No
          // lowering reads the extent off the type: a region copy takes its
          // count from the static region extents, and the launch grid is
          // resolved by the JIT adapter before the kernel runs. An SPM tile is
          // sized by the allocator, so it stays static and is rejected by the
          // xta.alloc walk below.
          if (!memrefType.hasStaticShape()) {
            if (!memrefType.getLayout().isIdentity()) {
              func.emitError(
                  "T1 kernel parameters require an identity layout when an "
                  "extent is dynamic");
              return false;
            }
            for (int64_t dim : memrefType.getShape()) {
              if (dim == ShapedType::kDynamic)
                continue;
              if (dim <= 0) {
                func.emitError(
                    "T1 kernel parameter extents must be positive or dynamic");
                return false;
              }
            }
          }
          if (formatCode(memrefType.getElementType()) < 0) {
            func.emitError(
                "unsupported kernel parameter element type for tx81");
            return false;
          }
          continue;
        }
        if (!type.isInteger()) {
          func.emitError(
              "T1 kernel parameters must be memref buffers or integer "
              "scalars, got ")
              << type;
          return false;
        }
      }

      Value argsArg = entry.addArgument(rewriter.getI64Type(), func.getLoc());
      SmallVector<Type> inputs(func.getFunctionType().getInputs());
      inputs.push_back(rewriter.getI64Type());
      func.setType(rewriter.getFunctionType(
          inputs, func.getFunctionType().getResults()));

      rewriter.setInsertionPointToStart(&entry);
      Location loc = func.getLoc();
      Type ptrType = LLVM::LLVMPointerType::get(&getContext());
      Value base = rewriter.create<LLVM::IntToPtrOp>(loc, ptrType, argsArg);
      for (unsigned i = 0; i < oldArgCount; ++i) {
        SmallVector<LLVM::GEPArg, 1> indices{
            LLVM::GEPArg(static_cast<int32_t>(i))};
        Value slot = rewriter.create<LLVM::GEPOp>(
            loc, ptrType, rewriter.getI64Type(), base, indices);
        Value address =
            rewriter.create<LLVM::LoadOp>(loc, rewriter.getI64Type(), slot);
        Type argumentType = entry.getArgument(i).getType();
        if (auto memrefType = dyn_cast<MemRefType>(argumentType)) {
          BufferInfo info;
          info.address = address;
          info.space = xta::MemorySpace::Global;
          // A dynamic extent makes the element count unknowable; a region copy
          // takes its count from the region extents, which are static in the
          // emitted IR, so the guard below rejects every other consumer.
          info.dynamic = !memrefType.hasStaticShape();
          info.count = info.dynamic ? 0 : memrefType.getNumElements();
          info.fmt = formatCode(memrefType.getElementType());
          buffers[entry.getArgument(i)] = info;
          continue;
        }
        // A scalar slot carries the value in its low bits; narrow it back to
        // the declared width and rewrite every use, so the argument itself
        // becomes dead and the whole signature collapses to the args pointer.
        auto integerType = cast<IntegerType>(argumentType);
        Value loaded =
            rewriter.create<arith::TruncIOp>(loc, integerType, address);
        entry.getArgument(i).replaceAllUsesWith(loaded);
      }
      hasKernelArgs = true;
    }

    func.walk([&](xta::AllocOp alloc) {
      auto memrefType = dyn_cast<MemRefType>(alloc.getResult().getType());
      if (!memrefType || !memrefType.hasStaticShape()) {
        alloc.emitError("T1 lowering requires static memref shapes");
        failed = true;
        return;
      }
      int64_t fmt = formatCode(memrefType.getElementType());
      if (fmt < 0) {
        alloc.emitError("unsupported element type for TX81");
        failed = true;
        return;
      }

      auto offsetAttr = alloc->getAttrOfType<IntegerAttr>("allocation.offset");
      if (!offsetAttr) {
        alloc.emitError("run xta-spm-allocate before xta-to-tx81");
        failed = true;
        return;
      }

      auto spaceAttr = alloc.getMemorySpaceAttr();
      auto space = spaceAttr ? spaceAttr.getValue() : xta::MemorySpace::Global;
      int64_t address =
          (space == xta::MemorySpace::Shared ? kSpmBase : kDdrBase) +
          offsetAttr.getInt();

      BufferInfo info;
      rewriter.setInsertionPoint(alloc);
      info.address = rewriter.create<arith::ConstantOp>(
          alloc.getLoc(), rewriter.getI64IntegerAttr(address));
      info.space = space;
      info.count = memrefType.getNumElements();
      info.fmt = fmt;
      buffers[alloc.getResult()] = info;
      allocations.push_back(alloc);
    });

    // A kernel parameter with a dynamic extent has no compile-time element
    // count, so only a region copy (which carries static extents) may touch
    // it. Every other op is handed a whole-buffer count and would silently
    // lower a zero-length transfer.
    bool dynamicMisuse = false;
    func.walk([&](Operation *op) {
      // Operations that carry their own offsets/counts can address a dynamic
      // buffer; everything else assumes a whole-buffer count.
      if (isa<xta::CopyRegionOp, xta::Copy1dOp, xta::LoadScalarOp>(op))
        return;
      for (Value operand : op->getOperands()) {
        auto it = buffers.find(operand);
        if (it == buffers.end() || !it->second.dynamic)
          continue;
        op->emitError(
            "a kernel parameter with a dynamic extent only supports a region "
            "copy");
        dynamicMisuse = true;
        return;
      }
    });
    if (dynamicMisuse)
      return false;

    SmallVector<Operation *> toErase;

    func.walk([&](Operation *op) {
      // Anchor every lowering at its op: a lowering creates constants and may
      // otherwise inherit the insertion point left inside a loop region by the
      // previous op, which does not dominate code outside that region.
      rewriter.setInsertionPoint(op);
      if (auto elementwise = dyn_cast<xta::ElementwiseOp>(op)) {
        if (!lowerElementwise(elementwise, rewriter, buffers, toErase))
          failed = true;
        return;
      }

      if (auto unary = dyn_cast<xta::UnaryOp>(op)) {
        if (!lowerUnary(unary, rewriter, buffers, toErase))
          failed = true;
        return;
      }

      if (auto select = dyn_cast<xta::SelectOp>(op)) {
        if (!lowerSelect(select, rewriter, buffers, toErase))
          failed = true;
        return;
      }

      if (auto reduce = dyn_cast<xta::ReduceOp>(op)) {
        if (!lowerReduce(reduce, rewriter, buffers, toErase))
          failed = true;
        return;
      }

      if (auto cumsum = dyn_cast<xta::CumsumOp>(op)) {
        if (!lowerCumsum(cumsum, rewriter, buffers, toErase))
          failed = true;
        return;
      }

      if (auto atomic = dyn_cast<xta::AtomicOp>(op)) {
        if (!lowerAtomic(atomic, rewriter, buffers, toErase))
          failed = true;
        return;
      }

      if (auto gemm = dyn_cast<xta::GemmOp>(op)) {
        if (!lowerGemm(gemm, rewriter, buffers, toErase))
          failed = true;
        return;
      }

      if (auto copy1d = dyn_cast<xta::Copy1dOp>(op)) {
        if (!lowerCopy1d(copy1d, rewriter, buffers, toErase))
          failed = true;
        return;
      }

      if (auto loadScalar = dyn_cast<xta::LoadScalarOp>(op)) {
        if (!lowerLoadScalar(loadScalar, rewriter, buffers, toErase))
          failed = true;
        return;
      }

      if (auto copyRegion = dyn_cast<xta::CopyRegionOp>(op)) {
        if (!lowerCopyRegion(copyRegion, rewriter, buffers, toErase))
          failed = true;
        return;
      }

      if (auto copy = dyn_cast<xta::CopyOp>(op)) {
        auto srcIt = buffers.find(copy.getSrc());
        auto dstIt = buffers.find(copy.getDst());
        if (srcIt == buffers.end() || dstIt == buffers.end()) {
          copy.emitError("T1 copy operands must be xta.alloc results or kernel "
                         "parameters");
          return;
        }
        const BufferInfo &src = srcIt->second;
        const BufferInfo &dst = dstIt->second;
        if (src.count != dst.count || src.fmt != dst.fmt) {
          copy.emitError("T1 copy requires matching shapes and dtypes");
          failed = true;
          return;
        }

        rewriter.setInsertionPoint(copy);
        auto loc = copy.getLoc();
        Value count = rewriter.create<arith::ConstantOp>(
            loc, rewriter.getI32IntegerAttr(src.count));

        bool srcShared = src.space == xta::MemorySpace::Shared;
        bool dstShared = dst.space == xta::MemorySpace::Shared;
        if (srcShared && dstShared) {
          // A blocked source is the GEMM's engine-layout accumulator. The
          // copy converts it back to row-major in SPM (K88); a linear memcpy
          // would scramble it.
          bool blocked =
              copy.getLayoutAttr() &&
              copy.getLayoutAttr().getKind().getValue() == "channel_blocked";
          if (blocked) {
            auto dstType = dyn_cast<MemRefType>(copy.getDst().getType());
            auto srcType = dyn_cast<MemRefType>(copy.getSrc().getType());
            if (!dstType || !srcType || !dstType.hasStaticShape() ||
                !srcType.hasStaticShape() || dstType.getRank() != 2) {
              copy.emitError("a blocked SPM copy needs a static 2-D buffer");
              failed = true;
              return;
            }
            int64_t m = dstType.getDimSize(0);
            int64_t n = dstType.getDimSize(1);
            rewriter.create<tx81::DechannelNormOp>(
                loc, src.address, dst.address,
                rewriter.getI64ArrayAttr({1, 1, m, n}),
                rewriter.getI32IntegerAttr(
                    tx81::channelRemainderAlign(n, channelBase(src.fmt))),
                rewriter.getI32IntegerAttr(formatBytes(src.fmt) * 8));
          } else {
            rewriter.create<tx81::MemcpyOp>(loc, src.address, dst.address,
                                            count, src.fmt);
          }
        } else if (!srcShared && dstShared) {
          rewriter.create<tx81::Rdma1dOp>(loc, src.address, dst.address, count,
                                          src.fmt);
        } else if (srcShared && !dstShared) {
          rewriter.create<tx81::Wdma1dOp>(loc, src.address, dst.address, count,
                                          src.fmt);
        } else {
          copy.emitError("T1 does not support DDR to DDR copies");
          failed = true;
          return;
        }
        toErase.push_back(copy);
        return;
      }

      if (auto fill = dyn_cast<xta::FillOp>(op)) {
        auto dstIt = buffers.find(fill.getDst());
        if (dstIt == buffers.end()) {
          fill.emitError(
              "T1 fill destination must be a xta.alloc result or kernel "
              "parameter");
          failed = true;
          return;
        }
        auto constant = fill.getValue().getDefiningOp<arith::ConstantOp>();
        if (!constant) {
          fill.emitError("T1 fill requires a constant value");
          failed = true;
          return;
        }
        int64_t bits = 0;
        if (auto floatAttr = dyn_cast<FloatAttr>(constant.getValue()))
          bits = floatAttr.getValue().bitcastToAPInt().getZExtValue();
        else if (auto intAttr = dyn_cast<IntegerAttr>(constant.getValue()))
          bits = intAttr.getInt();
        else {
          fill.emitError("T1 fill requires a float or integer constant");
          failed = true;
          return;
        }

        const BufferInfo &dst = dstIt->second;
        rewriter.setInsertionPoint(fill);
        auto loc = fill.getLoc();
        Value value = rewriter.create<arith::ConstantOp>(
            loc, rewriter.getI32IntegerAttr(bits));
        Value count = rewriter.create<arith::ConstantOp>(
            loc, rewriter.getI32IntegerAttr(dst.count));
        if (dst.space == xta::MemorySpace::Shared) {
          rewriter.create<tx81::MemsetOp>(loc, dst.address, value, count,
                                          dst.fmt);
        } else {
          // __Memset targets SPM. Stage global fills through the reserved
          // scratch window and copy the result back with WDMA.
          int64_t bytes = dst.count * formatBytes(dst.fmt);
          if (bytes <= 0 || bytes > kFillScratchBytes) {
            fill.emitError(
                "T1 global fill requires an SPM scratch buffer of at most "
                "64 KiB");
            failed = true;
            return;
          }
          Value scratch = rewriter.create<arith::ConstantOp>(
              loc, rewriter.getI64IntegerAttr(kFillScratchAddress));
          rewriter.create<tx81::MemsetOp>(loc, scratch, value, count, dst.fmt);
          rewriter.create<tx81::BarrierOp>(loc);
          rewriter.create<tx81::Wdma1dOp>(loc, scratch, dst.address, count,
                                          dst.fmt);
        }
        toErase.push_back(fill);
        return;
      }

      if (auto pad = dyn_cast<xta::PadOp>(op)) {
        auto srcIt = buffers.find(pad.getSrc());
        auto dstIt = buffers.find(pad.getDst());
        if (srcIt == buffers.end() || dstIt == buffers.end()) {
          pad.emitError("pad operands must be xta.alloc results");
          failed = true;
          return;
        }
        const BufferInfo &src = srcIt->second;
        const BufferInfo &dst = dstIt->second;
        if (src.space != xta::MemorySpace::Shared ||
            dst.space != xta::MemorySpace::Shared) {
          pad.emitError("pad requires SPM buffers");
          failed = true;
          return;
        }
        if (src.fmt != dst.fmt) {
          pad.emitError("pad operands must share one data format");
          failed = true;
          return;
        }
        int64_t elemBytes = formatBytes(src.fmt);
        int64_t inner = pad.getInner();
        if (elemBytes <= 0 || inner <= 0) {
          pad.emitError("unsupported pad element format");
          failed = true;
          return;
        }
        int64_t lanes = src.count / inner;
        if (lanes <= 0 || dst.count % lanes != 0) {
          pad.emitError("pad destination does not match the lane count");
          failed = true;
          return;
        }
        int64_t dstInner = dst.count / lanes;
        if (lanes > INT32_MAX || inner > INT32_MAX || dstInner > INT32_MAX ||
            (int64_t)std::max(inner, dstInner) * elemBytes > INT32_MAX) {
          pad.emitError("pad dimensions exceed the hardware limits");
          failed = true;
          return;
        }

        rewriter.setInsertionPoint(pad);
        auto loc = pad.getLoc();
        if (dstInner > inner) {
          auto fill = pad.getFill();
          if (!fill) {
            pad.emitError("padding a wider destination requires a fill value");
            failed = true;
            return;
          }
          int64_t bits = constantBits(*fill);
          Value value = rewriter.create<arith::ConstantOp>(
              loc, rewriter.getI32IntegerAttr(bits));
          Value count = rewriter.create<arith::ConstantOp>(
              loc, rewriter.getI32IntegerAttr(dst.count));
          rewriter.create<tx81::MemsetOp>(loc, dst.address, value, count,
                                          dst.fmt);
        }
        int64_t copyElems = std::min(inner, dstInner);
        if (copyElems == inner && inner == dstInner) {
          Value count = rewriter.create<arith::ConstantOp>(
              loc, rewriter.getI32IntegerAttr(dst.count));
          rewriter.create<tx81::MemcpyOp>(loc, src.address, dst.address, count,
                                          dst.fmt);
        } else {
          auto i32Attr = [&](int64_t attr) {
            return rewriter.getI32IntegerAttr(attr);
          };
          rewriter.create<tx81::GatherScatterOp>(
              loc, src.address, dst.address, i32Attr(copyElems * elemBytes),
              i32Attr(1), i32Attr(1), i32Attr(inner * elemBytes), i32Attr(1),
              i32Attr(1), i32Attr(lanes), i32Attr(1), i32Attr(1),
              i32Attr(dstInner * elemBytes), i32Attr(1), i32Attr(1),
              i32Attr(lanes));
        }
        // The gather-scatter barrier is inserted by --tx81-insert-barrier.
        toErase.push_back(pad);
        return;
      }

      if (auto barrier = dyn_cast<xta::SyncOp>(op)) {
        rewriter.setInsertionPoint(barrier);
        rewriter.create<tx81::BarrierOp>(barrier.getLoc());
        toErase.push_back(barrier);
        return;
      }

      if (auto pid = dyn_cast<xta::ProgramIdOp>(op)) {
        rewriter.setInsertionPoint(pid);
        auto lowered = rewriter.create<tx81::ProgramIdOp>(
            pid.getLoc(), pid.getType(), pid.getAxis());
        pid.replaceAllUsesWith(lowered.getResult());
        toErase.push_back(pid);
      }
    });

    if (failed)
      return false;

    for (Operation *op : toErase)
      op->erase();

    for (Operation *alloc : allocations) {
      if (!alloc->use_empty()) {
        alloc->emitError("xta.alloc still has uses after T1 lowering");
        return false;
      }
      alloc->erase();
    }

    // `xta.loop` becomes a structured loop only after its body is lowered, so
    // the body holds plain tx81/arith ops when it moves into `scf.for`. Nested
    // loops are converted outermost first; the inner op survives the move.
    SmallVector<xta::LoopOp> loops;
    func.walk([&](xta::LoopOp loop) { loops.push_back(loop); });
    for (xta::LoopOp loop : loops) {
      if (!lowerLoop(loop, rewriter))
        return false;
    }

    // The ABI exposes one void *args parameter. Drop the original memref
    // arguments once every lowered operation uses the loaded addresses.
    if (hasKernelArgs) {
      for (unsigned i = 0; i < oldArgCount; ++i) {
        if (!entry.getArgument(i).use_empty()) {
          func.emitError("T1 kernel parameter still has uses after lowering");
          return false;
        }
      }
      entry.eraseArguments(0, oldArgCount);
      SmallVector<Type> inputs{rewriter.getI64Type()};
      func.setType(rewriter.getFunctionType(
          inputs, func.getFunctionType().getResults()));
      // The original memref arguments are gone, so their annotations must go
      // too: a stale arg_attrs entry would land on the args pointer and stock
      // MLIR tools cannot parse the xta dialect attribute.
      func.removeArgAttrsAttr();
    }
    return true;
  }

  /// Returns the declared layout kind of an allocation, or an empty string.
  static llvm::StringRef allocLayout(Value buffer) {
    return tx81::layoutKind(buffer);
  }

  static bool isBlockedLayout(Value buffer) {
    return tx81::isBlockedLayout(buffer);
  }

  /// Lowers `xta.copy_region` to one strided DMA descriptor.
  ///
  /// The tile side is contiguous in the layout implied by `extents`, so its
  /// stride list is the row-major stride of those extents. The buffer side
  /// keeps its own strides and adds the flat start offset. The CRT reads a
  /// 4-D descriptor as (innermost count, then up to three (stride, iteration)
  /// pairs), so the trailing extents are folded into the iteration list from
  /// the innermost out and any leading extents beyond three become the outer
  /// loop of several descriptors.
  bool lowerCopyRegion(xta::CopyRegionOp op, IRRewriter &rewriter,
                       DenseMap<Value, BufferInfo> &buffers,
                       SmallVectorImpl<Operation *> &toErase) {
    auto srcIt = buffers.find(op.getSrc());
    auto dstIt = buffers.find(op.getDst());
    if (srcIt == buffers.end() || dstIt == buffers.end()) {
      op.emitError("copy_region operands must be xta.alloc results or kernel "
                   "parameters");
      return false;
    }
    const BufferInfo &src = srcIt->second;
    const BufferInfo &dst = dstIt->second;
    if (src.fmt != dst.fmt) {
      op.emitError("copy_region requires matching dtypes");
      return false;
    }
    auto extents = SmallVector<int64_t>(op.getExtents());
    auto srcStrides = SmallVector<int64_t>(op.getSrcStrides());
    auto dstStrides = SmallVector<int64_t>(op.getDstStrides());
    if (extents.empty() || srcStrides.size() != extents.size() ||
        dstStrides.size() != extents.size()) {
      op.emitError("copy_region requires one extent and stride per axis");
      return false;
    }
    bool srcShared = src.space == xta::MemorySpace::Shared;
    bool dstShared = dst.space == xta::MemorySpace::Shared;
    if (!srcShared && !dstShared) {
      op.emitError("copy_region supports at most one global side");
      return false;
    }

    int64_t elementCount = product(extents);

    // The SPM side is the whole tile allocation, so its addresses are packed
    // row-major in the extents; the other side is a region of its buffer.

    // Set the insertion point first: the rewriter may still be inside a loop
    // region left by the previous lowering, and a constant created there would
    // not dominate this op.
    rewriter.setInsertionPoint(op);
    Value count = rewriter.create<arith::ConstantOp>(
        op.getLoc(), rewriter.getI32IntegerAttr(elementCount));
    auto loc = op.getLoc();

    // A plain 1-D transfer is only valid when both sides are fully
    // contiguous in the extents; a unit innermost stride alone still has a
    // row pitch to honour (for example a tile row inside a larger matrix).
    SmallVector<int64_t> packedStrides(extents.size(), 1);
    for (int64_t axis = extents.size() - 2; axis >= 0; --axis)
      packedStrides[axis] = packedStrides[axis + 1] * extents[axis + 1];
    // The offsets are element counts; the buffers hold byte addresses. They
    // must be folded in before the contiguity branch: a whole-extent tile copy
    // is contiguous yet still needs the (dynamic) start offset.
    auto scaleOffset = [&](Value base, Value elements,
                           int64_t elementBytes) -> Value {
      Value bytes = rewriter.create<arith::ConstantOp>(
          loc, rewriter.getI64IntegerAttr(elementBytes));
      Value scaled = rewriter.create<arith::MulIOp>(loc, elements, bytes);
      return rewriter.create<arith::AddIOp>(loc, base, scaled);
    };
    Value srcAddress =
        scaleOffset(src.address, op.getSrcOffset(), formatBytes(src.fmt));
    Value dstAddress =
        scaleOffset(dst.address, op.getDstOffset(), formatBytes(dst.fmt));

    if (srcShared && dstShared) {
      // Both sides are SPM: a strided gather-scatter materializes an affine
      // elementwise operand (a RoPE pair, a pooling window) or writes an
      // affine result. The descriptor carries bytes per innermost element and
      // three (stride, iteration) pairs per side, outermost first.
      if (extents.size() > 3) {
        op.emitError("an SPM-to-SPM copy_region supports at most three axes");
        return false;
      }
      int64_t elemBytes = formatBytes(src.fmt);
      if (elemBytes <= 0) {
        op.emitError("unsupported copy_region element type");
        return false;
      }
      // `size` is the element width: the descriptor's iteration counts walk the
      // strided axes, and the innermost extent is implied by the byte strides.
      int64_t runBytes = elemBytes;
      SmallVector<int64_t, 3> srcBytes(3, 0);
      SmallVector<int64_t, 3> dstBytes(3, 0);
      SmallVector<int64_t, 3> iterations(3, 1);
      for (int axis = static_cast<int>(extents.size()) - 1, slot = 2; axis >= 0;
           --axis, --slot) {
        iterations[slot] = extents[axis];
        srcBytes[slot] = srcStrides[axis] * elemBytes;
        dstBytes[slot] = dstStrides[axis] * elemBytes;
      }
      rewriter.create<tx81::GatherScatterOp>(
          loc, srcAddress, dstAddress,
          rewriter.getI32IntegerAttr(static_cast<int32_t>(runBytes)),
          rewriter.getI32IntegerAttr(srcBytes[0]),
          rewriter.getI32IntegerAttr(srcBytes[1]),
          rewriter.getI32IntegerAttr(srcBytes[2]),
          rewriter.getI32IntegerAttr(iterations[0]),
          rewriter.getI32IntegerAttr(iterations[1]),
          rewriter.getI32IntegerAttr(iterations[2]),
          rewriter.getI32IntegerAttr(dstBytes[0]),
          rewriter.getI32IntegerAttr(dstBytes[1]),
          rewriter.getI32IntegerAttr(dstBytes[2]),
          rewriter.getI32IntegerAttr(iterations[0]),
          rewriter.getI32IntegerAttr(iterations[1]),
          rewriter.getI32IntegerAttr(iterations[2]));
      toErase.push_back(op);
      return true;
    }

    // A pre-packed weight already has the engine's blocked layout in DDR: the
    // tile is `blocks` contiguous runs of `rows * base` elements at a stride
    // of the full channel extent, and the staging destination is packed in the
    // same (block, row, lane) order. One descriptor covers it, with a run far
    // above the 1 KB bandwidth knee.
    if (isBlockedLayout(op.getSrc()) && isBlockedLayout(op.getDst()) &&
        !srcShared && extents.size() == 2) {
      auto srcType = dyn_cast<MemRefType>(op.getSrc().getType());
      if (!srcType || !srcType.hasStaticShape() || srcType.getRank() != 2) {
        op.emitError("a pre-packed operand needs a static 2-D shape");
        return false;
      }
      int64_t base = tx81::channelAlignBase(formatBytes(dst.fmt));
      int64_t blocks = extents.back() / base;
      if (blocks * base != extents.back()) {
        op.emitError("channel-blocked staging requires a whole number of "
                     "engine blocks on the innermost axis");
        return false;
      }
      int64_t rows = extents[0];
      int64_t channelRows = srcType.getShape()[0];
      Value run = rewriter.create<arith::ConstantOp>(
          loc, rewriter.getI32IntegerAttr(static_cast<int32_t>(rows * base)));
      SmallVector<int64_t> blockedStrides = {channelRows * base, 0, 0};
      SmallVector<int64_t> blockedIterations = {blocks, 1, 1};
      rewriter.create<tx81::Rdma4dOp>(
          loc, srcAddress, dstAddress, run,
          rewriter.getDenseI64ArrayAttr(blockedStrides),
          rewriter.getDenseI64ArrayAttr(blockedIterations),
          rewriter.getI32IntegerAttr(src.fmt));
      toErase.push_back(op);
      return true;
    }

    // A blocked layout stores a permutation of the logical tile, so equal
    // logical strides do not mean a contiguous copy. Only the row-major path
    // may take the 1-D shortcut.
    bool fullyContiguous = [&] {
      if (isBlockedLayout(op.getSrc()) || isBlockedLayout(op.getDst()))
        return false;
      for (size_t axis = 0; axis < extents.size(); ++axis) {
        if (srcStrides[axis] != packedStrides[axis] ||
            dstStrides[axis] != packedStrides[axis])
          return false;
      }
      return true;
    }();
    if (fullyContiguous) {
      if (srcShared) {
        rewriter.create<tx81::Wdma1dOp>(loc, srcAddress, dstAddress, count,
                                        src.fmt);
      } else {
        rewriter.create<tx81::Rdma1dOp>(loc, srcAddress, dstAddress, count,
                                        src.fmt);
      }
      toErase.push_back(op);
      return true;
    }

    // The SPM side is the packed tile; the global side carries the strides
    // that the descriptor walks. Build the (stride, iteration) pairs for the
    // global side from the innermost axis out.
    auto bufferStrides = srcShared ? dstStrides : srcStrides;
    SmallVector<int64_t> strides;
    SmallVector<int64_t> iterations;
    for (int64_t axis = extents.size() - 2; axis >= 0; --axis) {
      strides.push_back(bufferStrides[axis]);
      iterations.push_back(extents[axis]);
    }
    if (strides.size() > 3) {
      op.emitError("copy_region supports at most three outer descriptor axes");
      return false;
    }
    // An unused descriptor axis is one block of stride 0, matching the
    // vendor's own __Rdma4d call, which passes each axis extent (>= 1) as its
    // iteration count. Padded zeros would encode "zero blocks" instead and are
    // outside the tested usage.
    strides.resize(3, 0);
    iterations.resize(3, 1);

    auto stridesAttr = rewriter.getDenseI64ArrayAttr(strides);
    auto iterationsAttr = rewriter.getDenseI64ArrayAttr(iterations);
    auto fmtAttr = rewriter.getI32IntegerAttr(src.fmt);
    // The CRT takes the SPM pointer first for both directions.
    // A staging buffer that feeds a GEMM operand is written directly in the
    // engine's channel-blocked layout `(channel/base, rows, base)`: one
    // descriptor per whole block, and the destination advances by the packed
    // block size (K84).
    if (isBlockedLayout(op.getDst())) {
      int64_t base = tx81::channelAlignBase(formatBytes(dst.fmt));
      int64_t blocks = extents.back() / base;
      if (blocks * base != extents.back()) {
        op.emitError("channel-blocked staging requires a whole number of "
                     "engine blocks on the innermost axis");
        return false;
      }
      int64_t outer = 1;
      for (size_t axis = 0; axis + 1 < extents.size(); ++axis)
        outer *= extents[axis];
      int64_t elemBytes = formatBytes(dst.fmt);
      Value blockCount = rewriter.create<arith::ConstantOp>(
          loc, rewriter.getI32IntegerAttr(base));
      for (int64_t block = 0; block < blocks; ++block) {
        Value blockSrc =
            addOffset(rewriter, loc, srcAddress, block * base * elemBytes);
        Value blockDst = addOffset(rewriter, loc, dstAddress,
                                   block * outer * base * elemBytes);
        if (srcShared) {
          rewriter.create<tx81::Wdma4dOp>(loc, blockSrc, blockDst, blockCount,
                                          stridesAttr, iterationsAttr, fmtAttr);
        } else {
          rewriter.create<tx81::Rdma4dOp>(loc, blockSrc, blockDst, blockCount,
                                          stridesAttr, iterationsAttr, fmtAttr);
        }
      }
      toErase.push_back(op);
      return true;
    }

    Value countValue = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI32IntegerAttr(extents.back()));
    if (!stridedDmaRows) {
      if (srcShared) {
        rewriter.create<tx81::Wdma4dOp>(loc, srcAddress, dstAddress, countValue,
                                        stridesAttr, iterationsAttr, fmtAttr);
      } else {
        rewriter.create<tx81::Rdma4dOp>(loc, srcAddress, dstAddress, countValue,
                                        stridesAttr, iterationsAttr, fmtAttr);
      }
      toErase.push_back(op);
      return true;
    }

    // Default: one contiguous 1-D DMA per outer row. This is what the CRT's
    // __Rdma fallback does for ranks below four, so it stays on the path the
    // vendor kernels already use.
    int64_t rows = 1;
    for (size_t axis = 0; axis + 1 < extents.size(); ++axis)
      rows *= extents[axis];
    if (rows > 4096) {
      op.emitError("strided copy expands to too many row transfers; reduce "
                   "the tile or use strided-dma=4d");
      return false;
    }
    SmallVector<int64_t> outerIndices(extents.size() - 1, 0);
    int64_t elemBytes = formatBytes(src.fmt);
    for (int64_t row = 0; row < rows; ++row) {
      int64_t srcDelta = 0;
      int64_t dstDelta = 0;
      for (size_t axis = 0; axis + 1 < extents.size(); ++axis) {
        srcDelta += outerIndices[axis] * srcStrides[axis];
        dstDelta += outerIndices[axis] * dstStrides[axis];
      }
      Value rowSrc = addOffset(rewriter, loc, srcAddress, srcDelta * elemBytes);
      Value rowDst = addOffset(rewriter, loc, dstAddress, dstDelta * elemBytes);
      if (srcShared) {
        rewriter.create<tx81::Wdma1dOp>(loc, rowSrc, rowDst, countValue,
                                        src.fmt);
      } else {
        rewriter.create<tx81::Rdma1dOp>(loc, rowSrc, rowDst, countValue,
                                        src.fmt);
      }
      for (int64_t axis = static_cast<int64_t>(outerIndices.size()) - 1;
           axis >= 0; --axis) {
        if (++outerIndices[axis] < extents[axis])
          break;
        outerIndices[axis] = 0;
      }
    }
    toErase.push_back(op);
    return true;
  }

  static int64_t product(llvm::ArrayRef<int64_t> shape) {
    int64_t value = 1;
    for (int64_t dim : shape)
      value *= dim;
    return value;
  }

  static Value addOffset(IRRewriter &rewriter, Location loc, Value base,
                         int64_t offset) {
    if (offset == 0)
      return base;
    Value constant = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI64IntegerAttr(offset));
    return rewriter.create<arith::AddIOp>(loc, base, constant);
  }

  static int64_t constantBits(Attribute attr) {
    if (auto floatAttr = dyn_cast<FloatAttr>(attr))
      return floatAttr.getValue().bitcastToAPInt().getZExtValue();
    if (auto intAttr = dyn_cast<IntegerAttr>(attr))
      return intAttr.getInt();
    return -1;
  }

  void emitVV(IRRewriter &rewriter, Location loc, xta::ElementwiseKind kind,
              int64_t fmt, Value src0, Value src1, Value out, int64_t count) {
    Value countValue = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI32IntegerAttr(count));
    auto fmtAttr = rewriter.getI32IntegerAttr(fmt);
    switch (kind) {
    case xta::ElementwiseKind::Add:
      rewriter.create<tx81::AddVVOp>(loc, src0, src1, out, countValue, fmtAttr);
      break;
    case xta::ElementwiseKind::Sub:
      rewriter.create<tx81::SubVVOp>(loc, src0, src1, out, countValue, fmtAttr);
      break;
    case xta::ElementwiseKind::Mul:
      rewriter.create<tx81::MulVVOp>(loc, src0, src1, out, countValue, fmtAttr);
      break;
    case xta::ElementwiseKind::Div:
      rewriter.create<tx81::DivVVOp>(loc, src0, src1, out, countValue, fmtAttr);
      break;
    case xta::ElementwiseKind::Max:
      rewriter.create<tx81::MaxVVOp>(loc, src0, src1, out, countValue, fmtAttr);
      break;
    case xta::ElementwiseKind::Min:
      rewriter.create<tx81::MinVVOp>(loc, src0, src1, out, countValue, fmtAttr);
      break;
    case xta::ElementwiseKind::Eq:
      rewriter.create<tx81::EqVVOp>(loc, src0, src1, out, countValue, fmtAttr);
      break;
    case xta::ElementwiseKind::Ne:
      rewriter.create<tx81::NeVVOp>(loc, src0, src1, out, countValue, fmtAttr);
      break;
    case xta::ElementwiseKind::Lt:
      rewriter.create<tx81::LtVVOp>(loc, src0, src1, out, countValue, fmtAttr);
      break;
    case xta::ElementwiseKind::Le:
      rewriter.create<tx81::LeVVOp>(loc, src0, src1, out, countValue, fmtAttr);
      break;
    case xta::ElementwiseKind::Gt:
      rewriter.create<tx81::GtVVOp>(loc, src0, src1, out, countValue, fmtAttr);
      break;
    case xta::ElementwiseKind::Ge:
      rewriter.create<tx81::GeVVOp>(loc, src0, src1, out, countValue, fmtAttr);
      break;
    }
  }

  void emitVS(IRRewriter &rewriter, Location loc, xta::ElementwiseKind kind,
              int64_t fmt, Value src0, Value value, Value out, int64_t count) {
    Value countValue = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI32IntegerAttr(count));
    auto fmtAttr = rewriter.getI32IntegerAttr(fmt);
    switch (kind) {
    case xta::ElementwiseKind::Add:
      rewriter.create<tx81::AddVSOp>(loc, src0, value, out, countValue,
                                     fmtAttr);
      break;
    case xta::ElementwiseKind::Sub:
      rewriter.create<tx81::SubVSOp>(loc, src0, value, out, countValue,
                                     fmtAttr);
      break;
    case xta::ElementwiseKind::Mul:
      rewriter.create<tx81::MulVSOp>(loc, src0, value, out, countValue,
                                     fmtAttr);
      break;
    case xta::ElementwiseKind::Div:
      rewriter.create<tx81::DivVSOp>(loc, src0, value, out, countValue,
                                     fmtAttr);
      break;
    case xta::ElementwiseKind::Max:
      rewriter.create<tx81::MaxVSOp>(loc, src0, value, out, countValue,
                                     fmtAttr);
      break;
    case xta::ElementwiseKind::Min:
      rewriter.create<tx81::MinVSOp>(loc, src0, value, out, countValue,
                                     fmtAttr);
      break;
    case xta::ElementwiseKind::Eq:
      rewriter.create<tx81::EqVSOp>(loc, src0, value, out, countValue, fmtAttr);
      break;
    case xta::ElementwiseKind::Ne:
      rewriter.create<tx81::NeVSOp>(loc, src0, value, out, countValue, fmtAttr);
      break;
    case xta::ElementwiseKind::Lt:
      rewriter.create<tx81::LtVSOp>(loc, src0, value, out, countValue, fmtAttr);
      break;
    case xta::ElementwiseKind::Le:
      rewriter.create<tx81::LeVSOp>(loc, src0, value, out, countValue, fmtAttr);
      break;
    case xta::ElementwiseKind::Gt:
      rewriter.create<tx81::GtVSOp>(loc, src0, value, out, countValue, fmtAttr);
      break;
    case xta::ElementwiseKind::Ge:
      rewriter.create<tx81::GeVSOp>(loc, src0, value, out, countValue, fmtAttr);
      break;
    }
  }

  void emitAtomicVV(IRRewriter &rewriter, Location loc, xta::AtomicKind kind,
                    int64_t fmt, Value src0, Value src1, Value out,
                    int64_t count) {
    Value countValue = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI32IntegerAttr(count));
    auto fmtAttr = rewriter.getI32IntegerAttr(fmt);
    switch (kind) {
    case xta::AtomicKind::Add:
      rewriter.create<tx81::AddVVOp>(loc, src0, src1, out, countValue, fmtAttr);
      break;
    case xta::AtomicKind::Min:
      rewriter.create<tx81::MinVVOp>(loc, src0, src1, out, countValue, fmtAttr);
      break;
    case xta::AtomicKind::Max:
      rewriter.create<tx81::MaxVVOp>(loc, src0, src1, out, countValue, fmtAttr);
      break;
    case xta::AtomicKind::Mul:
      rewriter.create<tx81::MulVVOp>(loc, src0, src1, out, countValue, fmtAttr);
      break;
    }
  }

  void emitUnary(IRRewriter &rewriter, Location loc, xta::UnaryKind kind,
                 int64_t fmt, Value src, Value out, int64_t count) {
    Value countValue = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI32IntegerAttr(count));
    auto fmtAttr = rewriter.getI32IntegerAttr(fmt);
    switch (kind) {
    case xta::UnaryKind::Abs:
      rewriter.create<tx81::AbsVVOp>(loc, src, out, countValue, fmtAttr);
      break;
    case xta::UnaryKind::Sqrt:
      rewriter.create<tx81::SqrtVVOp>(loc, src, out, countValue, fmtAttr);
      break;
    case xta::UnaryKind::Rsqrt:
      rewriter.create<tx81::RsqrtVVOp>(loc, src, out, countValue, fmtAttr);
      break;
    case xta::UnaryKind::Exp:
      rewriter.create<tx81::ExpOp>(loc, src, out, countValue, fmtAttr);
      break;
    case xta::UnaryKind::Exp2:
      rewriter.create<tx81::Exp2Op>(loc, src, out, countValue, fmtAttr);
      break;
    case xta::UnaryKind::Log2:
      rewriter.create<tx81::Log2Op>(loc, src, out, countValue, fmtAttr);
      break;
    case xta::UnaryKind::Ln:
      rewriter.create<tx81::LnOp>(loc, src, out, countValue, fmtAttr);
      break;
    case xta::UnaryKind::Tanh:
      rewriter.create<tx81::TanhOp>(loc, src, out, countValue, fmtAttr);
      break;
    case xta::UnaryKind::Sigmoid:
      rewriter.create<tx81::SigmoidOp>(loc, src, out, countValue, fmtAttr);
      break;
    case xta::UnaryKind::Neg:
      rewriter.create<tx81::NegVVOp>(loc, src, out, countValue, fmtAttr);
      break;
    case xta::UnaryKind::Recip:
      rewriter.create<tx81::RecipVVOp>(loc, src, out, countValue, fmtAttr);
      break;
    case xta::UnaryKind::Sin:
      rewriter.create<tx81::SinOp>(loc, src, out, countValue, fmtAttr);
      break;
    case xta::UnaryKind::Cos:
      rewriter.create<tx81::CosOp>(loc, src, out, countValue, fmtAttr);
      break;
    case xta::UnaryKind::Erf:
      rewriter.create<tx81::ErfOp>(loc, src, out, countValue, fmtAttr);
      break;
    }
  }

  bool lowerSelect(xta::SelectOp op, IRRewriter &rewriter,
                   DenseMap<Value, BufferInfo> &buffers,
                   SmallVectorImpl<Operation *> &toErase) {
    auto loc = op.getLoc();
    rewriter.setInsertionPoint(op);
    auto outIt = buffers.find(op.getOutput());
    auto condIt = buffers.find(op.getCondition());
    auto trueIt = buffers.find(op.getTrueValue());
    auto falseIt = buffers.find(op.getFalseValue());
    if (outIt == buffers.end() || condIt == buffers.end() ||
        trueIt == buffers.end() || falseIt == buffers.end()) {
      op.emitError(
          "T2 select operands must be xta.alloc results or kernel parameters");
      return false;
    }
    const BufferInfo &dst = outIt->second;
    const BufferInfo &cond = condIt->second;
    const BufferInfo &trueValue = trueIt->second;
    const BufferInfo &falseValue = falseIt->second;
    if (dst.space != xta::MemorySpace::Shared ||
        cond.space != xta::MemorySpace::Shared ||
        trueValue.space != xta::MemorySpace::Shared ||
        falseValue.space != xta::MemorySpace::Shared) {
      op.emitError("T2 select requires SPM buffers");
      return false;
    }
    if (dst.count != cond.count || dst.count != trueValue.count ||
        dst.count != falseValue.count || dst.fmt != cond.fmt ||
        dst.fmt != trueValue.fmt || dst.fmt != falseValue.fmt) {
      op.emitError("T2 select operands must share one shape and data format");
      return false;
    }
    Value count = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI32IntegerAttr(dst.count));
    // The destination starts as the false value; the masked move then writes
    // the true value only where the condition is nonzero.
    rewriter.create<tx81::MemcpyOp>(loc, falseValue.address, dst.address, count,
                                    dst.fmt);
    rewriter.create<tx81::MaskMoveOp>(loc, trueValue.address, dst.address,
                                      count, cond.address, dst.fmt);
    // The mask and the branches are scratch buffers the allocator may hand to a
    // later DMA fill/copy as soon as this op's last use passes. A DMA write
    // that lands while the CGRA engine still reads the mask would corrupt the
    // select, so drain before the next op.
    rewriter.create<tx81::BarrierOp>(loc);
    toErase.push_back(op);
    return true;
  }

  bool lowerUnary(xta::UnaryOp op, IRRewriter &rewriter,
                  DenseMap<Value, BufferInfo> &buffers,
                  SmallVectorImpl<Operation *> &toErase) {
    auto outIt = buffers.find(op.getOutput());
    auto inIt = buffers.find(op.getInput());
    if (outIt == buffers.end() || inIt == buffers.end()) {
      op.emitError("T2 unary operands must be xta.alloc results or kernel "
                   "parameters");
      return false;
    }
    const BufferInfo &dst = outIt->second;
    const BufferInfo &src = inIt->second;
    if (dst.space != xta::MemorySpace::Shared ||
        src.space != xta::MemorySpace::Shared) {
      op.emitError("T2 unary requires SPM buffers");
      return false;
    }
    auto outType = cast<MemRefType>(op.getOutput().getType());
    auto elementType = outType.getElementType();
    if (!elementType.isF16() && !elementType.isBF16() && !elementType.isF32()) {
      op.emitError("T2 unary requires a floating-point element type");
      return false;
    }
    auto inType = cast<MemRefType>(op.getInput().getType());
    if (!inType.getShape().equals(outType.getShape())) {
      op.emitError("T2 unary requires matching input and output shapes");
      return false;
    }
    if (src.fmt != dst.fmt) {
      op.emitError("T2 unary operands must share one data format");
      return false;
    }
    rewriter.setInsertionPoint(op);
    // Rounding kinds convert through int32: one f32 -> i32 conversion with the
    // directed (floor/ceil/trunc) or nearest-even mode, then i32 -> f32, which
    // is exact for integers. xta-spm-allocate reserves the int32 scratch.
    auto kind = op.getOp();
    bool converts =
        kind == xta::UnaryKind::Floor || kind == xta::UnaryKind::Ceil ||
        kind == xta::UnaryKind::Trunc || kind == xta::UnaryKind::Round;
    if (converts) {
      if (dst.fmt != 5 || src.fmt != 5) {
        op.emitError("a rounding unary requires f32 operands");
        return false;
      }
      auto scratchAttr = op->getAttrOfType<IntegerAttr>("convert_scratch");
      if (!scratchAttr) {
        op.emitError("run xta-spm-allocate before xta-to-tx81 for a rounding "
                     "unary");
        return false;
      }
      int64_t rnd = 0; // RND_NEAREST_EVEN
      if (kind == xta::UnaryKind::Trunc)
        rnd = 1; // RND_ZERO
      else if (kind == xta::UnaryKind::Ceil)
        rnd = 2; // RND_POS_INF
      else if (kind == xta::UnaryKind::Floor)
        rnd = 3; // RND_NEG_INF
      Value count = rewriter.create<arith::ConstantOp>(
          op.getLoc(), rewriter.getI32IntegerAttr(dst.count));
      Value scratch = rewriter.create<arith::ConstantOp>(
          op.getLoc(),
          rewriter.getI64IntegerAttr(kSpmBase + scratchAttr.getInt()));
      rewriter.create<tx81::Fp32ToInt32Op>(op.getLoc(), src.address, scratch,
                                           count,
                                           rewriter.getI32IntegerAttr(rnd));
      rewriter.create<tx81::Int32ToFp32Op>(op.getLoc(), scratch, dst.address,
                                           count,
                                           rewriter.getI32IntegerAttr(0));
      toErase.push_back(op);
      return true;
    }
    emitUnary(rewriter, op.getLoc(), op.getOp(), dst.fmt, src.address,
              dst.address, dst.count);
    toErase.push_back(op);
    return true;
  }

  void emitReduce(IRRewriter &rewriter, Location loc, xta::ReduceKind kind,
                  int64_t fmt, Value src, Value dst, int64_t dim,
                  llvm::ArrayRef<int64_t> shape) {
    auto shapeAttr = rewriter.getI64ArrayAttr(shape);
    auto dimAttr = rewriter.getI32IntegerAttr(dim);
    auto fmtAttr = rewriter.getI32IntegerAttr(fmt);
    switch (kind) {
    case xta::ReduceKind::Sum:
      rewriter.create<tx81::ReduceSumOp>(loc, src, dst, dimAttr, shapeAttr,
                                         fmtAttr);
      break;
    case xta::ReduceKind::Avg:
      rewriter.create<tx81::ReduceAvgOp>(loc, src, dst, dimAttr, shapeAttr,
                                         fmtAttr);
      break;
    case xta::ReduceKind::Max:
      rewriter.create<tx81::ReduceMaxOp>(loc, src, dst, dimAttr, shapeAttr,
                                         fmtAttr);
      break;
    case xta::ReduceKind::Min:
      rewriter.create<tx81::ReduceMinOp>(loc, src, dst, dimAttr, shapeAttr,
                                         fmtAttr);
      break;
    case xta::ReduceKind::Mul:
      rewriter.create<tx81::ReduceMulOp>(loc, src, dst, dimAttr, shapeAttr,
                                         fmtAttr);
      break;
    }
  }

  // The engine's C-direction reduce is exact for a single 64-wide channel
  // block; with a wider reduced extent and more than one leading row it reads
  // the wrong stride. Issue one reduce per leading row (w == 1), which is the
  // vendor softmax pattern, and let the caller compact the 4-element slots.
  void emitInnermostReduce(IRRewriter &rewriter, Location loc,
                           xta::ReduceKind kind, int64_t fmt, Value src,
                           Value scratch, int64_t leading, int64_t reduced,
                           int64_t slotBytes, int64_t elemBytes) {
    if (reduced <= 64 || leading == 1) {
      emitReduce(rewriter, loc, kind, fmt, src, scratch, /*dim=*/0,
                 {1, 1, leading, reduced});
      return;
    }
    for (int64_t row = 0; row < leading; ++row) {
      Value srcOffset =
          addOffset(rewriter, loc, src, row * reduced * elemBytes);
      Value dstOffset = addOffset(rewriter, loc, scratch, row * slotBytes);
      emitReduce(rewriter, loc, kind, fmt, srcOffset, dstOffset, /*dim=*/0,
                 {1, 1, 1, reduced});
    }
  }

  bool lowerReduce(xta::ReduceOp op, IRRewriter &rewriter,
                   DenseMap<Value, BufferInfo> &buffers,
                   SmallVectorImpl<Operation *> &toErase) {
    auto srcIt = buffers.find(op.getSrc());
    auto dstIt = buffers.find(op.getDst());
    if (srcIt == buffers.end() || dstIt == buffers.end()) {
      op.emitError("T3 reduce operands must be xta.alloc results");
      return false;
    }
    const BufferInfo &src = srcIt->second;
    const BufferInfo &dst = dstIt->second;
    if (src.space != xta::MemorySpace::Shared ||
        dst.space != xta::MemorySpace::Shared) {
      op.emitError("T3 reduce requires SPM buffers");
      return false;
    }
    if (src.fmt != dst.fmt) {
      op.emitError("T3 reduce operands must share one data format");
      return false;
    }
    auto srcType = cast<MemRefType>(op.getSrc().getType());
    if (!srcType.hasStaticShape()) {
      op.emitError("T3 reduce requires a static source shape");
      return false;
    }
    int64_t axis = op.getAxis();
    int64_t rank = srcType.getRank();
    if (axis < 0 || axis >= rank) {
      op.emitError("T3 reduce axis is out of range");
      return false;
    }
    auto shape = srcType.getShape();
    int64_t leading = product(shape.take_front(axis));
    int64_t reduced = shape[axis];
    int64_t trailing = product(shape.drop_front(axis + 1));
    if (dst.count != leading * trailing) {
      op.emitError("T3 reduce destination size does not match the source");
      return false;
    }
    if (leading > 65535 || reduced > 65535 || trailing > 65535) {
      op.emitError("T3 reduce dimensions must fit in 16 bits");
      return false;
    }
    rewriter.setInsertionPoint(op);
    auto i32Attr = [&](int64_t value) {
      return rewriter.getI32IntegerAttr(value);
    };
    if (axis == rank - 1) {
      // reduce_mul runs the CRT software path, which writes one compact
      // element per leading position; reduce straight into dst (K50).
      if (op.getKind() == xta::ReduceKind::Mul) {
        emitReduce(rewriter, op.getLoc(), op.getKind(), dst.fmt, src.address,
                   dst.address, /*dim=*/0, {1, 1, leading, reduced});
        toErase.push_back(op);
        return true;
      }
      // The other kinds write one channel-tier slot per leading position, so
      // reduce into the reserved scratch window and compact it into dst. The
      // slot holds one 4-element tier: 16 bytes for f32 and 8 bytes for
      // f16/bf16.
      auto scratchAttr = op->getAttrOfType<IntegerAttr>("reduce_scratch");
      if (!scratchAttr) {
        op.emitError(
            "run xta-spm-allocate before xta-to-tx81 for an innermost reduce");
        return false;
      }
      int64_t elemBytes = formatBytes(dst.fmt);
      if (elemBytes <= 0) {
        op.emitError("unsupported reduce data format");
        return false;
      }
      int64_t slotBytes = kReduceSlotElements * elemBytes;
      Value scratch = rewriter.create<arith::ConstantOp>(
          op.getLoc(),
          rewriter.getI64IntegerAttr(kSpmBase + scratchAttr.getInt()));
      emitInnermostReduce(rewriter, op.getLoc(), op.getKind(), dst.fmt,
                          src.address, scratch, leading, reduced, slotBytes,
                          elemBytes);
      rewriter.create<tx81::GatherScatterOp>(
          op.getLoc(), scratch, dst.address, i32Attr(elemBytes),
          i32Attr(leading * slotBytes), i32Attr(leading * slotBytes),
          i32Attr(slotBytes), i32Attr(1), i32Attr(1), i32Attr(leading),
          i32Attr(leading * elemBytes), i32Attr(leading * elemBytes),
          i32Attr(elemBytes), i32Attr(1), i32Attr(1), i32Attr(leading));
      // The gather-scatter barrier is inserted by --tx81-insert-barrier (K64).
      toErase.push_back(op);
      return true;
    }

    // Fold the leading axes into H and reduce W; C keeps the trailing axes.
    emitReduce(rewriter, op.getLoc(), op.getKind(), dst.fmt, src.address,
               dst.address, /*dim=*/1, {1, leading, reduced, trailing});
    toErase.push_back(op);
    return true;
  }

  bool lowerCumsum(xta::CumsumOp op, IRRewriter &rewriter,
                   DenseMap<Value, BufferInfo> &buffers,
                   SmallVectorImpl<Operation *> &toErase) {
    auto srcIt = buffers.find(op.getSrc());
    auto dstIt = buffers.find(op.getDst());
    if (srcIt == buffers.end() || dstIt == buffers.end()) {
      op.emitError("T3 cumsum operands must be xta.alloc results");
      return false;
    }
    const BufferInfo &src = srcIt->second;
    const BufferInfo &dst = dstIt->second;
    if (src.space != xta::MemorySpace::Shared ||
        dst.space != xta::MemorySpace::Shared) {
      op.emitError("T3 cumsum requires SPM buffers");
      return false;
    }
    if (src.fmt != dst.fmt) {
      op.emitError("T3 cumsum operands must share one data format");
      return false;
    }
    auto srcType = cast<MemRefType>(op.getSrc().getType());
    if (!srcType.hasStaticShape() || srcType.getRank() == 0) {
      op.emitError("T3 cumsum requires a static source shape");
      return false;
    }
    auto scratchAttr = op->getAttrOfType<DenseI64ArrayAttr>("cumsum_scratch");
    if (!scratchAttr || scratchAttr.size() != 3) {
      op.emitError("run xta-spm-allocate before xta-to-tx81 for cumsum");
      return false;
    }
    int64_t axis = op.getAxis();
    int64_t extent = srcType.getShape()[axis];
    rewriter.setInsertionPoint(op);
    auto scratchAddress = [&](unsigned index) {
      return rewriter.create<arith::ConstantOp>(
          op.getLoc(),
          rewriter.getI64IntegerAttr(kSpmBase + scratchAttr[index]));
    };
    auto i32 = [&](int64_t value) -> IntegerAttr {
      return rewriter.getI32IntegerAttr(value);
    };
    // `pad` is the scanned extent; the non-innermost CRT path ignores it.
    rewriter.create<tx81::CumsumOp>(
        op.getLoc(), src.address, scratchAddress(0), scratchAddress(1),
        scratchAddress(2), i32(srcType.getRank()), i32(axis),
        rewriter.getI64ArrayAttr(srcType.getShape()), i32(extent), i32(dst.fmt),
        i32(op.getReverse()));
    // __CumsumPad writes the exclusive scan; add the source for inclusive.
    emitVV(rewriter, op.getLoc(), xta::ElementwiseKind::Add, dst.fmt,
           scratchAddress(0), src.address, dst.address, dst.count);
    toErase.push_back(op);
    return true;
  }

  bool lowerAtomic(xta::AtomicOp op, IRRewriter &rewriter,
                   DenseMap<Value, BufferInfo> &buffers,
                   SmallVectorImpl<Operation *> &toErase) {
    auto srcIt = buffers.find(op.getSrc());
    auto dstIt = buffers.find(op.getDst());
    if (srcIt == buffers.end() || dstIt == buffers.end()) {
      op.emitError("T3 atomic operands must be xta.alloc results or kernel "
                   "parameters");
      return false;
    }
    const BufferInfo &src = srcIt->second;
    const BufferInfo &dst = dstIt->second;
    if (src.space != xta::MemorySpace::Shared) {
      op.emitError("T3 atomic source must be an SPM buffer");
      return false;
    }
    if (dst.space == xta::MemorySpace::Shared) {
      op.emitError("T3 atomic destination must be a global buffer");
      return false;
    }
    if (src.fmt != dst.fmt || src.count != dst.count) {
      op.emitError("T3 atomic operands must match in shape and data format");
      return false;
    }
    auto scratchAttr = op->getAttrOfType<IntegerAttr>("atomic_scratch");
    if (!scratchAttr) {
      op.emitError("run xta-spm-allocate before xta-to-tx81 for atomic");
      return false;
    }
    // Anchor the insertion point: the rewriter may still be inside a loop
    // region left by the previous lowering.
    rewriter.setInsertionPoint(op);
    auto loc = op.getLoc();
    Value scratch = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI64IntegerAttr(kSpmBase + scratchAttr.getInt()));
    Value countValue = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI32IntegerAttr(dst.count));
    auto fmtAttr = rewriter.getI32IntegerAttr(dst.fmt);

    rewriter.create<tx81::AtomicBarrierInOp>(loc);
    rewriter.create<tx81::Rdma1dOp>(loc, dst.address, scratch, countValue,
                                    fmtAttr);
    rewriter.create<tx81::BarrierOp>(loc);
    // The logic unit has no int32 lane format; an FP32 lane is bit-identical
    // and is what the CRT uses for 4-byte bitwise operands (argmax/memset).
    emitAtomicVV(rewriter, loc, op.getKind(), dst.fmt, scratch, src.address,
                 scratch, dst.count);
    rewriter.create<tx81::BarrierOp>(loc);
    rewriter.create<tx81::Wdma1dOp>(loc, scratch, dst.address, countValue,
                                    fmtAttr);
    rewriter.create<tx81::BarrierOp>(loc);
    rewriter.create<tx81::AtomicBarrierOutOp>(loc);
    toErase.push_back(op);
    return true;
  }

  bool lowerGemm(xta::GemmOp op, IRRewriter &rewriter,
                 DenseMap<Value, BufferInfo> &buffers,
                 SmallVectorImpl<Operation *> &toErase) {
    auto aIt = buffers.find(op.getSrcA());
    auto bIt = buffers.find(op.getSrcB());
    auto dIt = buffers.find(op.getDst());
    if (aIt == buffers.end() || bIt == buffers.end() || dIt == buffers.end()) {
      op.emitError("T4 GEMM operands must be xta.alloc results");
      return false;
    }
    const BufferInfo &a = aIt->second;
    const BufferInfo &b = bIt->second;
    const BufferInfo &d = dIt->second;
    if (a.space != xta::MemorySpace::Shared ||
        b.space != xta::MemorySpace::Shared ||
        d.space != xta::MemorySpace::Shared) {
      op.emitError("T4 GEMM requires SPM operands");
      return false;
    }
    if (a.fmt != b.fmt) {
      op.emitError("T4 GEMM requires A and B to share one data format");
      return false;
    }
    bool int8 = a.fmt == 0;
    bool f32Inputs = a.fmt == 5;
    if (!int8 && !f32Inputs && a.fmt != 2 && a.fmt != 3) {
      op.emitError("T4 GEMM supports int8, f16, bf16, or f32 inputs");
      return false;
    }
    if (int8 ? d.fmt != 4 : d.fmt != 5) {
      op.emitError(int8 ? "T4 int8 GEMM requires an int32 accumulator "
                          "(dstFmt = 4)"
                        : "T4 GEMM requires an f32 accumulator (dstFmt = 5)");
      return false;
    }

    int64_t m = op.getM();
    int64_t n = op.getN();
    int64_t k = op.getK();
    if (m <= 0 || n <= 0 || k <= 0) {
      op.emitError("T4 GEMM requires positive M, N, and K");
      return false;
    }

    rewriter.setInsertionPoint(op);
    auto loc = op.getLoc();
    auto i32 = [&](int64_t value) { return rewriter.getI32IntegerAttr(value); };
    // dims is [M, K, N] for the engine. The engine polarity is enTransA ==
    // transpose_A and enTransB == !transpose_B, because the native right
    // operand is stored [N, K]. Accumulation maps directly: enPsum is the
    // xta.gemm accumulate flag (= !clear_accum), and psum = dst, so the engine
    // reads the previous C from dst before adding the new product.
    const bool transA = op.getTransposeAAttr().getValue();
    const bool transB = op.getTransposeBAttr().getValue();

    // The engine reads each operand in its blocked channel layout, where the
    // channel is the innermost stored axis: A is (C/64, W, 64) with C = K and
    // W = M (C = M and W = K when transposed), B is (C/64, W, 64) with C = N
    // and W = K (C = K and W = N when transposed), and C is (N/64, M, 64).
    // Row-major storage already matches when the channel extent is exactly one
    // alignment tier. Every other extent is re-laid through channel norm as
    // whole blocks plus, when the extent is not a multiple of the base, one
    // padded remainder block (c0_align != 0).
    //
    // Each operand is normalized independently, so every transpose combination
    // is supported. The scratch holds the operand's aligned layout (channel
    // padded to its tier), not just the stored elements.
    Value srcA = a.address;
    Value srcB = b.address;
    Value dst = d.address;
    Value psum = d.address;
    Value cScratch;
    const bool accumulate = op.getAccumulateAttr().getValue();
    // int8 has no functional transpose path in the NE engine, so a transposed
    // A ([K, M]) or a row-major [K, N] B is materialized directly in the
    // native blocked layout with gather-scatters: whole 128-wide blocks, then
    // the padded remainder block when K is not a multiple of 128. A transpose
    // needs 1-byte blocks, so this is correctness-first; the hardware
    // __Transpose could not be used (K68).
    constexpr int64_t kInt8ChannelBase = 128;
    bool materializeA = int8 && transA;
    bool materializeB = int8 && !transB;
    int64_t aChannel = transA ? m : k;
    int64_t bChannel = transB ? k : n;
    // A staging buffer written in the channel-blocked layout already has the
    // layout the engine reads, so its channel norm is skipped (K84).
    const bool aBlocked = isBlockedLayout(op.getSrcA());
    const bool bBlocked = isBlockedLayout(op.getSrcB());
    const bool normalizeA =
        !materializeA && !aBlocked &&
        tx81::needsChannelNorm(aChannel, channelBase(a.fmt));
    const bool normalizeB =
        !materializeB && !bBlocked &&
        tx81::needsChannelNorm(bChannel, channelBase(b.fmt));
    const bool normalizeC = tx81::needsChannelNorm(n, channelBase(d.fmt));

    // Copy a stored [K, W] row-major operand into the native blocked layout.
    auto materializeNative = [&](Value src, StringRef scratchName,
                                 int64_t width) -> std::optional<Value> {
      auto scratchAttr = op->getAttrOfType<IntegerAttr>(scratchName);
      if (!scratchAttr) {
        op.emitError() << "run xta-spm-allocate before xta-to-tx81 for an int8 "
                          "GEMM native-layout copy";
        return std::nullopt;
      }
      Value scratch = rewriter.create<arith::ConstantOp>(
          loc, rewriter.getI64IntegerAttr(kSpmBase + scratchAttr.getInt()));
      int64_t blocks = k / kInt8ChannelBase;
      // Full blocks: source [K, W] row-major (offset = k*W + w) into the
      // destination (blocks, W, 128) layout. The TDMA nchw2nhwc transform can
      // do this in one instruction for some widths, but it times out in the
      // integrated pipeline (NPU LSU TDMA Timeout), so the byte-granular
      // gather-scatter remains the production path. See
      // tsm_mlir_tx81_dma.md.
      if (blocks > 0) {
        rewriter.create<tx81::GatherScatterOp>(
            loc, src, scratch, i32(1), i32(kInt8ChannelBase * width), i32(1),
            i32(width), i32(blocks), i32(width), i32(kInt8ChannelBase),
            i32(width * kInt8ChannelBase), i32(kInt8ChannelBase), i32(1),
            i32(blocks), i32(width), i32(kInt8ChannelBase));
      }
      // Remainder block: [remainder, W] row-major into (1, W, c0).
      int64_t remainder = k % kInt8ChannelBase;
      if (remainder > 0) {
        int64_t remainderAlign =
            tx81::channelRemainderAlign(k, kInt8ChannelBase);
        Value srcRemainder =
            addOffset(rewriter, loc, src, blocks * kInt8ChannelBase * width);
        Value dstRemainder = addOffset(rewriter, loc, scratch,
                                       blocks * width * kInt8ChannelBase);
        rewriter.create<tx81::GatherScatterOp>(
            loc, srcRemainder, dstRemainder, i32(1), i32(0), i32(1), i32(width),
            i32(1), i32(width), i32(remainder), i32(0), i32(remainderAlign),
            i32(1), i32(1), i32(width), i32(remainder));
      }
      return scratch;
    };

    if (materializeA) {
      auto scratch =
          materializeNative(a.address, "gemm_a_transpose_scratch", m);
      if (!scratch)
        return false;
      srcA = *scratch;
    }
    if (materializeB) {
      auto scratch =
          materializeNative(b.address, "gemm_b_transpose_scratch", n);
      if (!scratch)
        return false;
      srcB = *scratch;
    }

    if (normalizeA) {
      auto scratchAttr = op->getAttrOfType<IntegerAttr>("gemm_a_scratch");
      if (!scratchAttr) {
        op.emitError("run xta-spm-allocate before xta-to-tx81 for a GEMM A "
                     "channel norm");
        return false;
      }
      Value scratch = rewriter.create<arith::ConstantOp>(
          loc, rewriter.getI64IntegerAttr(kSpmBase + scratchAttr.getInt()));
      int64_t bitWidth = formatBytes(a.fmt) * 8;
      // A maps to NHWC (n=1, h=1, w=W, c=C): transposed A is stored [K, M]
      // with channel M, otherwise [M, K] with channel K.
      rewriter.create<tx81::ChannelNormOp>(
          loc, a.address, scratch,
          rewriter.getI64ArrayAttr({1, 1, transA ? k : m, transA ? m : k}),
          i32(tx81::channelRemainderAlign(aChannel, channelBase(a.fmt))),
          rewriter.getI32IntegerAttr(bitWidth));
      srcA = scratch;
    }

    if (normalizeB) {
      auto bScratchAttr = op->getAttrOfType<IntegerAttr>("gemm_b_scratch");
      if (!bScratchAttr) {
        op.emitError("run xta-spm-allocate before xta-to-tx81 for a GEMM B "
                     "channel norm");
        return false;
      }
      Value bScratch = rewriter.create<arith::ConstantOp>(
          loc, rewriter.getI64IntegerAttr(kSpmBase + bScratchAttr.getInt()));
      int64_t bBitWidth = formatBytes(b.fmt) * 8;
      // Transposed B is stored [N, K] with channel K, otherwise [K, N] with
      // channel N.
      rewriter.create<tx81::ChannelNormOp>(
          loc, b.address, bScratch,
          rewriter.getI64ArrayAttr({1, 1, transB ? n : k, transB ? k : n}),
          i32(tx81::channelRemainderAlign(bChannel, channelBase(b.fmt))),
          rewriter.getI32IntegerAttr(bBitWidth));
      srcB = bScratch;
    }

    // A GEMM that is one step of a K-loop chain keeps the blocked accumulator
    // across iterations: only the first step seeds it from the row-major
    // accumulator and only the last step writes it back (K85).
    bool cPrime = true;
    bool cDrain = true;
    if (auto attr = op.getCPrimeAttr())
      cPrime = attr.getValue();
    if (auto attr = op.getCDrainAttr())
      cDrain = attr.getValue();

    if (normalizeC) {
      auto cScratchAttr = op->getAttrOfType<IntegerAttr>("gemm_c_scratch");
      if (!cScratchAttr) {
        op.emitError("run xta-spm-allocate before xta-to-tx81 for a GEMM C "
                     "channel norm");
        return false;
      }
      cScratch = rewriter.create<arith::ConstantOp>(
          loc, rewriter.getI64IntegerAttr(kSpmBase + cScratchAttr.getInt()));
      // Accumulation reads the previous C, but the engine expects it in the
      // blocked layout. Prime the C scratch through the same channel norm
      // before the GEMM. C is always M x N with channel N, independent of the
      // A/B transposes.
      if (accumulate && cPrime) {
        int64_t cBitWidth = formatBytes(d.fmt) * 8;
        rewriter.create<tx81::ChannelNormOp>(
            loc, d.address, cScratch, rewriter.getI64ArrayAttr({1, 1, m, n}),
            i32(tx81::channelRemainderAlign(n, channelBase(d.fmt))),
            rewriter.getI32IntegerAttr(cBitWidth));
      }
      dst = cScratch;
      psum = cScratch;
    }

    // The barrier between the channel norms and the GEMM is inserted by
    // --tx81-insert-barrier (gap-sync), so the norms can be dispatched here.
    // int8 always feeds the engine the native [M, K] / [N, K] layouts, so no
    // transpose flag is set after the materialization above.
    int64_t enTransA = int8 ? 0 : (transA ? 1 : 0);
    int64_t enTransB = int8 ? 0 : (transB ? 0 : 1);
    rewriter.create<tx81::GemmOp>(
        loc, srcA, srcB, dst, psum, rewriter.getI64ArrayAttr({m, k, n}),
        i32(accumulate), i32(enTransA), i32(enTransB), i32(1), i32(1), i32(0),
        i32(0), i32(0), i32(0),
        // f32 inputs run in the engine's TF32 mode (srcFmt = 6).
        i32(a.fmt == 5 ? 6 : a.fmt), i32(d.fmt));

    if (normalizeC && cDrain) {
      // The barriers around the dechannel are inserted by
      // --tx81-insert-barrier (producer-sync before, gap-sync after).
      int64_t cBitWidth = formatBytes(d.fmt) * 8;
      rewriter.create<tx81::DechannelNormOp>(
          loc, cScratch, d.address, rewriter.getI64ArrayAttr({1, 1, m, n}),
          i32(tx81::channelRemainderAlign(n, channelBase(d.fmt))),
          rewriter.getI32IntegerAttr(cBitWidth));
    }

    toErase.push_back(op);
    return true;
  }

  // The CT engine has no integer vector arithmetic. Integer elementwise is
  // lowered as int -> f32 conversion, the same f32 vector op, and f32 -> int.
  void convertToF32(IRRewriter &rewriter, Location loc, Type elementType,
                    Value src, Value dst, int64_t count) {
    Value countValue = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI32IntegerAttr(count));
    if (elementType.isInteger(8)) {
      rewriter.create<tx81::Int8ToFp32Op>(loc, src, dst, countValue,
                                          rewriter.getI32IntegerAttr(0));
      return;
    }
    if (elementType.isF16()) {
      rewriter.create<tx81::Fp16ToFp32Op>(loc, src, dst, countValue);
      return;
    }
    if (elementType.isBF16()) {
      rewriter.create<tx81::Bf16ToFp32Op>(loc, src, dst, countValue);
      return;
    }
    // RND_NEAREST_EVEN is the hardware default for i32 -> f32.
    rewriter.create<tx81::Int32ToFp32Op>(loc, src, dst, countValue,
                                         rewriter.getI32IntegerAttr(0));
  }

  void convertFromF32(IRRewriter &rewriter, Location loc, Type elementType,
                      Value src, Value dst, int64_t count) {
    Value countValue = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI32IntegerAttr(count));
    // Float narrowing rounds to nearest even, matching the TIR cast.
    if (elementType.isF16()) {
      rewriter.create<tx81::Fp32ToFp16Op>(loc, src, dst, countValue,
                                          rewriter.getI32IntegerAttr(0));
      return;
    }
    if (elementType.isBF16()) {
      rewriter.create<tx81::Fp32ToBf16Op>(loc, src, dst, countValue,
                                          rewriter.getI32IntegerAttr(0));
      return;
    }

    // arith.fptosi truncates toward zero (RND_ZERO = 1); quantization asks
    // for round-to-nearest-even (RND_NEAREST_EVEN = 0) instead.
    if (elementType.isInteger(8)) {
      rewriter.create<tx81::Fp32ToInt8Op>(
          loc, src, dst, countValue,
          rewriter.getI32IntegerAttr(int8RoundNearest ? 0 : 1));
      return;
    }
    rewriter.create<tx81::Fp32ToInt32Op>(loc, src, dst, countValue,
                                         rewriter.getI32IntegerAttr(1));
  }

  // The outer-broadcast lowering reads the broadcast buffer from the RISC-V
  // CPU. A cache line the CPU read before an engine rewrote the same SPM
  // range stays stale, so invalidate the range before the scalar loads
  // (K78). The tx81 op carries the range so InsertBarrier can order the
  // engine drain precisely.
  void emitSpmInvalidate(IRRewriter &rewriter, Location loc, Value address,
                         int64_t bytes) {
    Value byteCount = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI32IntegerAttr(bytes));
    rewriter.create<tx81::SpmInvalidateOp>(loc, address, byteCount);
  }

  // Load one broadcast element from SPM on the RISC-V CPU, widened to the
  // f32-bit-pattern form consumed by the vector-scalar instructions.
  Value loadScalar(IRRewriter &rewriter, Location loc, Value address,
                   int64_t elementBytes) {
    auto ptrType = LLVM::LLVMPointerType::get(&getContext());
    auto i32Type = rewriter.getI32Type();
    Value ptr = rewriter.create<LLVM::IntToPtrOp>(loc, ptrType, address);
    if (elementBytes == 1) {
      Value loaded =
          rewriter.create<LLVM::LoadOp>(loc, rewriter.getI8Type(), ptr);
      return rewriter.create<arith::ExtUIOp>(loc, i32Type, loaded);
    }
    if (elementBytes == 2) {
      Value loaded =
          rewriter.create<LLVM::LoadOp>(loc, rewriter.getI16Type(), ptr);
      return rewriter.create<arith::ExtUIOp>(loc, i32Type, loaded);
    }
    return rewriter.create<LLVM::LoadOp>(loc, i32Type, ptr);
  }

  // Emit the binary op for a broadcast operand that occupies `axes` of the
  // output (K71). Split the output on its first axis until the operand is the
  // full sub-block, its trailing suffix, its leading prefix, or a scalar, then
  // emit contiguous VV/VS runs. A non-contiguous gap therefore never needs a
  // general broadcast instruction or a full-shape temporary.
  void emitAxesBroadcast(IRRewriter &rewriter, Location loc,
                         xta::ElementwiseKind kind, int64_t fmt, Value fullAddr,
                         Value bcastAddr, Value dstAddr,
                         ArrayRef<int64_t> outShape, ArrayRef<int64_t> axes,
                         int64_t elementBytes) {
    int64_t rank = outShape.size();
    int64_t subElems = product(outShape);
    if (axes.empty()) {
      Value scalar = loadScalar(rewriter, loc, bcastAddr, elementBytes);
      emitVS(rewriter, loc, kind, fmt, fullAddr, scalar, dstAddr, subElems);
      return;
    }
    int64_t count = axes.size();
    if (count == rank && axes.front() == 0 && axes.back() == rank - 1) {
      emitVV(rewriter, loc, kind, fmt, fullAddr, bcastAddr, dstAddr, subElems);
      return;
    }
    if (axes.front() == rank - count) {
      int64_t inner = product(outShape.take_back(count));
      int64_t leading = subElems / inner;
      int64_t rowBytes = inner * elementBytes;
      for (int64_t i = 0; i < leading; ++i)
        emitVV(rewriter, loc, kind, fmt,
               addOffset(rewriter, loc, fullAddr, i * rowBytes), bcastAddr,
               addOffset(rewriter, loc, dstAddr, i * rowBytes), inner);
      return;
    }
    if (axes.front() == 0 && axes.back() == count - 1) {
      int64_t leading = product(outShape.take_front(count));
      int64_t trailing = subElems / leading;
      int64_t rowBytes = trailing * elementBytes;
      for (int64_t i = 0; i < leading; ++i) {
        Value scalar =
            loadScalar(rewriter, loc,
                       addOffset(rewriter, loc, bcastAddr, i * elementBytes),
                       elementBytes);
        emitVS(rewriter, loc, kind, fmt,
               addOffset(rewriter, loc, fullAddr, i * rowBytes), scalar,
               addOffset(rewriter, loc, dstAddr, i * rowBytes), trailing);
      }
      return;
    }
    // Split the first output axis: a leading gap repeats the operand, a
    // leading operand axis consumes one operand row.
    int64_t sliceBytes = product(outShape.drop_front(1)) * elementBytes;
    bool consumesAxis = axes.front() == 0;
    SmallVector<int64_t, 4> subAxes;
    for (int64_t axis : axes)
      if (axis > 0)
        subAxes.push_back(axis - 1);
    int64_t srcSliceBytes = 0;
    if (consumesAxis) {
      int64_t srcElems = 1;
      for (size_t i = 1; i < axes.size(); ++i)
        srcElems *= outShape[axes[i]];
      srcSliceBytes = srcElems * elementBytes;
    }
    for (int64_t i = 0; i < outShape[0]; ++i) {
      emitAxesBroadcast(
          rewriter, loc, kind, fmt,
          addOffset(rewriter, loc, fullAddr, i * sliceBytes),
          consumesAxis ? addOffset(rewriter, loc, bcastAddr, i * srcSliceBytes)
                       : bcastAddr,
          addOffset(rewriter, loc, dstAddr, i * sliceBytes),
          outShape.drop_front(1), subAxes, elementBytes);
    }
  }

  // Validate an axes broadcast and return its output-axis map, or nullopt
  // after emitting an error.
  std::optional<SmallVector<int64_t, 4>>
  axesBroadcastAxes(xta::ElementwiseOp op, ArrayRef<int64_t> outShape,
                    ArrayRef<int64_t> bcastShape) {
    auto axesAttr = op.getAxes();
    if (!axesAttr || axesAttr->empty()) {
      op.emitError("axes broadcast requires a non-empty axes attribute");
      return std::nullopt;
    }
    SmallVector<int64_t, 4> axes(*axesAttr);
    if (axes.size() != bcastShape.size()) {
      op.emitError("axes broadcast operand rank must match the axes count");
      return std::nullopt;
    }
    for (size_t i = 0; i < axes.size(); ++i) {
      if (axes[i] < 0 || axes[i] >= static_cast<int64_t>(outShape.size()) ||
          (i > 0 && axes[i] <= axes[i - 1])) {
        op.emitError(
            "axes broadcast axes must be strictly increasing and in range");
        return std::nullopt;
      }
      if (outShape[axes[i]] != bcastShape[i]) {
        op.emitError("axes broadcast operand shape must match the axes");
        return std::nullopt;
      }
    }
    return axes;
  }

  bool lowerIntegerElementwise(xta::ElementwiseOp op, IRRewriter &rewriter,
                               DenseMap<Value, BufferInfo> &buffers,
                               SmallVectorImpl<Operation *> &toErase) {
    auto loc = op.getLoc();
    rewriter.setInsertionPoint(op);
    auto outIt = buffers.find(op.getOutput());
    if (outIt == buffers.end()) {
      op.emitError("T2 elementwise output must be a xta.alloc result");
      return false;
    }
    const BufferInfo &dst = outIt->second;
    if (dst.space != xta::MemorySpace::Shared) {
      op.emitError("T2 elementwise requires SPM buffers");
      return false;
    }
    auto outType = cast<MemRefType>(op.getOutput().getType());
    Type elementType = outType.getElementType();
    int64_t elementBytes = formatBytes(dst.fmt);
    if (elementBytes <= 0) {
      op.emitError("unsupported element format");
      return false;
    }
    auto outShape = outType.getShape();
    auto kind = op.getOp();
    auto broadcast = op.getBroadcast().value_or(xta::BroadcastKind::None);
    auto inputs = op.getInputs();

    // f32 division loses low bits for integers above 2^24 and the CT engine
    // rounds the reciprocal low (7 / 7 can become 0). The reference backend
    // adds a remainder correction; that exact path is not implemented here.
    if (kind == xta::ElementwiseKind::Div) {
      op.emitError("integer division is not supported by the f32 CT path; an "
                   "exact integer path is not implemented");
      return false;
    }

    auto scratchAttr = op->getAttrOfType<DenseI64ArrayAttr>("f32_scratch");
    if (!scratchAttr || scratchAttr.size() != inputs.size() + 1) {
      op.emitError("run xta-spm-allocate before xta-to-tx81 for integer "
                   "elementwise");
      return false;
    }
    unsigned outScratch = inputs.size();
    auto scratchAddress = [&](unsigned index) {
      return rewriter.create<arith::ConstantOp>(
          loc, rewriter.getI64IntegerAttr(kSpmBase + scratchAttr[index]));
    };
    // Convert every integer input into its reserved f32 shadow; f32 inputs
    // (the requantized epilogue's scale/bias operands) are consumed directly.
    SmallVector<Value, 2> inputAddresses;
    for (unsigned i = 0; i < inputs.size(); ++i) {
      auto inIt = buffers.find(inputs[i]);
      if (inIt == buffers.end() ||
          inIt->second.space != xta::MemorySpace::Shared) {
        op.emitError("integer elementwise inputs must be SPM buffers");
        return false;
      }
      Type inputElement =
          cast<MemRefType>(inputs[i].getType()).getElementType();
      if (inputElement.isInteger(8) || inputElement.isInteger(32)) {
        if (scratchAttr[i] < 0) {
          op.emitError("run xta-spm-allocate before xta-to-tx81 for integer "
                       "elementwise");
          return false;
        }
        Value shadow = scratchAddress(i);
        convertToF32(rewriter, loc, inputElement, inIt->second.address, shadow,
                     inIt->second.count);
        inputAddresses.push_back(shadow);
      } else {
        inputAddresses.push_back(inIt->second.address);
      }
    }
    Value outScratchAddress = scratchAddress(outScratch);

    if (broadcast == xta::BroadcastKind::Scalar) {
      if (inputs.size() != 1) {
        op.emitError("scalar broadcast requires one input buffer");
        return false;
      }
      auto value = op.getValue();
      if (!value) {
        op.emitError("integer scalar broadcast requires a value");
        return false;
      }
      // The scalar is a compile-time constant; encode it as the f32 bit
      // pattern consumed by the vector-scalar form. The builder types the
      // attribute with the output element type, so an integer output yields an
      // IntegerAttr even though the vector op runs in f32.
      int64_t bits = -1;
      if (auto intAttr = dyn_cast<IntegerAttr>(*value)) {
        bits =
            static_cast<int64_t>(APFloat(static_cast<float>(intAttr.getInt()))
                                     .bitcastToAPInt()
                                     .getZExtValue());
      } else if (auto floatAttr = dyn_cast<FloatAttr>(*value)) {
        bits =
            static_cast<int64_t>(APFloat(floatAttr.getValue().convertToFloat())
                                     .bitcastToAPInt()
                                     .getZExtValue());
      }
      if (bits < 0) {
        op.emitError("integer elementwise scalar must be a float or integer");
        return false;
      }
      Value scalar = rewriter.create<arith::ConstantOp>(
          loc, rewriter.getI32IntegerAttr(bits));
      emitVS(rewriter, loc, kind, /*fmt=*/5, inputAddresses[0], scalar,
             outScratchAddress, dst.count);
      convertFromF32(rewriter, loc, elementType, outScratchAddress, dst.address,
                     dst.count);
      toErase.push_back(op);
      return true;
    }

    if (inputs.size() != 2) {
      op.emitError("elementwise requires two input buffers");
      return false;
    }
    auto inputType0 = cast<MemRefType>(inputs[0].getType());
    auto inputType1 = cast<MemRefType>(inputs[1].getType());
    bool full0 = inputType0.getShape().equals(outShape);
    bool full1 = inputType1.getShape().equals(outShape);
    unsigned fullIndex = 0;
    unsigned bcastIndex = 1;
    if (broadcast == xta::BroadcastKind::None) {
      if (!full0 || !full1) {
        op.emitError("no-broadcast elementwise requires two full buffers");
        return false;
      }
    } else {
      if (full0 == full1) {
        op.emitError("elementwise requires exactly one full-shape input");
        return false;
      }
      fullIndex = full0 ? 0 : 1;
      bcastIndex = 1 - fullIndex;
    }

    if (broadcast == xta::BroadcastKind::None) {
      emitVV(rewriter, loc, kind, /*fmt=*/5, inputAddresses[0],
             inputAddresses[1], outScratchAddress, dst.count);
      convertFromF32(rewriter, loc, elementType, outScratchAddress, dst.address,
                     dst.count);
      toErase.push_back(op);
      return true;
    }

    int64_t outRank = outType.getRank();
    auto bcastType = cast<MemRefType>(inputs[bcastIndex].getType());
    int64_t bcastRank = bcastType.getRank();
    if (bcastRank == 0 || bcastRank >= outRank) {
      op.emitError("broadcast input must have a lower non-zero rank");
      return false;
    }
    auto bcastShape = bcastType.getShape();
    if (broadcast == xta::BroadcastKind::Inner) {
      if (!outShape.drop_front(outRank - bcastRank).equals(bcastShape)) {
        op.emitError("inner broadcast shape must be the output shape suffix");
        return false;
      }
      int64_t leading = product(outShape.take_front(outRank - bcastRank));
      int64_t inner = product(bcastShape);
      int64_t rowBytes = inner * 4;
      for (int64_t i = 0; i < leading; ++i) {
        emitVV(
            rewriter, loc, kind, /*fmt=*/5,
            addOffset(rewriter, loc, inputAddresses[fullIndex], i * rowBytes),
            inputAddresses[bcastIndex],
            addOffset(rewriter, loc, outScratchAddress, i * rowBytes), inner);
      }
      convertFromF32(rewriter, loc, elementType, outScratchAddress, dst.address,
                     dst.count);
      toErase.push_back(op);
      return true;
    }
    if (broadcast == xta::BroadcastKind::Outer) {
      if (!outShape.take_front(bcastRank).equals(bcastShape)) {
        op.emitError("outer broadcast shape must be the output shape prefix");
        return false;
      }
      int64_t leading = product(bcastShape);
      int64_t trailing = product(outShape.drop_front(bcastRank));
      int64_t rowBytes = trailing * 4;
      emitSpmInvalidate(rewriter, loc, inputAddresses[bcastIndex],
                        product(bcastShape) * 4);
      for (int64_t i = 0; i < leading; ++i) {
        Value scalar = loadScalar(
            rewriter, loc,
            addOffset(rewriter, loc, inputAddresses[bcastIndex], i * 4), 4);
        emitVS(
            rewriter, loc, kind, /*fmt=*/5,
            addOffset(rewriter, loc, inputAddresses[fullIndex], i * rowBytes),
            scalar, addOffset(rewriter, loc, outScratchAddress, i * rowBytes),
            trailing);
      }
      convertFromF32(rewriter, loc, elementType, outScratchAddress, dst.address,
                     dst.count);
      toErase.push_back(op);
      return true;
    }
    if (broadcast == xta::BroadcastKind::Axes) {
      auto axes = axesBroadcastAxes(op, outShape, bcastShape);
      if (!axes)
        return false;
      emitSpmInvalidate(rewriter, loc, inputAddresses[bcastIndex],
                        product(bcastShape) * 4);
      emitAxesBroadcast(rewriter, loc, kind, /*fmt=*/5,
                        inputAddresses[fullIndex], inputAddresses[bcastIndex],
                        outScratchAddress, outShape, *axes,
                        /*elementBytes=*/4);
      convertFromF32(rewriter, loc, elementType, outScratchAddress, dst.address,
                     dst.count);
      toErase.push_back(op);
      return true;
    }
    op.emitError("unsupported elementwise broadcast kind");
    return false;
  }

  bool lowerElementwise(xta::ElementwiseOp op, IRRewriter &rewriter,
                        DenseMap<Value, BufferInfo> &buffers,
                        SmallVectorImpl<Operation *> &toErase) {
    auto loc = op.getLoc();
    rewriter.setInsertionPoint(op);
    auto outIt = buffers.find(op.getOutput());
    if (outIt == buffers.end()) {
      op.emitError("T2 elementwise output must be a xta.alloc result");
      return false;
    }
    const BufferInfo &dst = outIt->second;
    if (dst.space != xta::MemorySpace::Shared) {
      op.emitError("T2 elementwise requires SPM buffers");
      return false;
    }
    auto outType = cast<MemRefType>(op.getOutput().getType());
    auto outShape = outType.getShape();
    auto elementType = outType.getElementType();
    if (!elementType.isF16() && !elementType.isBF16() && !elementType.isF32()) {
      if (elementType.isInteger(8) || elementType.isInteger(32))
        return lowerIntegerElementwise(op, rewriter, buffers, toErase);
      op.emitError("T2 elementwise does not support this element type");
      return false;
    }
    auto kind = op.getOp();
    auto broadcast = op.getBroadcast().value_or(xta::BroadcastKind::None);
    auto inputs = op.getInputs();

    // Integer inputs (an int32 accumulator dequantized to f32) and narrow
    // float inputs to an f32 output are converted into their reserved f32
    // shadows before the vector op.
    auto scratchAttr = op->getAttrOfType<DenseI64ArrayAttr>("f32_scratch");
    SmallVector<Value, 2> inputAddresses;
    SmallVector<int64_t, 2> inputFormats;
    for (unsigned i = 0; i < inputs.size(); ++i) {
      auto inIt = buffers.find(inputs[i]);
      if (inIt == buffers.end() ||
          inIt->second.space != xta::MemorySpace::Shared) {
        op.emitError("elementwise inputs must be SPM buffers");
        return false;
      }
      Type inputElement =
          cast<MemRefType>(inputs[i].getType()).getElementType();
      if (inputElement.isInteger(8) || inputElement.isInteger(32)) {
        if (!scratchAttr || scratchAttr.size() != inputs.size() + 1 ||
            scratchAttr[i] < 0) {
          op.emitError("run xta-spm-allocate before xta-to-tx81 for an integer "
                       "input conversion");
          return false;
        }
        Value shadow = rewriter.create<arith::ConstantOp>(
            loc, rewriter.getI64IntegerAttr(kSpmBase + scratchAttr[i]));
        convertToF32(rewriter, loc, inputElement, inIt->second.address, shadow,
                     inIt->second.count);
        inputAddresses.push_back(shadow);
        inputFormats.push_back(5);
      } else if (elementType.isF32() &&
                 (inputElement.isF16() || inputElement.isBF16())) {
        if (!scratchAttr || scratchAttr.size() != inputs.size() + 1 ||
            scratchAttr[i] < 0) {
          op.emitError("run xta-spm-allocate before xta-to-tx81 for a narrow "
                       "float input conversion");
          return false;
        }
        Value shadow = rewriter.create<arith::ConstantOp>(
            loc, rewriter.getI64IntegerAttr(kSpmBase + scratchAttr[i]));
        convertToF32(rewriter, loc, inputElement, inIt->second.address, shadow,
                     inIt->second.count);
        inputAddresses.push_back(shadow);
        inputFormats.push_back(5);
      } else {
        inputAddresses.push_back(inIt->second.address);
        inputFormats.push_back(inIt->second.fmt);
      }
    }

    // A plain narrowing cast of one f32 input converts directly. Computing it
    // through an f32 result shadow would reserve a full-size temp the epilogue
    // does not need (and the allocator now skips too).
    if (tx81::isPureNarrowCast(op)) {
      convertFromF32(rewriter, loc, elementType, inputAddresses[0], dst.address,
                     dst.count);
      toErase.push_back(op);
      return true;
    }

    // The CT vector ops run in a single format. f32 inputs with an f16/bf16
    // output compute in f32 and narrow the result at the end; an f32 output
    // always computes in f32.
    int64_t computeFmt = dst.fmt;
    Value resultAddress = dst.address;
    bool convertResult = false;
    bool hasF32Input = false;
    bool hasNarrowInput = false;
    for (int64_t format : inputFormats) {
      hasF32Input |= format == 5;
      hasNarrowInput |= (format == 2 || format == 3);
    }
    if (elementType.isF32()) {
      computeFmt = 5;
    } else if (hasF32Input) {
      if (hasNarrowInput) {
        op.emitError("mixed f16/bf16 and f32 inputs are not supported");
        return false;
      }
      if (!scratchAttr || scratchAttr.size() != inputs.size() + 1 ||
          scratchAttr[inputs.size()] < 0) {
        op.emitError("run xta-spm-allocate before xta-to-tx81 for a narrow "
                     "float conversion");
        return false;
      }
      computeFmt = 5;
      convertResult = true;
      resultAddress = rewriter.create<arith::ConstantOp>(
          loc,
          rewriter.getI64IntegerAttr(kSpmBase + scratchAttr[inputs.size()]));
    }
    auto finish = [&]() {
      if (convertResult)
        convertFromF32(rewriter, loc, elementType, resultAddress, dst.address,
                       dst.count);
      toErase.push_back(op);
    };

    if (broadcast == xta::BroadcastKind::Scalar) {
      if (inputs.size() != 1) {
        op.emitError("scalar broadcast requires one input buffer");
        return false;
      }
      auto inIt = buffers.find(inputs[0]);
      if (inIt == buffers.end() ||
          inIt->second.space != xta::MemorySpace::Shared) {
        op.emitError("scalar broadcast input must be an SPM buffer");
        return false;
      }
      auto value = op.getValue();
      if (!value) {
        op.emitError("scalar broadcast requires a value");
        return false;
      }
      // The builder types the attribute with the output element type; an f32
      // compute format consumes the f32 bit pattern.
      int64_t bits = -1;
      if (auto floatAttr = dyn_cast<FloatAttr>(*value)) {
        bits = computeFmt == 5
                   ? static_cast<int64_t>(
                         APFloat(floatAttr.getValue().convertToFloat())
                             .bitcastToAPInt()
                             .getZExtValue())
                   : constantBits(*value);
      } else if (auto intAttr = dyn_cast<IntegerAttr>(*value)) {
        bits = computeFmt == 5
                   ? static_cast<int64_t>(
                         APFloat(static_cast<float>(intAttr.getInt()))
                             .bitcastToAPInt()
                             .getZExtValue())
                   : intAttr.getInt();
      }
      if (bits < 0) {
        op.emitError("scalar broadcast value must be a float or integer");
        return false;
      }
      Value scalar = rewriter.create<arith::ConstantOp>(
          loc, rewriter.getI32IntegerAttr(bits));
      emitVS(rewriter, loc, kind, computeFmt, inputAddresses[0], scalar,
             resultAddress, dst.count);
      finish();
      return true;
    }

    if (inputs.size() != 2) {
      op.emitError("elementwise requires two input buffers");
      return false;
    }
    auto inputType0 = cast<MemRefType>(inputs[0].getType());
    auto inputType1 = cast<MemRefType>(inputs[1].getType());
    if (broadcast == xta::BroadcastKind::None) {
      if (!inputType0.getShape().equals(outShape) ||
          !inputType1.getShape().equals(outShape)) {
        op.emitError("no-broadcast elementwise requires two full buffers");
        return false;
      }
      if (inputFormats[0] != computeFmt || inputFormats[1] != computeFmt) {
        op.emitError("elementwise operands must share one data format");
        return false;
      }
      emitVV(rewriter, loc, kind, computeFmt, inputAddresses[0],
             inputAddresses[1], resultAddress, dst.count);
      finish();
      return true;
    }
    bool full0 = inputType0.getShape().equals(outShape);
    bool full1 = inputType1.getShape().equals(outShape);
    if (full0 == full1) {
      op.emitError("elementwise requires exactly one full-shape input");
      return false;
    }
    unsigned fullIndex = full0 ? 0 : 1;
    unsigned bcastIndex = 1 - fullIndex;
    Value bcastValue = inputs[bcastIndex];
    auto bcastType = cast<MemRefType>(bcastValue.getType());
    auto bcastShape = bcastType.getShape();
    if (inputFormats[fullIndex] != computeFmt ||
        inputFormats[bcastIndex] != computeFmt) {
      op.emitError("elementwise operands must share one data format");
      return false;
    }

    int64_t outRank = outType.getRank();
    int64_t bcastRank = bcastType.getRank();
    if (bcastRank == 0 || bcastRank >= outRank) {
      op.emitError("broadcast input must have a lower non-zero rank");
      return false;
    }
    int64_t elementBytes = formatBytes(computeFmt);
    if (elementBytes <= 0) {
      op.emitError("unsupported element format");
      return false;
    }

    if (broadcast == xta::BroadcastKind::Inner) {
      if (!outShape.drop_front(outRank - bcastRank).equals(bcastShape)) {
        op.emitError("inner broadcast shape must be the output shape suffix");
        return false;
      }
      int64_t leading = product(outShape.take_front(outRank - bcastRank));
      int64_t inner = product(bcastShape);
      int64_t rowBytes = inner * elementBytes;
      for (int64_t i = 0; i < leading; ++i) {
        emitVV(
            rewriter, loc, kind, computeFmt,
            addOffset(rewriter, loc, inputAddresses[fullIndex], i * rowBytes),
            inputAddresses[bcastIndex],
            addOffset(rewriter, loc, resultAddress, i * rowBytes), inner);
      }
      finish();
      return true;
    }

    if (broadcast == xta::BroadcastKind::Outer) {
      if (!outShape.take_front(bcastRank).equals(bcastShape)) {
        op.emitError("outer broadcast shape must be the output shape prefix");
        return false;
      }
      int64_t leading = product(bcastShape);
      int64_t trailing = product(outShape.drop_front(bcastRank));
      int64_t rowBytes = trailing * elementBytes;
      emitSpmInvalidate(rewriter, loc, inputAddresses[bcastIndex],
                        product(bcastShape) * elementBytes);
      for (int64_t i = 0; i < leading; ++i) {
        Value scalar =
            loadScalar(rewriter, loc,
                       addOffset(rewriter, loc, inputAddresses[bcastIndex],
                                 i * elementBytes),
                       elementBytes);
        emitVS(
            rewriter, loc, kind, computeFmt,
            addOffset(rewriter, loc, inputAddresses[fullIndex], i * rowBytes),
            scalar, addOffset(rewriter, loc, resultAddress, i * rowBytes),
            trailing);
      }
      finish();
      return true;
    }

    if (broadcast == xta::BroadcastKind::Axes) {
      auto axes = axesBroadcastAxes(op, outShape, bcastShape);
      if (!axes)
        return false;
      emitSpmInvalidate(rewriter, loc, inputAddresses[bcastIndex],
                        product(bcastShape) * elementBytes);
      emitAxesBroadcast(rewriter, loc, kind, computeFmt,
                        inputAddresses[fullIndex], inputAddresses[bcastIndex],
                        resultAddress, outShape, *axes, elementBytes);
      finish();
      return true;
    }

    op.emitError("unsupported elementwise broadcast kind");
    return false;
  }
};

} // namespace

namespace mlir::tx81 {

std::unique_ptr<Pass> createXtaToTx81Pass() {
  return std::make_unique<XtaToTx81Pass>();
}

void registerXtaToTx81Passes() { PassRegistration<XtaToTx81Pass>(); }

} // namespace mlir::tx81
