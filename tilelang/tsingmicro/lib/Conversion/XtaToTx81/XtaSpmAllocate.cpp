// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- XtaSpmAllocate.cpp - Minimal SPM bump allocator ----*- C++ -*-===//
//
// T1.5 allocator v0. It assigns sequential offsets to xta.alloc
// operations, checks the SPM capacity, and stores the offset in the
// allocation.offset attribute consumed by xta-to-tx81.
//
//===----------------------------------------------------------------------===//

#include "tx81/Conversion/XtaToTx81/XtaToTx81.h"

#include "tx81/Analysis/SpmAccess.h"
#include "tx81/Conversion/XtaToTx81/BlockedLayout.h"
#include "tx81/Conversion/XtaToTx81/ElementwiseCast.h"
#include "tx81/Conversion/XtaToTx81/GemmChannelLayout.h"

#include "XtaDialect.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <string>

using namespace mlir;
using namespace mlir::tx81::spm;

namespace {

// The NE consumes its operands as 2048-bit SPM bank words, so every pointer
// it reads or writes (A, B, C/psum) and every channel-norm scratch must start
// on a 256-byte boundary. See
// docs/compiler_internals/tsm_mlir_tx81_gemm_constraints.md section 3.1.
constexpr int64_t kGemmAlignmentBytes = 256;

int64_t elementBytes(Type type) {
  if (auto intType = dyn_cast<IntegerType>(type))
    return intType.getWidth() / 8;
  if (auto floatType = dyn_cast<FloatType>(type))
    return floatType.getWidth() / 8;
  return 0;
}

/// Whether a buffer is declared in the engine's channel-blocked layout.
bool isBlockedBuffer(Value buffer) { return tx81::isBlockedLayout(buffer); }

int64_t alignTo(int64_t value, int64_t alignment) {
  if (alignment <= 0)
    return value;
  return ((value + alignment - 1) / alignment) * alignment;
}

int64_t channelBase(Type type) {
  return tx81::channelAlignBase(elementBytes(type));
}

bool isIntegerStorage(Type type) {
  return type.isInteger(8) || type.isInteger(32);
}

bool isNarrowFloat(Type type) { return type.isF16() || type.isBF16(); }

// An f16/bf16 output with an f32 input computes in f32 and needs an f32
// shadow for the result before the narrowing conversion.
bool needsNarrowFloatResultShadow(xta::ElementwiseOp op) {
  auto outputType = dyn_cast<MemRefType>(op.getOutput().getType());
  if (!outputType || !isNarrowFloat(outputType.getElementType()))
    return false;
  for (Value input : op.getInputs()) {
    auto inputType = dyn_cast<MemRefType>(input.getType());
    if (inputType && inputType.getElementType().isF32())
      return true;
  }
  return false;
}

// An f32 output fed by an f16/bf16 input computes in f32 and needs an f32
// shadow for the widened input.
bool needsNarrowFloatInputShadow(xta::ElementwiseOp op) {
  auto outputType = dyn_cast<MemRefType>(op.getOutput().getType());
  if (!outputType || !outputType.getElementType().isF32())
    return false;
  for (Value input : op.getInputs()) {
    auto inputType = dyn_cast<MemRefType>(input.getType());
    if (inputType && isNarrowFloat(inputType.getElementType()))
      return true;
  }
  return false;
}

// The CT engine has no integer vector arithmetic, so every integer operand
// (input or output) of a tile elementwise op needs an f32 shadow. Mixed ops
// such as an int32 accumulator dequantized to f32 therefore need the shadow
// for the integer inputs only; a narrow float output fed by f32 arithmetic
// needs one for the result, and an f32 output fed by a narrow input needs one
// for the widened input.
bool needsF32Scratch(xta::ElementwiseOp op) {
  auto outputType = dyn_cast<MemRefType>(op.getOutput().getType());
  if (!outputType)
    return false;
  if (isIntegerStorage(outputType.getElementType()))
    return true;
  if (needsNarrowFloatResultShadow(op) || needsNarrowFloatInputShadow(op))
    return true;
  for (Value input : op.getInputs()) {
    auto inputType = dyn_cast<MemRefType>(input.getType());
    if (inputType && isIntegerStorage(inputType.getElementType()))
      return true;
  }
  return false;
}

// Return the SPM offset assigned to a whole-buffer value, or -1 when the value
// is not an xta.alloc with an allocation.offset.
int64_t lookupAllocationOffset(Value value) {
  auto alloc = dyn_cast_or_null<xta::AllocOp>(value.getDefiningOp());
  if (!alloc)
    return -1;
  auto attr = alloc->getAttrOfType<IntegerAttr>("allocation.offset");
  return attr ? attr.getInt() : -1;
}

class XtaSpmAllocatePass
    : public PassWrapper<XtaSpmAllocatePass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(XtaSpmAllocatePass)

  XtaSpmAllocatePass() = default;
  XtaSpmAllocatePass(const XtaSpmAllocatePass &other) : PassWrapper(other) {}

  Option<std::string> prepacked{
      *this, "prepacked",
      llvm::cl::desc("Comma-separated indices of kernel parameters already "
                     "stored in the engine's channel-blocked layout"),
      llvm::cl::init("")};

  StringRef getArgument() const final { return "xta-spm-allocate"; }
  StringRef getDescription() const final {
    return "Assign sequential SPM/DDR offsets to xta.alloc operations";
  }

private:
  // The NE reads and writes 256-byte SPM bank words. Emit an error and return
  // false when an operand is not a whole allocation or is not bank-word
  // aligned, so a misalignment can never be silent.
  bool checkGemmOperandAlignment(xta::GemmOp op, StringRef operand,
                                 Value buffer) {
    int64_t offset = lookupAllocationOffset(buffer);
    if (offset < 0) {
      op.emitError() << "gemm " << operand
                     << " must be a whole SPM allocation to check 256-byte "
                        "alignment";
      return false;
    }
    if (offset % kGemmAlignmentBytes != 0) {
      op.emitError() << "gemm " << operand << " offset " << offset
                     << " must be " << kGemmAlignmentBytes
                     << "-byte aligned (SPM bank word)";
      return false;
    }
    return true;
  }

public:
  void runOnOperation() override {
    bool failed = false;
    for (auto func : getOperation().getOps<func::FuncOp>()) {
      SmallVector<int64_t, 2> prepackedIndices;
      {
        std::string text = prepacked;
        size_t begin = 0;
        while (begin < text.size()) {
          size_t comma = text.find(',', begin);
          std::string part =
              text.substr(begin, comma == std::string::npos ? std::string::npos
                                                            : comma - begin);
          if (!part.empty())
            prepackedIndices.push_back(std::stoll(part));
          if (comma == std::string::npos)
            break;
          begin = comma + 1;
        }
      }
      // The frontend (or TSM_PREPACKED_PARAMS) names the parameters that
      // already hold the engine's blocked layout. Stamp the annotation so
      // every later stage uses the same predicate.
      for (int64_t index : prepackedIndices) {
        if (index < 0 ||
            index >= static_cast<int64_t>(func.getNumArguments())) {
          func.emitError() << "prepacked index " << index << " is out of range";
          failed = true;
          continue;
        }
        auto type = dyn_cast<MemRefType>(func.getArgument(index).getType());
        if (!type || type.getRank() != 2) {
          func.emitError() << "a pre-packed parameter must be a 2-D memref";
          failed = true;
          continue;
        }
        func.setArgAttr(index, "xta.layout",
                        xta::LayoutAttr::get(
                            &getContext(),
                            StringAttr::get(&getContext(), "channel_blocked")));
      }
      // The frontend keeps fragment shadows for tile ops that the TX81 emitter
      // lowers directly (for example the a_frag/r_frag pair behind one
      // xta.reduce). Those buffers are Pure and unreferenced; allocating them
      // would reserve SPM no op can touch and would show up as placement slack.
      SmallVector<xta::AllocOp, 8> deadAllocs;
      func.walk([&](xta::AllocOp alloc) {
        if (alloc.getResult().use_empty())
          deadAllocs.push_back(alloc);
      });
      for (xta::AllocOp alloc : deadAllocs)
        alloc.erase();

      // Buffer liveness over the xta op order: a shared buffer becomes live at
      // its first use and is free after its last syntactic use. The alloc ops
      // are emitted ahead of the body, so the alloc position is only a
      // fallback for unused buffers. Aliasing between a freed buffer and its
      // next owner is ordered by the barrier pass (gap-alias-sync / gap-sync);
      // cross-engine SPM hazards are covered by NCC (R1 in the barrier design).
      DenseMap<Value, int64_t> allocPos;
      DenseMap<Value, int64_t> firstUse;
      DenseMap<Value, int64_t> lastUse;
      DenseMap<Operation *, int64_t> opIndexMap;
      int64_t opIndex = 0;
      func.walk([&](Operation *op) {
        int64_t index = opIndex++;
        opIndexMap[op] = index;
        if (auto alloc = dyn_cast<xta::AllocOp>(op)) {
          allocPos[alloc.getResult()] = index;
          return;
        }
        for (Value operand : op->getOperands()) {
          if (!firstUse.count(operand))
            firstUse[operand] = index;
          lastUse[operand] = index;
        }
      });

      // A run-time loop's back edge carries every buffer it touches: a buffer
      // written near the end of the body is read again at the start of the
      // next iteration, which the flat op order does not see. Treat every
      // buffer used inside a loop as live for the whole loop region, so the
      // allocator cannot hand its range to a buffer with a disjoint flat
      // interval.
      auto extendOverLoop = [&](Operation *loopOp, Region &body) {
        int64_t start = opIndexMap.lookup(loopOp);
        int64_t end = start;
        SmallVector<Value, 8> inner;
        body.walk([&](Operation *op) {
          auto found = opIndexMap.find(op);
          if (found != opIndexMap.end() && found->second > end)
            end = found->second;
          for (Value operand : op->getOperands()) {
            if (firstUse.count(operand) &&
                llvm::none_of(inner,
                              [&](Value seen) { return seen == operand; }))
              inner.push_back(operand);
          }
        });
        for (Value buffer : inner) {
          firstUse[buffer] = std::min(firstUse[buffer], start);
          lastUse[buffer] = std::max(lastUse[buffer], end);
        }
      };
      // The allocator runs before xta-to-tx81, so a run-time loop is still an
      // `xta.loop` here; handle scf.for as well in case the pass order shifts.
      func.walk([&](xta::LoopOp loop) {
        extendOverLoop(loop.getOperation(), loop.getBody());
      });
      func.walk([&](scf::ForOp loop) {
        extendOverLoop(loop.getOperation(), loop.getRegion());
      });

      struct SharedBlock {
        int64_t offset;
        int64_t capacity;
        int64_t freeAfter;
      };
      SmallVector<SharedBlock, 16> sharedBlocks;
      int64_t spmOffset = 0;
      int64_t ddrOffset = 0;
      func.walk([&](xta::AllocOp alloc) {
        auto memrefType = dyn_cast<MemRefType>(alloc.getResult().getType());
        if (!memrefType || !memrefType.hasStaticShape()) {
          alloc.emitError("T1 SPM allocation requires static memref shapes");
          failed = true;
          return;
        }
        int64_t bytes = memrefType.getNumElements() *
                        elementBytes(memrefType.getElementType());
        if (bytes <= 0) {
          alloc.emitError("unsupported element type for TX81");
          failed = true;
          return;
        }

        auto spaceAttr = alloc.getMemorySpaceAttr();
        auto space =
            spaceAttr ? spaceAttr.getValue() : xta::MemorySpace::Global;
        int64_t alignment = 64;
        if (auto alignmentAttr = alloc.getAlignmentAttr())
          alignment = alignmentAttr.getInt();

        if (space != xta::MemorySpace::Shared) {
          ddrOffset = alignTo(ddrOffset, alignment);
          alloc->setAttr(
              "allocation.offset",
              IntegerAttr::get(IntegerType::get(&getContext(), 64), ddrOffset));
          ddrOffset = alignTo(ddrOffset + bytes, alignment);
          return;
        }

        Value result = alloc.getResult();
        int64_t start = firstUse.count(result) ? firstUse.lookup(result)
                                               : allocPos.lookup(result);
        int64_t freeAfter = lastUse.count(result) ? lastUse.lookup(result)
                                                  : allocPos.lookup(result);
        // Best fit over the blocks that are free before this buffer's first
        // use. A block may be reused at an aligned offset inside it, and the
        // leftover prefix/suffix stay available so a later, smaller buffer can
        // take them; keeping the old capacity instead would leak the slack.
        int64_t offset = -1;
        int64_t best = -1;
        int64_t bestRoom = 0;
        for (int64_t index = 0;
             index < static_cast<int64_t>(sharedBlocks.size()); ++index) {
          const SharedBlock &block = sharedBlocks[index];
          if (block.freeAfter >= start)
            continue;
          int64_t base = alignTo(block.offset, alignment);
          int64_t room = block.offset + block.capacity - base;
          if (room < bytes)
            continue;
          if (best >= 0 && room >= bestRoom)
            continue;
          best = index;
          bestRoom = room;
          offset = base;
        }
        if (best >= 0) {
          SharedBlock block = sharedBlocks[best];
          sharedBlocks.erase(sharedBlocks.begin() + best);
          if (offset > block.offset)
            sharedBlocks.push_back(
                {block.offset, offset - block.offset, block.freeAfter});
          // The used range becomes reusable once this buffer dies; the
          // remnants were already free when the previous owner died.
          sharedBlocks.push_back({offset, bytes, freeAfter});
          int64_t blockEnd = block.offset + block.capacity;
          if (offset + bytes < blockEnd)
            sharedBlocks.push_back(
                {offset + bytes, blockEnd - offset - bytes, block.freeAfter});
        } else {
          offset = alignTo(spmOffset, alignment);
          if (offset + bytes > kSpmAllocatableBytes) {
            alloc.emitError()
                << "SPM allocation exceeds the per-core capacity: "
                << offset + bytes << " bytes requested, capacity "
                << kSpmAllocatableBytes;
            failed = true;
            return;
          }
          sharedBlocks.push_back({offset, bytes, freeAfter});
          spmOffset = offset + bytes;
        }
        alloc->setAttr(
            "allocation.offset",
            IntegerAttr::get(IntegerType::get(&getContext(), 64), offset));
      });
      if (failed)
        continue;

      // Scratch is a lowering detail owned by one xta op at a time. Each op
      // reserves from scratchBase with a fresh cursor, so consecutive ops
      // reuse the same arena instead of summing their scratch; the peak is
      // the largest single-op group. InsertBarrier splits async groups whose
      // SPM ranges alias (scratch reuse can make them overlap).
      int64_t scratchBase = alignTo(spmOffset, kGemmAlignmentBytes);

      // A GEMM that keeps its blocked accumulator across a K loop (c_prime /
      // c_drain relaxed) must own a region that no other op's per-op scratch
      // can reuse. Reserve one region per accumulator at the top of the SPM
      // and cap the per-op arena below them (K85, K87). A block may chain
      // several accumulators when it serves several M tiles with a shared B.
      int64_t arenaLimit = kSpmAllocatableBytes;
      int64_t persistentC = -1;
      int64_t persistentCBytes = 0;
      // One region per accumulator buffer: an unrolled K loop emits one GEMM
      // per step, and all of them chain into the same C.
      DenseMap<Value, int64_t> persistentCSlot;
      SmallVector<std::pair<Value, int64_t>, 4> chainedAccumulators;
      func.walk([&](xta::GemmOp op) {
        bool cPrime = true;
        bool cDrain = true;
        if (auto attr = op.getCPrimeAttr())
          cPrime = attr.getValue();
        if (auto attr = op.getCDrainAttr())
          cDrain = attr.getValue();
        if (cPrime && cDrain)
          return;
        // A blocked accumulator buffer already owns its storage: the engine
        // writes the blocked layout into the buffer itself, so no extra
        // persistent region is needed (K88).
        if (isBlockedBuffer(op.getDst()))
          return;
        auto cType = dyn_cast<MemRefType>(op.getDst().getType());
        if (!cType || !cType.hasStaticShape()) {
          op.emitError() << "gemm requires a static C shape";
          failed = true;
          return;
        }
        int64_t bytes = op.getM() *
                        tx81::alignedChannelExtent(
                            op.getN(), channelBase(cType.getElementType())) *
                        elementBytes(cType.getElementType());
        if (bytes <= 0) {
          op.emitError() << "unsupported gemm C element type";
          failed = true;
          return;
        }
        if (!persistentCSlot.count(op.getDst())) {
          persistentCSlot[op.getDst()] = -1;
          chainedAccumulators.push_back({op.getDst(), bytes});
          persistentCBytes += alignTo(bytes, kGemmAlignmentBytes);
        }
      });
      if (failed)
        continue;
      if (persistentCBytes > 0) {
        persistentC = alignTo(kSpmAllocatableBytes - persistentCBytes,
                              kGemmAlignmentBytes);
        if (persistentC < scratchBase) {
          func.emitError()
              << "SPM allocation exceeds the per-core capacity: the blocked "
                 "GEMM accumulators need "
              << persistentCBytes << " bytes above the scratch arena, capacity "
              << kSpmAllocatableBytes;
          failed = true;
          continue;
        }
        // Lay the accumulator regions out in walk order, lowest first.
        int64_t cursorC = persistentC;
        for (auto &[buffer, bytes] : chainedAccumulators) {
          persistentCSlot[buffer] = cursorC;
          cursorC = alignTo(cursorC + bytes, kGemmAlignmentBytes);
        }
        arenaLimit = persistentC;
      }
      auto reserveScratch = [&](Operation *owner, int64_t &cursor,
                                int64_t bytes, const std::string &what = {},
                                int64_t alignment = 64) -> int64_t {
        cursor = alignTo(cursor, alignment);
        if (cursor + bytes > arenaLimit) {
          owner->emitError()
              << "SPM allocation exceeds the per-core capacity: " << what
              << cursor + bytes << " bytes requested, capacity "
              << kSpmAllocatableBytes;
          failed = true;
          return 0;
        }
        int64_t offset = cursor;
        cursor = alignTo(cursor + bytes, alignment);
        return offset;
      };

      // Reserve the f32 shadows for one elementwise op.
      auto reserveF32 = [&](xta::ElementwiseOp op, int64_t &cursor,
                            Value buffer) -> int64_t {
        auto memrefType = dyn_cast<MemRefType>(buffer.getType());
        if (!memrefType || !memrefType.hasStaticShape()) {
          op.emitError("elementwise requires static memref shapes");
          failed = true;
          return 0;
        }
        return reserveScratch(op, cursor, memrefType.getNumElements() * 4);
      };
      func.walk([&](xta::ElementwiseOp op) {
        if (failed || !needsF32Scratch(op))
          return;
        int64_t cursor = scratchBase;
        SmallVector<int64_t> offsets;
        // One slot per input plus the output; -1 marks an operand that is
        // consumed directly.
        bool narrowOutputNeedsShadow =
            needsNarrowFloatResultShadow(op) && !tx81::isPureNarrowCast(op);
        bool narrowInputNeedsShadow = needsNarrowFloatInputShadow(op);
        auto reserveOperand = [&](Value buffer, bool isOutput) {
          auto type = dyn_cast<MemRefType>(buffer.getType());
          bool needsShadow = type && (isIntegerStorage(type.getElementType()) ||
                                      (isOutput && narrowOutputNeedsShadow) ||
                                      (!isOutput && narrowInputNeedsShadow &&
                                       isNarrowFloat(type.getElementType())));
          offsets.push_back(needsShadow ? reserveF32(op, cursor, buffer) : -1);
        };
        for (Value input : op.getInputs())
          reserveOperand(input, /*isOutput=*/false);
        reserveOperand(op.getOutput(), /*isOutput=*/true);
        if (failed)
          return;
        op->setAttr("f32_scratch",
                    DenseI64ArrayAttr::get(&getContext(), offsets));
      });

      // A rounding unary converts through an int32 scratch of its own size.
      func.walk([&](xta::UnaryOp op) {
        if (failed)
          return;
        auto kind = op.getOp();
        bool converts =
            kind == xta::UnaryKind::Floor || kind == xta::UnaryKind::Ceil ||
            kind == xta::UnaryKind::Trunc || kind == xta::UnaryKind::Round;
        if (!converts)
          return;
        auto outType = dyn_cast<MemRefType>(op.getOutput().getType());
        if (!outType || !outType.hasStaticShape()) {
          op.emitError("a rounding unary requires a static output shape");
          failed = true;
          return;
        }
        int64_t cursor = scratchBase;
        int64_t scratch =
            reserveScratch(op, cursor, outType.getNumElements() * 4);
        if (failed)
          return;
        op->setAttr(
            "convert_scratch",
            IntegerAttr::get(IntegerType::get(&getContext(), 64), scratch));
      });

      // A reduction over the innermost axis writes one 16-byte-aligned slot
      // per leading position. Reserve that padded window; xta-to-tx81
      // compacts it into the real destination with a strided copy. reduce_mul
      // is the exception: its CRT software path writes compact output and is
      // lowered straight into the destination (K50).
      func.walk([&](xta::ReduceOp op) {
        if (failed)
          return;
        auto srcType = dyn_cast<MemRefType>(op.getSrc().getType());
        if (!srcType || !srcType.hasStaticShape()) {
          op.emitError("reduce requires a static source shape");
          failed = true;
          return;
        }
        int64_t rank = srcType.getRank();
        int64_t axis = op.getAxis();
        if (axis != rank - 1 || op.getKind() == xta::ReduceKind::Mul)
          return;
        int64_t leading = 1;
        for (int64_t i = 0; i < axis; ++i)
          leading *= srcType.getShape()[i];
        int64_t elemBytes = elementBytes(srcType.getElementType());
        if (elemBytes <= 0) {
          op.emitError("unsupported reduce element type");
          failed = true;
          return;
        }
        int64_t cursor = scratchBase;
        // One minimum channel-tier slot per leading output: 4 elements.
        int64_t scratch = reserveScratch(op, cursor, leading * 4 * elemBytes);
        if (failed)
          return;
        op->setAttr(
            "reduce_scratch",
            IntegerAttr::get(IntegerType::get(&getContext(), 64), scratch));
      });

      // The CRT cumsum path needs an exclusive output over the whole buffer,
      // one total per lane (count / scanned_extent), and a scratch window
      // with two ping-pong blocks of the largest scan block (2 * count
      // elements for any axis).
      func.walk([&](xta::CumsumOp op) {
        if (failed)
          return;
        auto srcType = dyn_cast<MemRefType>(op.getSrc().getType());
        if (!srcType || !srcType.hasStaticShape() || srcType.getRank() == 0) {
          op.emitError("cumsum requires a static source shape");
          failed = true;
          return;
        }
        int64_t elemBytes = elementBytes(srcType.getElementType());
        if (elemBytes <= 0) {
          op.emitError("unsupported cumsum element type");
          failed = true;
          return;
        }
        int64_t count = srcType.getNumElements();
        int64_t axis = op.getAxis();
        if (axis < 0 || axis >= srcType.getRank()) {
          op.emitError("cumsum axis is out of range");
          failed = true;
          return;
        }
        int64_t extent = srcType.getShape()[axis];
        if (extent <= 0) {
          op.emitError("cumsum axis must be non-empty");
          failed = true;
          return;
        }
        int64_t lanes = count / extent;
        int64_t cursor = scratchBase;
        int64_t exclusive = reserveScratch(op, cursor, count * elemBytes);
        int64_t total = reserveScratch(op, cursor, lanes * elemBytes);
        int64_t scratch = reserveScratch(op, cursor, 2 * count * elemBytes);
        if (failed)
          return;
        op->setAttr(
            "cumsum_scratch",
            DenseI64ArrayAttr::get(&getContext(), {exclusive, total, scratch}));
      });

      // Tile-region atomics stage the DDR destination in SPM for the
      // read-modify-write.
      func.walk([&](xta::AtomicOp op) {
        if (failed)
          return;
        auto dstType = dyn_cast<MemRefType>(op.getDst().getType());
        if (!dstType || !dstType.hasStaticShape()) {
          op.emitError("atomic requires a static destination shape");
          failed = true;
          return;
        }
        int64_t elemBytes = elementBytes(dstType.getElementType());
        if (elemBytes <= 0) {
          op.emitError("unsupported atomic element type");
          failed = true;
          return;
        }
        int64_t cursor = scratchBase;
        int64_t scratch =
            reserveScratch(op, cursor, dstType.getNumElements() * elemBytes);
        if (failed)
          return;
        op->setAttr(
            "atomic_scratch",
            IntegerAttr::get(IntegerType::get(&getContext(), 64), scratch));
      });

      // Each operand's channel axis is its innermost stored axis: A is K (M
      // when transposed), B is N (K when transposed), C is always N. An operand
      // whose channel extent exceeds 64 is re-laid into the engine's blocked
      // (C/64, W, 64) layout with __ChannelNorm and needs a scratch copy of its
      // stored elements. Extents at most 64 are consumed directly because
      // row-major already matches the blocked layout.
      //
      // The blocked C is also the accumulation source, so its scratch doubles
      // as the pre-normalized C when accumulate is set. The scratch sizes are
      // the stored element counts, independent of the transpose flags.
      auto setScratchAttr = [&](Operation *op, StringRef name, int64_t offset) {
        op->setAttr(name, IntegerAttr::get(IntegerType::get(&getContext(), 64),
                                           offset));
      };
      func.walk([&](xta::GemmOp op) {
        if (failed)
          return;
        int64_t m = op.getM();
        int64_t k = op.getK();
        int64_t n = op.getN();
        // Defensive check: the engine reads and writes bank-word-aligned SPM.
        // The emitter aligns every allocation to 256 bytes, so a violation
        // means the IR bypassed the emitter; fail instead of silently
        // computing on misaligned operands.
        if (!checkGemmOperandAlignment(op, "A", op.getSrcA()) ||
            !checkGemmOperandAlignment(op, "B", op.getSrcB()) ||
            !checkGemmOperandAlignment(op, "C", op.getDst())) {
          failed = true;
          return;
        }
        bool transposeA = op.getTransposeAAttr().getValue();
        bool transposeB = op.getTransposeBAttr().getValue();
        auto aType = dyn_cast<MemRefType>(op.getSrcA().getType());
        auto bType = dyn_cast<MemRefType>(op.getSrcB().getType());
        auto cType = dyn_cast<MemRefType>(op.getDst().getType());
        if (!aType || !bType || !cType) {
          op.emitError("gemm requires memref operands");
          failed = true;
          return;
        }
        // int8 has no functional transpose path in the engine, so a transposed
        // A or a row-major [K, N] B is materialized in the native layout by a
        // gather-scatter. Those reserves replace the channel-norm reserves.
        bool materializeA =
            elementBytes(aType.getElementType()) == 1 && transposeA;
        bool materializeB =
            elementBytes(bType.getElementType()) == 1 && !transposeB;
        int64_t aChannel = transposeA ? m : k;
        int64_t bChannel = transposeB ? k : n;
        // A staging buffer that was already written in the engine's blocked
        // layout is consumed directly (K84); the lowering skips its channel
        // norm, so the allocator must not reserve scratch the lowering never
        // writes. Keep this predicate identical to xta-to-tx81's `aBlocked`.
        bool aBlocked = isBlockedBuffer(op.getSrcA());
        bool bBlocked = isBlockedBuffer(op.getSrcB());
        if (bBlocked) {
          // A pre-packed operand is stored in the engine's blocked layout, so
          // it must be consumed directly and cover whole 64-element blocks.
          if (transposeB) {
            op.emitError() << "a pre-packedly blocked B operand must not be "
                              "transposed";
            failed = true;
            return;
          }
          if (n <= 64 || n % 64 != 0) {
            op.emitError() << "a pre-packedly blocked B operand requires N > "
                              "64 and N % 64 == 0, got N="
                           << n;
            failed = true;
            return;
          }
          if (bType.getRank() != 2 || bType.getShape()[0] != k ||
              bType.getShape()[1] != n) {
            op.emitError() << "a pre-packedly blocked B operand must have the "
                              "logical shape [K, N]";
            failed = true;
            return;
          }
        }
        bool normalizeA = !materializeA && !aBlocked &&
                          tx81::needsChannelNorm(
                              aChannel, channelBase(aType.getElementType()));
        bool normalizeB = !materializeB && !bBlocked &&
                          tx81::needsChannelNorm(
                              bChannel, channelBase(bType.getElementType()));
        bool normalizeC =
            tx81::needsChannelNorm(n, channelBase(cType.getElementType()));

        int64_t cursor = scratchBase;
        auto reserveMaterialized = [&](int64_t elements, StringRef operand) {
          return reserveScratch(op, cursor, elements,
                                "gemm " + operand.str() +
                                    " transpose scratch: ",
                                kGemmAlignmentBytes);
        };
        // The int8 native layout also stores the channel (always K here)
        // padded to its 128-wide alignment, including a remainder block.
        int64_t materializedChannel =
            tx81::alignedChannelExtent(k, channelBase(aType.getElementType()));
        if (materializeA) {
          setScratchAttr(op, "gemm_a_transpose_scratch",
                         reserveMaterialized(m * materializedChannel, "A"));
        }
        if (materializeB) {
          setScratchAttr(op, "gemm_b_transpose_scratch",
                         reserveMaterialized(n * materializedChannel, "B"));
        }
        if (failed)
          return;

        if (normalizeA) {
          if (!aType.hasStaticShape()) {
            op.emitError("gemm requires a static A shape");
            failed = true;
            return;
          }
          // The normalized layout stores aChannel padded to its alignment tier,
          // so reserve the aligned element count, not the stored one.
          int64_t aBytes = (transposeA ? k : m) *
                           tx81::alignedChannelExtent(
                               aChannel, channelBase(aType.getElementType())) *
                           elementBytes(aType.getElementType());
          if (aBytes <= 0) {
            op.emitError("unsupported gemm A element type");
            failed = true;
            return;
          }
          int64_t scratch =
              reserveScratch(op, cursor, aBytes,
                             "gemm A scratch (M=" + std::to_string(m) +
                                 ", K=" + std::to_string(k) + "): ",
                             kGemmAlignmentBytes);
          if (failed)
            return;
          setScratchAttr(op, "gemm_a_scratch", scratch);
        }

        if (normalizeB) {
          if (!bType.hasStaticShape()) {
            op.emitError("gemm requires a static B shape");
            failed = true;
            return;
          }
          int64_t bBytes = (transposeB ? n : k) *
                           tx81::alignedChannelExtent(
                               bChannel, channelBase(bType.getElementType())) *
                           elementBytes(bType.getElementType());
          if (bBytes <= 0) {
            op.emitError("unsupported gemm B element type");
            failed = true;
            return;
          }
          std::string gemmDims = "gemm M=" + std::to_string(m) +
                                 ", N=" + std::to_string(n) +
                                 ", K=" + std::to_string(k);
          int64_t bScratch =
              reserveScratch(op, cursor, bBytes,
                             gemmDims + " B scratch: ", kGemmAlignmentBytes);
          if (failed)
            return;
          setScratchAttr(op, "gemm_b_scratch", bScratch);
        }

        if (normalizeC) {
          if (!cType.hasStaticShape()) {
            op.emitError("gemm requires a static C shape");
            failed = true;
            return;
          }
          int64_t cBytes = m *
                           tx81::alignedChannelExtent(
                               n, channelBase(cType.getElementType())) *
                           elementBytes(cType.getElementType());
          if (cBytes <= 0) {
            op.emitError("unsupported gemm C element type");
            failed = true;
            return;
          }
          std::string gemmDims = "gemm M=" + std::to_string(m) +
                                 ", N=" + std::to_string(n) +
                                 ", K=" + std::to_string(k);
          bool cPrime = true;
          bool cDrain = true;
          if (auto attr = op.getCPrimeAttr())
            cPrime = attr.getValue();
          if (auto attr = op.getCDrainAttr())
            cDrain = attr.getValue();
          int64_t cScratch = -1;
          if (isBlockedBuffer(op.getDst())) {
            // The accumulator lives in the kernel's own blocked buffer.
            auto alloc = op.getDst().getDefiningOp<xta::AllocOp>();
            auto offset =
                alloc ? alloc->getAttrOfType<IntegerAttr>("allocation.offset")
                      : IntegerAttr();
            if (!offset) {
              op.emitError("a blocked GEMM accumulator must be allocated by "
                           "xta-spm-allocate first");
              failed = true;
              return;
            }
            cScratch = offset.getInt();
          } else if (cPrime && cDrain) {
            cScratch =
                reserveScratch(op, cursor, cBytes,
                               gemmDims + " C scratch: ", kGemmAlignmentBytes);
          } else {
            // Chained accumulator: must not be reused by any other op.
            auto slot = persistentCSlot.find(op.getDst());
            if (slot == persistentCSlot.end() || cBytes > persistentCBytes) {
              op.emitError("blocked GEMM accumulator exceeds its reserved "
                           "region");
              failed = true;
              return;
            }
            cScratch = slot->second;
          }
          if (failed)
            return;
          setScratchAttr(op, "gemm_c_scratch", cScratch);
        }
      });
    }
    if (failed)
      signalPassFailure();
  }
};

} // namespace

namespace mlir::tx81 {

std::unique_ptr<Pass> createXtaSpmAllocatePass() {
  return std::make_unique<XtaSpmAllocatePass>();
}

void registerXtaSpmAllocatePasses() { PassRegistration<XtaSpmAllocatePass>(); }

} // namespace mlir::tx81
