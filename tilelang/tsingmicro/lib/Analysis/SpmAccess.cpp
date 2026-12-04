// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- SpmAccess.cpp - TX81 SPM access model -------------------*- C++ -*-===//
//
// Shared by --tx81-insert-barrier and --tx81-spm-slack. Keep the barrier pass
// the only place that decides where a sync goes; this file only answers what
// an op touches.
//
//===----------------------------------------------------------------------===//

#include "tx81/Analysis/SpmAccess.h"

#include "tx81/Dialect/IR/Tx81Dialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"

#include <cstdint>
#include <optional>

using namespace mlir;

namespace mlir::tx81::spm {

const char *engineName(Engine engine) {
  switch (engine) {
  case Engine::NE:
    return "NE";
  case Engine::CT:
    return "CT";
  case Engine::DMA:
    return "DMA";
  case Engine::Software:
    return "SW";
  case Engine::Scalar:
    return "CPU";
  case Engine::Semantic:
    return "SYNC";
  case Engine::Other:
    return "?";
  }
  return "?";
}

namespace {

// TX81 data formats: INT8=0, INT16=1, FP16=2, BF16=3, INT32=4, FP32=5, TF32=6.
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
  case 6:
    return 4;
  default:
    return 0;
  }
}

int64_t elementBytes(Type type) {
  if (auto intType = dyn_cast<IntegerType>(type))
    return intType.getWidth() / 8;
  if (auto floatType = dyn_cast<FloatType>(type))
    return floatType.getWidth() / 8;
  return 0;
}

std::optional<int64_t> constInt(Value value) {
  if (auto constant = value.getDefiningOp<arith::ConstantOp>())
    if (auto attr = dyn_cast<IntegerAttr>(constant.getValue()))
      return attr.getInt();
  // The emitter builds an SPM address as kSpmBase + (linear index * element
  // bytes), so folding must see through muli/subi and the integer casts the
  // lowering inserts when it mixes index and i64 arithmetic. Anything with a
  // dynamic operand stays unresolved, which keeps the analysis conservative.
  if (auto add = value.getDefiningOp<arith::AddIOp>()) {
    auto lhs = constInt(add.getLhs());
    auto rhs = constInt(add.getRhs());
    if (lhs && rhs)
      return *lhs + *rhs;
  }
  if (auto sub = value.getDefiningOp<arith::SubIOp>()) {
    auto lhs = constInt(sub.getLhs());
    auto rhs = constInt(sub.getRhs());
    if (lhs && rhs)
      return *lhs - *rhs;
  }
  if (auto mul = value.getDefiningOp<arith::MulIOp>()) {
    auto lhs = constInt(mul.getLhs());
    auto rhs = constInt(mul.getRhs());
    if (lhs && rhs)
      return *lhs * *rhs;
  }
  if (auto ext = value.getDefiningOp<arith::ExtSIOp>())
    return constInt(ext.getIn());
  if (auto ext = value.getDefiningOp<arith::ExtUIOp>())
    return constInt(ext.getIn());
  if (auto cast = value.getDefiningOp<arith::IndexCastOp>())
    return constInt(cast.getIn());
  if (auto trunc = value.getDefiningOp<arith::TruncIOp>())
    return constInt(trunc.getIn());
  return std::nullopt;
}

// A CPU SPM access is an llvm.load whose pointer is inttoptr of a constant
// (shared-memory) address.
std::optional<int64_t> constPointerAddress(Value pointer) {
  if (auto intToPtr = pointer.getDefiningOp<LLVM::IntToPtrOp>())
    return constInt(intToPtr.getOperand());
  return std::nullopt;
}

// Any op outside the tx81 dialect that reads or writes memory runs on the
// RISC-V CPU (SCALAR), not on an NCC engine. Address arithmetic (arith.*,
// llvm.inttoptr, llvm.getelementptr) has no memory effect and is ignored.
bool isCpuDataOp(Operation *op) {
  if (op->getDialect() && op->getDialect()->getNamespace() == "tx81")
    return false;
  // Calls have unknown effects; treat them as CPU accesses conservatively.
  if (isa<LLVM::CallOp>(op))
    return true;
  auto effects = dyn_cast<MemoryEffectOpInterface>(op);
  if (!effects)
    return false;
  SmallVector<MemoryEffects::EffectInstance, 4> instances;
  effects.getEffects(instances);
  for (const auto &instance : instances)
    if (isa<MemoryEffects::Read, MemoryEffects::Write>(instance.getEffect()))
      return true;
  return false;
}

// Resolve the SPM ranges of a CPU memory op. Only a constant llvm.load/store
// can be resolved; any other CPU memory op is treated conservatively.
void collectCpuAccesses(Operation *op, OpAccess &info) {
  if (auto load = dyn_cast<LLVM::LoadOp>(op)) {
    if (auto address = constPointerAddress(load.getAddr())) {
      info.spm.push_back({*address, elementBytes(load.getResult().getType()),
                          /*write=*/false});
      return;
    }
  } else if (auto store = dyn_cast<LLVM::StoreOp>(op)) {
    if (auto address = constPointerAddress(store.getAddr())) {
      info.spm.push_back({*address, elementBytes(store.getValue().getType()),
                          /*write=*/true});
      return;
    }
  }
  info.unknownCpu = true;
}

SmallVector<int64_t, 4> intArray(ArrayAttr attr) {
  SmallVector<int64_t, 4> values;
  if (!attr)
    return values;
  for (Attribute element : attr)
    values.push_back(cast<IntegerAttr>(element).getInt());
  return values;
}

int64_t product(ArrayRef<int64_t> shape) {
  int64_t total = 1;
  for (int64_t extent : shape)
    total *= extent;
  return total;
}
void addAccess(OpAccess &info, Value address, int64_t bytes, bool write,
               int64_t &unknown) {
  auto offset = constInt(address);
  if (!offset) {
    ++unknown;
    return;
  }
  // A gather-scatter may read DDR (the int8 materialization and the blocked
  // staging probe both do). Anything outside the SPM window is not an SPM
  // access; including it would inflate the SPM ranges and the slack report.
  if (*offset < kSpmBase || *offset >= kSpmBase + kSpmTotalBytes)
    return;
  info.spm.push_back({*offset, bytes, write});
}

void addCountAccess(OpAccess &info, Value address, Value count, int64_t fmt,
                    bool write, int64_t &unknown) {
  auto countValue = constInt(count);
  if (!countValue) {
    // A run-time count gives neither a byte range nor a provable dependency
    // order (a partial tail copy, for example), so require a barrier at the
    // next data op instead of relying on address overlap.
    ++unknown;
    info.gap = true;
    addAccess(info, address, 0, write, unknown);
    return;
  }
  int64_t bytes = *countValue * formatBytes(fmt);
  addAccess(info, address, bytes, write, unknown);
}

void analyzeGemm(tx81::GemmOp gemm, OpAccess &info, int64_t &unknown) {
  info.engine = Engine::NE;
  SmallVector<int64_t, 3> dims = intArray(gemm.getDims());
  int64_t m = dims.size() == 3 ? dims[0] : 0;
  int64_t k = dims.size() == 3 ? dims[1] : 0;
  int64_t n = dims.size() == 3 ? dims[2] : 0;
  int64_t srcBytes = formatBytes(gemm.getSrcFmt());
  int64_t dstBytes = formatBytes(gemm.getDstFmt());
  addAccess(info, gemm.getSrcA(), m * k * srcBytes, /*write=*/false, unknown);
  addAccess(info, gemm.getSrcB(), k * n * srcBytes, /*write=*/false, unknown);
  addAccess(info, gemm.getPsum(), m * n * dstBytes, /*write=*/false, unknown);
  addAccess(info, gemm.getDst(), m * n * dstBytes, /*write=*/true, unknown);
}

// ChannelNorm and DechannelNorm share the same access shape.
template <typename NormOp>
void analyzeNorm(NormOp norm, OpAccess &info, int64_t &unknown) {
  info.engine = Engine::CT;
  info.gap = true;
  int64_t bytes = product(intArray(norm.getShape())) * (norm.getBitWidth() / 8);
  addAccess(info, norm.getSrc(), bytes, false, unknown);
  addAccess(info, norm.getDst(), bytes, true, unknown);
}

// The TDMA layout transform is asynchronous: the CRT wrapper dispatches it and
// returns, so a following data op needs a gap barrier.
void analyzeNchw2Nhwc(tx81::Nchw2NhwcOp op, OpAccess &info, int64_t &unknown) {
  info.engine = Engine::DMA;
  info.gap = true;
  int64_t elementBytes = formatBytes(op.getFmt());
  int64_t srcBytes = product(intArray(op.getSrcShape())) * elementBytes;
  int64_t dstBytes = product(intArray(op.getDstShape())) * elementBytes;
  addAccess(info, op.getSrc(), srcBytes, /*write=*/false, unknown);
  addAccess(info, op.getDst(), dstBytes, /*write=*/true, unknown);
}

void analyzeGatherScatter(tx81::GatherScatterOp gather, OpAccess &info,
                          int64_t &unknown) {
  info.engine = Engine::CT;
  info.gap = true;
  int64_t bytes = gather.getBytes();
  int64_t srcSize = bytes * gather.getSrcIterN() * gather.getSrcIterH() *
                    gather.getSrcIterW();
  int64_t dstSize = bytes * gather.getDstIterN() * gather.getDstIterH() *
                    gather.getDstIterW();
  addAccess(info, gather.getSrc(), srcSize, false, unknown);
  addAccess(info, gather.getDst(), dstSize, true, unknown);
}

template <typename ReduceOp>
void analyzeReduce(ReduceOp reduce, OpAccess &info, int64_t &unknown) {
  info.engine = Engine::CT;
  int64_t fmt = formatBytes(reduce.getFmt());
  SmallVector<int64_t, 4> shape = intArray(reduce.getShape());
  int64_t total = product(shape);
  int64_t dim = reduce.getDim();
  int64_t reduced =
      (dim >= 0 && dim < static_cast<int64_t>(shape.size())) ? shape[dim] : 1;
  int64_t outTotal = reduced > 0 ? total / reduced : total;
  addAccess(info, reduce.getSrc(), total * fmt, /*write=*/false, unknown);
  addAccess(info, reduce.getDst(), outTotal * fmt, /*write=*/true, unknown);
}

void analyzeCumsum(tx81::CumsumOp cumsum, OpAccess &info, int64_t &unknown) {
  info.engine = Engine::Software;
  int64_t fmt = formatBytes(cumsum.getFmt());
  SmallVector<int64_t, 4> shape = intArray(cumsum.getShape());
  int64_t total = product(shape);
  int64_t axis = cumsum.getAxis();
  int64_t extent = (axis >= 0 && axis < static_cast<int64_t>(shape.size()))
                       ? shape[axis]
                       : 1;
  int64_t lanes = extent == 0 ? 1 : total / extent;
  addAccess(info, cumsum.getSrc(), total * fmt, false, unknown);
  addAccess(info, cumsum.getExclusive(), total * fmt, true, unknown);
  addAccess(info, cumsum.getTotal(), lanes * fmt, true, unknown);
  addAccess(info, cumsum.getScratch(), 2 * total * fmt, true, unknown);
}

void analyzeInt8ToFp32(tx81::Int8ToFp32Op convert, OpAccess &info,
                       int64_t &unknown) {
  info.engine = Engine::CT;
  auto count = constInt(convert.getCount());
  int64_t elements = count ? *count : 0;
  addAccess(info, convert.getSrc(), elements, false, unknown);
  addAccess(info, convert.getDst(), elements * 4, true, unknown);
}

void analyzeConvert(tx81::Int32ToFp32Op op, OpAccess &info, int64_t &unknown) {
  info.engine = Engine::CT;
  auto count = constInt(op.getCount());
  int64_t elements = count ? *count : 0;
  addAccess(info, op.getSrc(), elements * 4, false, unknown);
  addAccess(info, op.getDst(), elements * 4, true, unknown);
}

void analyzeConvert(tx81::Fp32ToInt8Op op, OpAccess &info, int64_t &unknown) {
  info.engine = Engine::CT;
  auto count = constInt(op.getCount());
  int64_t elements = count ? *count : 0;
  addAccess(info, op.getSrc(), elements * 4, false, unknown);
  addAccess(info, op.getDst(), elements, true, unknown);
}

void analyzeConvert(tx81::Fp32ToInt32Op op, OpAccess &info, int64_t &unknown) {
  info.engine = Engine::CT;
  auto count = constInt(op.getCount());
  int64_t elements = count ? *count : 0;
  addAccess(info, op.getSrc(), elements * 4, false, unknown);
  addAccess(info, op.getDst(), elements * 4, true, unknown);
}

// The narrow float conversions write a 2-byte destination from an f32 source.
template <typename OpT>
void analyzeNarrowConvert(OpT op, OpAccess &info, int64_t &unknown) {
  info.engine = Engine::CT;
  auto count = constInt(op.getCount());
  int64_t elements = count ? *count : 0;
  addAccess(info, op.getSrc(), elements * 4, /*write=*/false, unknown);
  addAccess(info, op.getDst(), elements * 2, /*write=*/true, unknown);
}

// The widening conversions read a 2-byte source and write an f32 destination.
template <typename OpT>
void analyzeWidenConvert(OpT op, OpAccess &info, int64_t &unknown) {
  info.engine = Engine::CT;
  auto count = constInt(op.getCount());
  int64_t elements = count ? *count : 0;
  addAccess(info, op.getSrc(), elements * 2, /*write=*/false, unknown);
  addAccess(info, op.getDst(), elements * 4, /*write=*/true, unknown);
}

template <typename UnaryOp>
void analyzeUnary(UnaryOp unary, OpAccess &info, int64_t &unknown) {
  info.engine = Engine::CT;
  auto count = constInt(unary.getCount());
  int64_t elements = count ? *count : 0;
  int64_t bytes = elements * formatBytes(unary.getFmt());
  addAccess(info, unary.getSrc(), bytes, false, unknown);
  addAccess(info, unary.getDst(), bytes, true, unknown);
}

template <typename BinaryVVOp>
void analyzeBinaryVV(BinaryVVOp binary, OpAccess &info, int64_t &unknown) {
  info.engine = Engine::CT;
  auto count = constInt(binary.getCount());
  int64_t bytes = count ? *count * formatBytes(binary.getFmt()) : 0;
  addAccess(info, binary.getSrc0(), bytes, false, unknown);
  addAccess(info, binary.getSrc1(), bytes, false, unknown);
  addAccess(info, binary.getDst(), bytes, true, unknown);
}

template <typename BinaryVSOp>
void analyzeBinaryVS(BinaryVSOp binary, OpAccess &info, int64_t &unknown) {
  info.engine = Engine::CT;
  auto count = constInt(binary.getCount());
  int64_t bytes = count ? *count * formatBytes(binary.getFmt()) : 0;
  addAccess(info, binary.getSrc0(), bytes, false, unknown);
  addAccess(info, binary.getDst(), bytes, true, unknown);
}

// The RISC-V CPU drops its data-cache lines for the range; it is a CPU access
// that bypasses the NCC queues, so it needs the same drain rule as a load.
void analyzeSpmInvalidate(tx81::SpmInvalidateOp op, OpAccess &info,
                          int64_t &unknown) {
  info.engine = Engine::Scalar;
  info.cpu = true;
  auto bytes = constInt(op.getBytes());
  if (!bytes) {
    info.unknownCpu = true;
    return;
  }
  addAccess(info, op.getAddr(), *bytes, /*write=*/false, unknown);
}

void analyzeMemset(tx81::MemsetOp op, OpAccess &info, int64_t &unknown) {
  info.engine = Engine::DMA;
  addCountAccess(info, op.getDst(), op.getCount(), op.getFmt(), true, unknown);
}

void analyzeMaskMove(tx81::MaskMoveOp op, OpAccess &info, int64_t &unknown) {
  // A CGRA data move: it reads the source and the per-lane mask and updates the
  // selected destination lanes.
  info.engine = Engine::CT;
  addCountAccess(info, op.getSrc(), op.getCount(), op.getFmt(),
                 /*write=*/false, unknown);
  addCountAccess(info, op.getMask(), op.getCount(), op.getFmt(),
                 /*write=*/false, unknown);
  addCountAccess(info, op.getTarget(), op.getCount(), op.getFmt(),
                 /*write=*/true, unknown);
}

void analyzeMemcpy(tx81::MemcpyOp op, OpAccess &info, int64_t &unknown) {
  info.engine = Engine::DMA;
  addCountAccess(info, op.getSrc(), op.getCount(), op.getFmt(), false, unknown);
  addCountAccess(info, op.getDst(), op.getCount(), op.getFmt(), true, unknown);
}

/// Total elements moved by one strided DMA descriptor: the innermost run
/// times every outer iteration.
static int64_t dma4dElements(Value count, llvm::ArrayRef<int64_t> iterations) {
  int64_t elements = 0;
  if (auto countValue = constInt(count))
    elements = *countValue;
  for (int64_t iteration : iterations)
    elements *= iteration;
  return elements;
}

void analyzeRdma4d(tx81::Rdma4dOp op, OpAccess &info, int64_t &unknown) {
  info.engine = Engine::DMA;
  info.ddrRead = true;
  info.ddrOrigin = op.getSrc();
  int64_t bytes = dma4dElements(op.getCount(), op.getIterations()) *
                  formatBytes(op.getFmt());
  addAccess(info, op.getDst(), bytes, /*write=*/true, unknown);
}

void analyzeWdma4d(tx81::Wdma4dOp op, OpAccess &info, int64_t &unknown) {
  info.engine = Engine::DMA;
  info.ddrWrite = true;
  info.ddrOrigin = op.getDst();
  int64_t bytes = dma4dElements(op.getCount(), op.getIterations()) *
                  formatBytes(op.getFmt());
  addAccess(info, op.getSrc(), bytes, /*write=*/false, unknown);
}

void analyzeRdma(tx81::Rdma1dOp op, OpAccess &info, int64_t &unknown) {
  info.engine = Engine::DMA;
  info.ddrRead = true;
  info.ddrOrigin = op.getSrc();
  addCountAccess(info, op.getDst(), op.getCount(), op.getFmt(), true, unknown);
}

void analyzeWdma(tx81::Wdma1dOp op, OpAccess &info, int64_t &unknown) {
  info.engine = Engine::DMA;
  info.ddrWrite = true;
  info.ddrOrigin = op.getDst();
  addCountAccess(info, op.getSrc(), op.getCount(), op.getFmt(), false, unknown);
}

} // namespace

OpAccess analyzeOp(Operation *op, bool gatherScatterAsync, int64_t &unknown) {
  OpAccess info;
  if (isa<tx81::BarrierOp>(op)) {
    info.semanticBarrier = true;
    return info;
  }
  if (isa<tx81::AtomicBarrierInOp, tx81::AtomicBarrierOutOp>(op)) {
    info.semanticBarrier = true;
    info.engine = Engine::Semantic;
    return info;
  }
  if (isa<tx81::ProgramIdOp>(op))
    return info;

  // RISC-V CPU (SCALAR) access: any non-tx81 op with a memory effect bypasses
  // the NCC queues and cannot be ordered by the hardware.
  if (isCpuDataOp(op)) {
    info.data = true;
    info.cpu = true;
    info.engine = Engine::Scalar;
    collectCpuAccesses(op, info);
    return info;
  }

  info.data = true;
  llvm::TypeSwitch<Operation *>(op)
      .Case<tx81::GemmOp>(
          [&](tx81::GemmOp typed) { analyzeGemm(typed, info, unknown); })
      .Case<tx81::ChannelNormOp, tx81::DechannelNormOp>(
          [&](auto typed) { analyzeNorm(typed, info, unknown); })
      .Case<tx81::Nchw2NhwcOp>([&](tx81::Nchw2NhwcOp typed) {
        analyzeNchw2Nhwc(typed, info, unknown);
      })
      .Case<tx81::GatherScatterOp>([&](tx81::GatherScatterOp typed) {
        analyzeGatherScatter(typed, info, unknown);
        // The synchronous __GatherScatter ends with RcsWaitfinish(), so no
        // gap barrier is needed. Only the async entry needs one.
        info.gap = gatherScatterAsync;
      })
      .Case<tx81::ReduceSumOp, tx81::ReduceAvgOp, tx81::ReduceMaxOp,
            tx81::ReduceMinOp, tx81::ReduceMulOp>(
          [&](auto typed) { analyzeReduce(typed, info, unknown); })
      .Case<tx81::CumsumOp>(
          [&](tx81::CumsumOp typed) { analyzeCumsum(typed, info, unknown); })
      .Case<tx81::SpmInvalidateOp>([&](tx81::SpmInvalidateOp typed) {
        analyzeSpmInvalidate(typed, info, unknown);
      })
      .Case<tx81::MaskMoveOp>([&](tx81::MaskMoveOp typed) {
        analyzeMaskMove(typed, info, unknown);
      })
      .Case<tx81::MemsetOp>(
          [&](tx81::MemsetOp typed) { analyzeMemset(typed, info, unknown); })
      .Case<tx81::MemcpyOp>([&](tx81::MemcpyOp typed) {
        analyzeMemcpy(typed, info, unknown);
        // __Memcpy is implemented with the async GatherScatter command
        // (memcpy.c has RcsWaitfinish commented out), so it is the same K64
        // gap as the async gather-scatter entry.
        info.gap = true;
      })
      .Case<tx81::Rdma1dOp>(
          [&](tx81::Rdma1dOp typed) { analyzeRdma(typed, info, unknown); })
      .Case<tx81::Wdma1dOp>(
          [&](tx81::Wdma1dOp typed) { analyzeWdma(typed, info, unknown); })
      .Case<tx81::Rdma4dOp>(
          [&](tx81::Rdma4dOp typed) { analyzeRdma4d(typed, info, unknown); })
      .Case<tx81::Wdma4dOp>(
          [&](tx81::Wdma4dOp typed) { analyzeWdma4d(typed, info, unknown); })
      .Case<tx81::Int8ToFp32Op>([&](tx81::Int8ToFp32Op typed) {
        analyzeInt8ToFp32(typed, info, unknown);
      })
      .Case<tx81::Int32ToFp32Op, tx81::Fp32ToInt8Op, tx81::Fp32ToInt32Op>(
          [&](auto typed) { analyzeConvert(typed, info, unknown); })
      .Case<tx81::Fp32ToFp16Op, tx81::Fp32ToBf16Op>(
          [&](auto typed) { analyzeNarrowConvert(typed, info, unknown); })
      .Case<tx81::Fp16ToFp32Op, tx81::Bf16ToFp32Op>(
          [&](auto typed) { analyzeWidenConvert(typed, info, unknown); })
      .Case<tx81::AbsVVOp, tx81::SqrtVVOp, tx81::RsqrtVVOp, tx81::ExpOp,
            tx81::Exp2Op, tx81::Log2Op, tx81::LnOp, tx81::TanhOp,
            tx81::SigmoidOp, tx81::NegVVOp, tx81::RecipVVOp, tx81::SinOp,
            tx81::CosOp>(
          [&](auto typed) { analyzeUnary(typed, info, unknown); })
      .Case<tx81::ErfOp>([&](tx81::ErfOp typed) {
        // The CRT implementation reads and writes SPM from the RISC-V CPU: it
        // waits for the engines, invalidates the input lines, and cleans the
        // output lines. Treat it as a semantic barrier so no engine op is
        // pending around the CPU loop.
        info.data = true;
        info.semanticBarrier = true;
        info.engine = Engine::Scalar;
        info.cpu = true;
        analyzeUnary(typed, info, unknown);
      })
      .Case<tx81::AddVVOp, tx81::SubVVOp, tx81::MulVVOp, tx81::DivVVOp,
            tx81::MaxVVOp, tx81::MinVVOp>(
          [&](auto typed) { analyzeBinaryVV(typed, info, unknown); })
      .Case<tx81::AddVSOp, tx81::SubVSOp, tx81::MulVSOp, tx81::DivVSOp,
            tx81::MaxVSOp, tx81::MinVSOp>(
          [&](auto typed) { analyzeBinaryVS(typed, info, unknown); })
      .Default([&](Operation *) { info.data = false; });
  return info;
}

} // namespace mlir::tx81::spm
