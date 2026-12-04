// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- InsertBarrier.cpp - TX81 barrier analysis -----------------*- C++
//-*-===//
//
// The unified barrier pass (see
// docs/compiler_internals/tsm_mlir_tx81_barrier_sync.md). The pass analyzes
// the tx81 IR, reports the hazards that need a barrier, and inserts them. It
// runs in the default pipeline after --xta-to-tx81; the lowering only keeps
// semantic barriers (user sync, atomic critical section, and the global-fill
// staging). --gather-scatter-async must match tx81-to-llvm's
// async-gather-scatter option so the gather-scatter gap barriers are kept
// only when the async CRT entry is used.
//
// The analysis runs after `xta-to-tx81`, where the lowering-internal
// channel_norm/dechannel/gatherscatter and the fill staging are visible. SPM
// addresses are integer constants and the sizes come from the op attributes.
//
// Rules reported:
//   - gap-sync: a channel_norm/dechannel_norm/gatherscatter is followed by a
//     later data op. The async gather-scatter entry is a known hardware gap
//     (K64), so a barrier is required at the next data op.
//   - ddr-raw: an RDMA reads a DDR base that a preceding WDMA wrote.
//
// Barriers already present in the IR are counted but do not suppress the
// report: P1 measures what a barrier-free IR would need, so the hand-placed
// barriers can be removed in P3.
//
// The report is printed only with the `debug` pass option; the default
// pipeline sets it when TileLang logging is at DEBUG.
//
//===----------------------------------------------------------------------===//

#include "tx81/Transforms/InsertBarrier.h"

#include "tx81/Analysis/SpmAccess.h"
#include "tx81/Dialect/IR/Tx81Dialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>

using namespace mlir;
using mlir::tx81::spm::Access;
using mlir::tx81::spm::analyzeOp;
using mlir::tx81::spm::Engine;
using mlir::tx81::spm::engineName;
using mlir::tx81::spm::OpAccess;

namespace {

// Drop pure address arithmetic so two DMA addresses can be compared by the
// kernel-argument load they come from.
Value addressOrigin(Value value) {
  while (Operation *def = value.getDefiningOp()) {
    if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::OrIOp>(def)) {
      value = def->getOperand(0);
      continue;
    }
    break;
  }
  return value;
}

struct WriteRange {
  int64_t addr;
  int64_t bytes;
};

bool rangesOverlap(const Access &read, const WriteRange &write) {
  return read.addr < write.addr + write.bytes &&
         write.addr < read.addr + read.bytes;
}

struct FuncReport {
  int64_t dataOps = 0;
  int64_t gapProducers = 0;
  int64_t gapSyncs = 0;
  int64_t gapAliasSyncs = 0;
  int64_t producerSyncs = 0;
  int64_t cpuSyncs = 0;
  int64_t ddrSyncs = 0;
  int64_t unknown = 0;
  int64_t existingBarriers = 0;
  // Barriers that guard a run-time loop's entry/back edge.
  int64_t loopSyncs = 0;
  // Barriers that guard a control-flow branch's entry/exit.
  int64_t branchSyncs = 0;
  SmallVector<Operation *, 4> syncPoints;
};

// Pending work of one straight-line region. A loop body is analyzed with a
// fresh state so nothing leaks across the back edge.
struct PendingState {
  Operation *gap = nullptr;
  // SPM accesses of every gap op in the current async group. Consecutive gap
  // ops are otherwise treated as independent and share one barrier, which is
  // only safe while their ranges are disjoint (scratch reuse can alias them).
  SmallVector<Access, 8> gapAccesses;
  SmallVector<WriteRange, 8> neWrites;
  SmallVector<WriteRange, 8> spmWrites;
  SmallVector<Value, 4> ddr;

  void drain() {
    gap = nullptr;
    gapAccesses.clear();
    neWrites.clear();
    spmWrites.clear();
    ddr.clear();
  }
  bool empty() const {
    return !gap && gapAccesses.empty() && neWrites.empty() &&
           spmWrites.empty() && ddr.empty();
  }
};

struct BarrierOptions {
  bool debug;
  bool verbose;
  bool gatherScatterAsync;
  bool minimalSync;
  bool skipProducerSync;
  bool skipGapSyncBeforeNe;
  bool skipGapSyncBeforeDma;
};

// Stream for the diagnostic hazard report: stderr when the pass runs at the
// TileLang DEBUG log level (pass option `debug`), a null sink otherwise. The
// LLVM/MLIR `-debug-only` channel is compiled out of this Release toolchain
// (NDEBUG), so the switch is an explicit pass option instead.
llvm::raw_ostream &debugReportStream(const BarrierOptions &opt) {
  static llvm::raw_null_ostream sink;
  if (opt.debug)
    return llvm::errs();
  return sink;
}

void analyzeBlock(Block &block, PendingState &state, FuncReport &report,
                  const BarrierOptions &opt) {
  bool verbose = opt.verbose;
  bool gatherScatterAsync = opt.gatherScatterAsync;
  bool minimalSync = opt.minimalSync;
  bool skipProducerSync = opt.skipProducerSync;
  bool skipGapSyncBeforeNe = opt.skipGapSyncBeforeNe;
  bool skipGapSyncBeforeDma = opt.skipGapSyncBeforeDma;
  Operation *&pendingGap = state.gap;
  auto &pendingGapAccesses = state.gapAccesses;
  auto &pendingNeWrites = state.neWrites;
  auto &pendingSpmWrites = state.spmWrites;
  auto &pendingDdr = state.ddr;
  auto drain = [&]() { state.drain(); };

  for (Operation &op : block.getOperations()) {
    if (auto loop = dyn_cast<scf::ForOp>(&op)) {
      // A run-time loop re-executes its body, so a pending async group must
      // not cross the entry, the back edge, or the exit. Drain before the
      // loop and analyze the body with a fresh state; if the body leaves work
      // pending, one barrier at its terminator runs at the end of every
      // iteration and covers both the next iteration and the code after the
      // loop.
      if (!state.empty()) {
        ++report.loopSyncs;
        report.syncPoints.push_back(&op);
        drain();
      }
      PendingState inner;
      analyzeBlock(*loop.getBody(), inner, report, opt);
      if (!inner.empty()) {
        ++report.loopSyncs;
        report.syncPoints.push_back(loop.getBody()->getTerminator());
        inner.drain();
      }
      continue;
    }
    if (auto branch = dyn_cast<scf::IfOp>(&op)) {
      // Only one branch executes, so work pending before the condition must
      // not cross into a region it cannot dominate: drain first. Each branch
      // is straight-line and analyzed with its own state; a branch that leaves
      // work pending gets one barrier at its terminator so the join is safe.
      if (!state.empty()) {
        ++report.branchSyncs;
        report.syncPoints.push_back(&op);
        drain();
      }
      for (Block *region : {branch.thenBlock(), branch.elseBlock()}) {
        if (region == nullptr)
          continue;
        PendingState inner;
        analyzeBlock(*region, inner, report, opt);
        if (!inner.empty()) {
          ++report.branchSyncs;
          report.syncPoints.push_back(region->getTerminator());
          inner.drain();
        }
      }
      continue;
    }
    OpAccess info = analyzeOp(&op, gatherScatterAsync, report.unknown);

    if (isa<tx81::BarrierOp>(&op)) {
      ++report.existingBarriers;
      drain();
      continue;
    }
    if (info.semanticBarrier) {
      drain();
      continue;
    }
    if (!info.data)
      continue;

    ++report.dataOps;
    if (verbose) {
      llvm::raw_ostream &os = debugReportStream(opt);
      os << "[tx81-barrier]   op " << op.getName()
         << " engine=" << engineName(info.engine) << " spm=[";
      for (const Access &access : info.spm)
        os << access.addr << "+" << access.bytes
           << (access.write ? "W " : "R ");
      os << "]\n";
    }

    // RISC-V CPU access: it bypasses the NCC queues, so only an overlap
    // with a pending engine write needs a barrier. Different addresses can
    // proceed concurrently (supported by dev_dbg/barrier/probe_cpu_disjoint).
    if (info.cpu) {
      if (isa<LLVM::StoreOp>(&op))
        debugReportStream(opt)
            << "[tx81-barrier]   cpu-store: SPM store from the "
               "RISC-V CPU is not coherent with CT/DMA (K28)\n";
      // A CPU memory op whose address cannot be resolved is treated as
      // possibly aliasing every pending write. A pending gap op's write
      // counts too: R2 drains the async gather-scatter only at the next data
      // op, which can come after this CPU read.
      bool conflict = info.unknownCpu && (!pendingSpmWrites.empty() ||
                                          !pendingGapAccesses.empty());
      for (const Access &read : info.spm) {
        for (const WriteRange &write : pendingSpmWrites)
          if (rangesOverlap(read, write)) {
            conflict = true;
            break;
          }
        if (conflict)
          break;
        for (const Access &write : pendingGapAccesses)
          if (write.write && read.addr < write.addr + write.bytes &&
              write.addr < read.addr + read.bytes) {
            conflict = true;
            break;
          }
        if (conflict)
          break;
      }
      if (conflict) {
        ++report.cpuSyncs;
        report.syncPoints.push_back(&op);
        debugReportStream(opt)
            << "[tx81-barrier]   cpu-sync: " << op.getName()
            << (info.unknownCpu ? " has an unresolved SPM address; assuming "
                                  "it aliases the pending writes\n"
                                : " reads SPM a pending engine write may "
                                  "still own\n");
        drain();
      }
      continue;
    }

    if (info.ddrRead && !pendingDdr.empty()) {
      Value origin = addressOrigin(info.ddrOrigin);
      if (llvm::is_contained(pendingDdr, origin)) {
        ++report.ddrSyncs;
        report.syncPoints.push_back(&op);
        debugReportStream(opt)
            << "[tx81-barrier]   ddr-sync: " << op.getName()
            << " reads a DDR base written by a pending WDMA\n";
        pendingDdr.clear();
      }
    }

    // Experimental: treat every gap producer as an ordinary data op and
    // keep only the CPU/DDR barriers. This is used to measure whether the
    // gap barriers are actually required on this runtime; the async
    // gather-scatter family is known to hang at flash-attention scale
    // (K64), so do not enable this outside an experiment.
    if (info.gap && minimalSync)
      info.gap = false;

    if (info.gap) {
      // Producer side: the gather-scatter reads a range a pending GEMM may
      // still be writing (for example the C scratch before dechannel).
      bool needsProducerSync = false;
      for (const Access &access : info.spm) {
        if (access.write)
          continue;
        for (const WriteRange &write : pendingNeWrites)
          if (rangesOverlap(access, write)) {
            needsProducerSync = true;
            break;
          }
        if (needsProducerSync)
          break;
      }
      if (needsProducerSync && !skipProducerSync) {
        ++report.producerSyncs;
        report.syncPoints.push_back(&op);
        debugReportStream(opt)
            << "[tx81-barrier]   producer-sync: " << op.getName()
            << " reads a pending GEMM write\n";
        pendingNeWrites.clear();
      }
      // Consecutive gap ops share one barrier and may overlap on the
      // hardware. Scratch reuse can point two groups at the same SPM
      // range, so split the group (drain the previous ops first) whenever
      // the new op's ranges alias the ones already pending.
      bool aliasesPendingGap = false;
      if (pendingGap) {
        for (const Access &access : info.spm) {
          for (const Access &prior : pendingGapAccesses) {
            if (access.addr < prior.addr + prior.bytes &&
                prior.addr < access.addr + access.bytes) {
              aliasesPendingGap = true;
              break;
            }
          }
          if (aliasesPendingGap)
            break;
        }
      }
      if (aliasesPendingGap) {
        ++report.gapAliasSyncs;
        report.syncPoints.push_back(&op);
        debugReportStream(opt)
            << "[tx81-barrier]   gap-alias-sync: " << op.getName()
            << " (aliases pending " << pendingGap->getName() << ")\n";
        pendingGapAccesses.clear();
        pendingNeWrites.clear();
        pendingSpmWrites.clear();
        pendingDdr.clear();
      }
      for (const Access &access : info.spm)
        pendingGapAccesses.push_back(access);
      if (!pendingGap)
        ++report.gapProducers;
      pendingGap = &op;
      continue;
    }

    if (pendingGap) {
      // Experimental: the gather/scatter queue (CT) and the GEMM queue (NE)
      // are ordered by the NCC dependency detector, whose DMA address
      // history holds 16 entries. A tiled GEMM issues about four DMA-class
      // commands per K step, so the dependency stays inside that window;
      // this switch measures whether the wait before the GEMM is still
      // needed. It must not be used for kernels with many gathers per
      // iteration (that is the flash-attention failure, K64).
      // Experimental: the inter-iteration wait. The dechannel writes the C
      // fragment while the next iteration stages different A/B tile
      // buffers, so this is not a true alias; only the async gather-scatter
      // completion ordering motivates it.
      bool dmaSyncPoint =
          isa<tx81::Rdma4dOp, tx81::Wdma4dOp, tx81::Rdma1dOp, tx81::Wdma1dOp>(
              op);
      if ((skipGapSyncBeforeNe && isa<tx81::GemmOp>(op)) ||
          (skipGapSyncBeforeDma && dmaSyncPoint)) {
        pendingGap = nullptr;
        pendingGapAccesses.clear();
        // Keep the sync point's own writes visible to the later rules
        // exactly as the normal data path does.
        for (const Access &access : info.spm) {
          if (!access.write)
            continue;
          pendingSpmWrites.push_back({access.addr, access.bytes});
          if (info.engine == Engine::NE)
            pendingNeWrites.push_back({access.addr, access.bytes});
        }
        continue;
      }
      ++report.gapSyncs;
      report.syncPoints.push_back(&op);
      debugReportStream(opt) << "[tx81-barrier]   gap-sync: " << op.getName()
                             << " (after " << pendingGap->getName() << ")\n";
      pendingGap = nullptr;
      pendingGapAccesses.clear();
    }

    if (info.ddrWrite)
      pendingDdr.push_back(addressOrigin(info.ddrOrigin));

    for (const Access &access : info.spm) {
      if (!access.write)
        continue;
      pendingSpmWrites.push_back({access.addr, access.bytes});
      if (info.engine == Engine::NE)
        pendingNeWrites.push_back({access.addr, access.bytes});
    }
  }
}

FuncReport analyzeFunc(func::FuncOp func, const BarrierOptions &opt) {
  FuncReport report;
  PendingState state;
  for (Block &block : func.getBody())
    analyzeBlock(block, state, report, opt);
  if (state.gap)
    debugReportStream(opt) << "[tx81-barrier]   gap-end: "
                           << state.gap->getName()
                           << " has no later data op in this function\n";
  return report;
}

// Insert one barrier before each recorded point. An existing barrier directly
// before the point already satisfies the hazard, so it is not duplicated.
int64_t insertBarriers(func::FuncOp func, ArrayRef<Operation *> syncPoints) {
  int64_t inserted = 0;
  llvm::SmallPtrSet<Operation *, 8> seen;
  OpBuilder builder(func.getContext());
  for (Operation *point : syncPoints) {
    if (!seen.insert(point).second)
      continue;
    if (Operation *prev = point->getPrevNode();
        prev && isa<tx81::BarrierOp>(prev))
      continue;
    builder.setInsertionPoint(point);
    builder.create<tx81::BarrierOp>(point->getLoc());
    ++inserted;
  }
  return inserted;
}

class Tx81InsertBarrierPass
    : public PassWrapper<Tx81InsertBarrierPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Tx81InsertBarrierPass)

  Tx81InsertBarrierPass() = default;
  Tx81InsertBarrierPass(const Tx81InsertBarrierPass &other)
      : PassWrapper(other) {}

  StringRef getArgument() const final { return "tx81-insert-barrier"; }
  StringRef getDescription() const final {
    return "Analyze TX81 memory hazards and insert barrier ops";
  }

  void runOnOperation() override { analyzeAndInsertModule(getOperation()); }

private:
  void analyzeAndInsertFunc(func::FuncOp func);
  void analyzeAndInsertModule(ModuleOp module);

public:
  Option<bool> debug{
      *this, "debug",
      llvm::cl::desc("Print the hazard report; enabled by the TileLang "
                     "DEBUG log level"),
      llvm::cl::init(false)};
  Option<bool> verbose{*this, "verbose",
                       llvm::cl::desc("Print per-op engine and accesses "
                                      "(requires debug)"),
                       llvm::cl::init(false)};
  Option<bool> skipGapSyncBeforeDma{
      *this, "skip-gap-sync-before-dma",
      llvm::cl::desc("Experimental: do not drain before a DMA that follows a "
                     "gap op (the next iteration's staging)"),
      llvm::cl::init(false)};
  Option<bool> skipGapSyncBeforeNe{
      *this, "skip-gap-sync-before-ne",
      llvm::cl::desc("Experimental: rely on the NCC dependency window instead "
                     "of a barrier before a GEMM that follows a gap op"),
      llvm::cl::init(false)};
  Option<bool> skipProducerSync{
      *this, "skip-producer-sync",
      llvm::cl::desc("Experimental: do not wait for a pending GEMM write "
                     "before a gap op reads the same SPM range"),
      llvm::cl::init(false)};
  Option<bool> minimalSync{
      *this, "minimal",
      llvm::cl::desc("Experimental: keep only the CPU/DDR barriers and treat "
                     "channel norm / gather-scatter as ordinary data ops"),
      llvm::cl::init(false)};
  Option<bool> gatherScatterAsync{
      *this, "gather-scatter-async",
      llvm::cl::desc("tx81.gatherscatter lowers to __GatherScatterAsync; keep "
                     "the gap barriers (the synchronous entry already waits)"),
      llvm::cl::init(false)};
};

void Tx81InsertBarrierPass::analyzeAndInsertFunc(func::FuncOp func) {
  if (func.isExternal())
    return;

  BarrierOptions opt{debug,
                     verbose,
                     gatherScatterAsync,
                     minimalSync,
                     skipProducerSync,
                     skipGapSyncBeforeNe,
                     skipGapSyncBeforeDma};
  FuncReport report = analyzeFunc(func, opt);
  int64_t inserted = insertBarriers(func, report.syncPoints);

  debugReportStream(opt) << "[tx81-barrier] func @" << func.getSymName()
                         << ": data=" << report.dataOps
                         << " gap=" << report.gapProducers
                         << " gap-syncs=" << report.gapSyncs
                         << " gap-alias-syncs=" << report.gapAliasSyncs
                         << " producer-syncs=" << report.producerSyncs
                         << " cpu-syncs=" << report.cpuSyncs
                         << " ddr-syncs=" << report.ddrSyncs
                         << " unknown=" << report.unknown
                         << " loop-syncs=" << report.loopSyncs
                         << " branch-syncs=" << report.branchSyncs
                         << " existing-barriers=" << report.existingBarriers
                         << " inserted=" << inserted << "\n";
}

void Tx81InsertBarrierPass::analyzeAndInsertModule(ModuleOp module) {
  for (func::FuncOp func : module.getOps<func::FuncOp>())
    analyzeAndInsertFunc(func);
}

} // namespace

namespace mlir::tx81 {

std::unique_ptr<Pass> createTx81InsertBarrierPass() {
  return std::make_unique<Tx81InsertBarrierPass>();
}

void registerTx81InsertBarrierPasses() {
  PassRegistration<Tx81InsertBarrierPass>();
}

} // namespace mlir::tx81
