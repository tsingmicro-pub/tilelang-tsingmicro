// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- SpmSlack.cpp - TX81 SPM placement slack report ---------*- C++ -*-===//
//
// Answers one question, without touching the IR: for each barrier-delimited
// region, how large is the set of SPM ranges that is live inside it, and how
// much of that footprint is holes? The peak region is a lower bound on the SPM
// a placement can achieve, so
//
//   slack = high water - peak live footprint
//
// is the most any second-pass compaction could recover. When the peak region
// tiles the high water the answer is zero and the lifetime design has nothing
// to do for that shape (see tsm_mlir_tx81_spm_lifetime.md).
//
// Range identity is (addr, bytes): two accesses at the same address and size
// are the same object (this is what per-op scratch reuse looks like), while a
// nested scratch range with a different size stays separate. The latter
// over-counts the live set, which only makes the reported slack optimistic;
// the pass prints `sum` and `union` so both bounds are visible.
//
//===----------------------------------------------------------------------===//

#include "tx81/Analysis/SpmSlack.h"

#include "tx81/Analysis/SpmAccess.h"
#include "tx81/Dialect/IR/Tx81Dialect.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstdint>
#include <utility>

using namespace mlir;
using namespace mlir::tx81::spm;

namespace {

/// One SPM object as the access model sees it: every access with the same
/// (address, size) pair is the same object. `firstOp`/`lastOp` are walk-order
/// indices, so a region can ask which objects are live inside it.
struct Range {
  int64_t addr;
  int64_t bytes;
  int64_t firstOp;
  int64_t lastOp;
};

/// Ops between two full-drain sync points. Accesses in different regions are
/// separated by a barrier, so only one region at a time constrains placement.
struct Region {
  int64_t firstOp;
  int64_t lastOp;
};

struct RegionStats {
  int64_t ranges = 0;
  int64_t liveSum = 0;
  int64_t liveUnion = 0;
  int64_t span = 0;
  bool incomplete = false;

  int64_t holes() const { return span - liveUnion; }
};

int64_t mergedBytes(SmallVector<Range, 16> ranges) {
  if (ranges.empty())
    return 0;
  llvm::sort(ranges, [](const Range &lhs, const Range &rhs) {
    return lhs.addr < rhs.addr;
  });
  int64_t total = 0;
  int64_t begin = ranges.front().addr;
  int64_t end = begin + ranges.front().bytes;
  for (const Range &range : llvm::drop_begin(ranges)) {
    if (range.addr > end) {
      total += end - begin;
      begin = range.addr;
      end = begin + range.bytes;
      continue;
    }
    end = std::max(end, range.addr + range.bytes);
  }
  return total + (end - begin);
}

/// Measure the live set of one region. `ranges` is the whole function and
/// `unknownOps` the walk indices whose SPM address could not be resolved.
RegionStats measure(const Region &region, ArrayRef<Range> ranges,
                    ArrayRef<int64_t> unknownOps) {
  RegionStats stats;
  SmallVector<Range, 16> live;
  for (const Range &range : ranges) {
    if (range.firstOp > region.lastOp || range.lastOp < region.firstOp)
      continue;
    live.push_back(range);
    stats.liveSum += range.bytes;
    ++stats.ranges;
  }
  stats.liveUnion = mergedBytes(live);
  if (!live.empty()) {
    int64_t begin = live.front().addr;
    int64_t end = begin + live.front().bytes;
    for (const Range &range : live) {
      begin = std::min(begin, range.addr);
      end = std::max(end, range.addr + range.bytes);
    }
    stats.span = end - begin;
  }
  for (int64_t index : unknownOps)
    if (index >= region.firstOp && index <= region.lastOp)
      stats.incomplete = true;
  return stats;
}

void printRegion(int64_t number, const Region &region, const RegionStats &stats,
                 ArrayRef<Range> ranges) {
  llvm::errs() << "[tx81-spm]   region " << number << " [ops " << region.firstOp
               << ".." << region.lastOp << "]: live=" << stats.ranges
               << " sum=" << stats.liveSum << " union=" << stats.liveUnion
               << " span=" << stats.span << " holes=" << stats.holes()
               << " incomplete=" << (stats.incomplete ? 1 : 0) << "\n";
  for (const Range &range : ranges)
    if (range.firstOp <= region.lastOp && range.lastOp >= region.firstOp)
      llvm::errs() << "[tx81-spm]     [" << range.addr << ", "
                   << range.addr + range.bytes << ") bytes=" << range.bytes
                   << " ops " << range.firstOp << ".." << range.lastOp << "\n";
}

/// One function's report. Ops are walked in program order; a semantic barrier
/// closes the current region. The gap/cpu classes do not change what an op
/// touches, so the gather-scatter mode is irrelevant here.
void reportFunc(func::FuncOp func, bool verbose, int64_t capacity) {
  if (func.isExternal())
    return;

  int64_t unknown = 0;
  int64_t unmodeled = 0;
  int64_t opIndex = 0;
  SmallVector<Range, 32> ranges;
  DenseMap<std::pair<int64_t, int64_t>, unsigned> rangeIds;
  SmallVector<int64_t, 4> unknownOps;
  SmallVector<Region, 16> regions;
  int64_t regionStart = 0;

  auto closeRegion = [&](int64_t endOp) {
    if (endOp < regionStart)
      return;
    regions.push_back({regionStart, endOp});
  };

  for (Block &block : func.getBody()) {
    for (Operation &op : block.getOperations()) {
      int64_t index = opIndex++;
      int64_t before = unknown;
      OpAccess access = analyzeOp(&op, /*gatherScatterAsync=*/false, unknown);
      if (unknown > before)
        unknownOps.push_back(index);

      if (access.semanticBarrier) {
        closeRegion(index - 1);
        regionStart = index + 1;
        continue;
      }
      if (!access.data) {
        if (op.getDialect() && op.getDialect()->getNamespace() == "tx81" &&
            !isa<tx81::ProgramIdOp>(&op))
          ++unmodeled;
        continue;
      }
      for (const Access &spmAccess : access.spm) {
        if (spmAccess.bytes <= 0)
          continue;
        auto key = std::make_pair(spmAccess.addr, spmAccess.bytes);
        auto found = rangeIds.find(key);
        if (found == rangeIds.end()) {
          rangeIds[key] = ranges.size();
          ranges.push_back(
              {spmAccess.addr - kSpmBase, spmAccess.bytes, index, index});
          continue;
        }
        ranges[found->second].lastOp = index;
      }
    }
  }
  closeRegion(opIndex - 1);

  int64_t high = 0;
  for (const Range &range : ranges)
    high = std::max(high, range.addr + range.bytes);

  int64_t peakUnion = 0;
  int64_t peakUnionRegion = -1;
  for (auto [number, region] : llvm::enumerate(regions)) {
    RegionStats stats = measure(region, ranges, unknownOps);
    if (stats.liveUnion > peakUnion) {
      peakUnion = stats.liveUnion;
      peakUnionRegion = number;
    }
    if (verbose)
      printRegion(number, region, stats, ranges);
  }

  llvm::errs() << "[tx81-spm] func @" << func.getSymName()
               << ": capacity=" << capacity << " high=" << high
               << " free=" << (capacity - high) << " regions=" << regions.size()
               << " unknown=" << unknown << " unmodeled=" << unmodeled << "\n";
  if (peakUnionRegion < 0) {
    llvm::errs() << "[tx81-spm]   no SPM access\n";
    return;
  }
  RegionStats peak = measure(regions[peakUnionRegion], ranges, unknownOps);
  llvm::errs() << "[tx81-spm]   peak region " << peakUnionRegion << " [ops "
               << regions[peakUnionRegion].firstOp << ".."
               << regions[peakUnionRegion].lastOp << "]: live=" << peak.ranges
               << " sum=" << peak.liveSum << " union=" << peak.liveUnion
               << " span=" << peak.span << " holes=" << peak.holes()
               << " incomplete=" << (peak.incomplete ? 1 : 0) << "\n";
  // `sum` over-counts when one op's scratch range is nested in another's
  // (same base, different size), so only the union-based number is reported
  // as the recoverable slack.
  llvm::errs() << "[tx81-spm]   slack: upper=" << (high - peakUnion)
               << " (high - peak union; the most a second-pass compaction can"
                  " recover)\n";
}

class Tx81SpmSlackPass
    : public PassWrapper<Tx81SpmSlackPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Tx81SpmSlackPass)

  Tx81SpmSlackPass() = default;
  Tx81SpmSlackPass(const Tx81SpmSlackPass &other) : PassWrapper(other) {}

  StringRef getArgument() const final { return "tx81-spm-slack"; }
  StringRef getDescription() const final {
    return "Report the SPM live-set lower bound and placement slack";
  }

  void runOnOperation() override {
    for (func::FuncOp func : getOperation().getOps<func::FuncOp>())
      reportFunc(func, verbose, capacity);
  }

  Option<bool> verbose{*this, "verbose",
                       llvm::cl::desc("Print every barrier-delimited region"),
                       llvm::cl::init(false)};
  Option<int64_t> capacity{
      *this, "capacity", llvm::cl::desc("SPM bytes available to the allocator"),
      llvm::cl::init(kSpmAllocatableBytes)};
};

} // namespace

namespace mlir::tx81 {

std::unique_ptr<Pass> createTx81SpmSlackPass() {
  return std::make_unique<Tx81SpmSlackPass>();
}

void registerTx81SpmSlackPasses() { PassRegistration<Tx81SpmSlackPass>(); }

} // namespace mlir::tx81
