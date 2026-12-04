// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- TileBuilder.h - C++ builder for the xta dialect --*- C++ -*-===//

#ifndef TILE_BUILDER_H
#define TILE_BUILDER_H

#include "XtaDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/PassManager.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mlir::xta {

/// Owns one MLIR context and module and exposes typed xta construction
/// methods. Value handles are indices into an internal value table so they can
/// cross the Python boundary without exposing MLIR objects from a different
/// shared library.
class TileBuilder {
public:
  using ValueHandle = int64_t;
  static constexpr ValueHandle kInvalid = -1;

  TileBuilder();

  /// Adds a kernel buffer parameter (a TIR global buffer) as a memref function
  /// argument. The argument is appended after the existing parameters and its
  /// handle can be used by copy, fill, and later tile operations.
  ValueHandle bufferParam(llvm::ArrayRef<int64_t> shape, Type elementType);

  /// Adds a scalar kernel parameter as a function argument.
  ValueHandle scalarParam(Type type);

  ValueHandle programId(int32_t axis);
  ValueHandle alloc(llvm::ArrayRef<int64_t> shape, Type elementType,
                    MemorySpace memorySpace, int64_t alignment,
                    llvm::StringRef layoutKind);
  void copy(ValueHandle src, ValueHandle dst, llvm::StringRef layoutKind);
  /// Builds an i64 linear index: ``constant + sum(term.value * coefficient)``.
  /// ``term`` handles may be i32 program ids or i64 indices.
  ValueHandle
  indexLinear(int64_t constant,
              llvm::ArrayRef<std::pair<ValueHandle, int64_t>> terms);

  /// Divides an index value by a positive constant. The value is a trip count
  /// or an extent, so it is non-negative and truncation equals floor division.
  ValueHandle indexDiv(ValueHandle value, int64_t divisor);
  /// Remainder of a non-negative index value by a positive constant.
  ValueHandle indexMod(ValueHandle value, int64_t divisor);

  /// Opens a run-time `xta.loop` that executes its body *upper* times and
  /// returns the i64 induction variable. Close it with `loopEnd`; nesting is
  /// supported. A constant trip count is unrolled by the emitter instead.
  ValueHandle loopBegin(ValueHandle upper);
  void loopEnd();

  /// Compares two integer index values and returns an i1. `kind` is one of
  /// eq/ne/lt/le/gt/ge and uses signed comparison.
  ValueHandle compareInt(ValueHandle lhs, ValueHandle rhs,
                         llvm::StringRef kind);
  ValueHandle boolAnd(ValueHandle lhs, ValueHandle rhs);
  ValueHandle boolOr(ValueHandle lhs, ValueHandle rhs);
  ValueHandle boolNot(ValueHandle value);

  /// Opens an `scf.if` whose condition is an i1 handle. `withElse` reserves
  /// the else region; call `elseBegin` to fill it and `ifEnd` to close.
  /// Nesting with loops and other branches is supported.
  void ifBegin(ValueHandle condition, bool withElse);
  void elseBegin();
  void ifEnd();

  /// Copies a rectangular region (``extents``) starting at the flat element
  /// offsets. One side is contiguous, the other carries ``src/dstStrides``.
  void copyTile(ValueHandle src, ValueHandle dst, ValueHandle srcOffset,
                ValueHandle dstOffset, llvm::ArrayRef<int64_t> extents,
                llvm::ArrayRef<int64_t> srcStrides,
                llvm::ArrayRef<int64_t> dstStrides, llvm::StringRef layoutKind);

  /// Copies *count* contiguous elements, a run-time i32 value, between one SPM
  /// side and one global side, starting at the flat element offsets.
  void copy1d(ValueHandle src, ValueHandle dst, ValueHandle srcOffset,
              ValueHandle dstOffset, ValueHandle count,
              llvm::StringRef layoutKind);

  /// Reads one integer element on the RISC-V CPU and returns it as i64.
  ValueHandle loadScalar(ValueHandle src, ValueHandle offset, bool shared);

  /// Signed minimum/maximum of two index values.
  ValueHandle indexMin(ValueHandle lhs, ValueHandle rhs);
  ValueHandle indexMax(ValueHandle lhs, ValueHandle rhs);
  void fill(ValueHandle dst, double value);
  void elementwise(llvm::ArrayRef<ValueHandle> inputs, ValueHandle output,
                   ElementwiseKind op, BroadcastKind broadcast,
                   std::optional<double> value = std::nullopt,
                   llvm::ArrayRef<int64_t> axes = {});
  void pad(ValueHandle src, ValueHandle dst, int64_t inner,
           std::optional<double> fill = std::nullopt);
  void unary(ValueHandle input, ValueHandle output, UnaryKind op);
  void reduce(ValueHandle src, ValueHandle dst, ReduceKind kind, int32_t axis);
  void cumsum(ValueHandle src, ValueHandle dst, int32_t axis, bool reverse);
  void atomic(ValueHandle src, ValueHandle dst, AtomicKind kind);
  void select(ValueHandle condition, ValueHandle trueValue,
              ValueHandle falseValue, ValueHandle output);
  void gemm(ValueHandle srcA, ValueHandle srcB, ValueHandle dst, int64_t m,
            int64_t n, int64_t k, bool transposeA, bool transposeB,
            bool accumulate, bool cPrime = true, bool cDrain = true);
  void sync();

  std::string print();
  std::string verifyAndPrint();
  std::string runPipeline(const std::vector<std::string> &passes);

  MLIRContext &getContext() { return context; }

private:
  void ensureTerminator();
  ValueHandle addValue(Value value);
  ValueHandle addArgument(Type type);
  Value value(ValueHandle handle) const;

  MLIRContext context;
  OwningOpRef<ModuleOp> module;
  OpBuilder builder;
  func::FuncOp function;
  std::vector<Value> values;
  // Open `xta.loop` bodies, innermost last, with the insertion point to
  // restore when each one closes.
  std::vector<std::pair<LoopOp, OpBuilder::InsertPoint>> loopStack;
  // Open `scf.if` regions, innermost last, with the insertion point to
  // restore when each one closes.
  std::vector<std::pair<scf::IfOp, OpBuilder::InsertPoint>> ifStack;
};

} // namespace mlir::xta

#endif // TILE_BUILDER_H
