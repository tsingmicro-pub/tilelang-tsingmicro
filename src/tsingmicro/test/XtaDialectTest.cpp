// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- XtaDialectTest.cpp - Minimal T0 dialect smoke test ---*- C++
//-*-===//

#include "XtaDialect.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mlir::xta;

int main() {
  MLIRContext context;
  context.loadDialect<XtaDialect, func::FuncDialect>();

  OpBuilder builder(&context);
  auto module = ModuleOp::create(builder.getUnknownLoc());
  builder.setInsertionPointToStart(module.getBody());

  auto func = builder.create<func::FuncOp>(builder.getUnknownLoc(), "kernel",
                                           builder.getFunctionType({}, {}));
  auto *entry = func.addEntryBlock();
  builder.setInsertionPointToStart(entry);

  auto pid = builder.create<ProgramIdOp>(builder.getUnknownLoc(),
                                         builder.getI32Type(), 0);
  (void)pid;

  auto elemType = builder.getF32Type();
  auto memrefType = MemRefType::get({16}, elemType);
  auto sharedSpace = MemorySpaceAttr::get(&context, MemorySpace::Shared);
  auto layout = LayoutAttr::get(&context, builder.getStringAttr("row_major"));

  auto src =
      builder.create<AllocOp>(builder.getUnknownLoc(), memrefType, sharedSpace,
                              builder.getI64IntegerAttr(256), layout);
  auto dst =
      builder.create<AllocOp>(builder.getUnknownLoc(), memrefType, sharedSpace,
                              builder.getI64IntegerAttr(256), layout);

  builder.create<CopyOp>(builder.getUnknownLoc(), src.getResult(),
                         dst.getResult(), layout);

  // A comparison reads narrow float operands and writes its 1.0/0.0 mask into
  // an f32 buffer.
  auto halfType = MemRefType::get({16}, builder.getF16Type());
  auto half =
      builder.create<AllocOp>(builder.getUnknownLoc(), halfType, sharedSpace,
                              builder.getI64IntegerAttr(256), layout);
  builder.create<ElementwiseOp>(
      builder.getUnknownLoc(), ValueRange{half.getResult(), src.getResult()},
      dst.getResult(), ElementwiseKindAttr::get(&context, ElementwiseKind::Gt),
      BroadcastKindAttr::get(&context, BroadcastKind::None), Attribute(),
      DenseI64ArrayAttr());

  builder.create<SyncOp>(builder.getUnknownLoc());
  builder.create<func::ReturnOp>(builder.getUnknownLoc());

  if (failed(verify(module.getOperation()))) {
    llvm::errs() << "xta dialect verification failed\n";
    return 1;
  }

  module->print(llvm::outs());
  llvm::outs() << "\n";
  return 0;
}
