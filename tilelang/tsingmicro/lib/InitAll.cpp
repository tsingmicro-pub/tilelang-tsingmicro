// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#include "tx81/InitAll.h"

#include "XtaDialect.h"
#include "tx81/Analysis/SpmSlack.h"
#include "tx81/Conversion/Tx81ToLLVM/Tx81ToLLVM.h"
#include "tx81/Conversion/XtaToTx81/XtaToTx81.h"
#include "tx81/Dialect/IR/Tx81Dialect.h"
#include "tx81/Transforms/InsertBarrier.h"
#include "xta/Conversion/XtaToCpu/XtaToCpu.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

using namespace mlir;

void mlir::tsm::registerAllDialects(DialectRegistry &registry) {
  registry.insert<arith::ArithDialect, func::FuncDialect, scf::SCFDialect,
                  memref::MemRefDialect, math::MathDialect, LLVM::LLVMDialect,
                  tx81::Tx81Dialect, xta::XtaDialect>();
}

void mlir::tsm::registerAllPasses() {
  tx81::registerTx81InsertBarrierPasses();
  tx81::registerTx81SpmSlackPasses();
  tx81::registerTx81ToLLVMPasses();
  tx81::registerXtaSpmAllocatePasses();
  tx81::registerXtaToTx81Passes();
  xta::registerXtaToCpuPasses();
}

std::string mlir::tsm::cliPassArgToPipeline(llvm::StringRef cliArg) {
  llvm::StringRef pass = cliArg;
  if (pass.consume_front("--")) {
    // CLI form from device_passes() / tsm-opt argv.
  }
  auto eq = pass.find('=');
  if (eq == llvm::StringRef::npos)
    return pass.str();
  return (pass.take_front(eq) + "{" + pass.drop_front(eq + 1) + "}").str();
}
