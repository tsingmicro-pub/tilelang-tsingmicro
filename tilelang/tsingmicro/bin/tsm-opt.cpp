// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- tsm-opt.cpp - Minimal TSM optimizer driver -----------------------===//
//
// Debug/FileCheck driver. Dialect and pass registration must stay identical
// to the in-process JIT path (tilelang_tsm_exchange.run_mlir_pipeline) via
// mlir::tsm::registerAllDialects / registerAllPasses.
//
//===----------------------------------------------------------------------===//

#include "tx81/InitAll.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  mlir::tsm::registerAllDialects(registry);
  mlir::tsm::registerAllPasses();
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "TSM optimizer\n", registry));
}
