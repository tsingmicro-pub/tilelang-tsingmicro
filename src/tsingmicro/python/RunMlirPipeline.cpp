// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#include "RunMlirPipeline.h"

#include "tx81/InitAll.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <mutex>
#include <stdexcept>

using namespace mlir;

namespace mlir::xta {
namespace {

void registerSharedPipelineOnce() {
  static std::once_flag once;
  std::call_once(once, [] { tsm::registerAllPasses(); });
}

} // namespace

std::string runMlirPipeline(const std::string &moduleText,
                            const std::vector<std::string> &passes) {
  registerSharedPipelineOnce();

  DialectRegistry registry;
  tsm::registerAllDialects(registry);

  MLIRContext context(registry);
  context.loadAllAvailableDialects();

  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(llvm::MemoryBuffer::getMemBuffer(
                                   moduleText, /*BufferName=*/"kernel.mlir"),
                               SMLoc());
  SourceMgrDiagnosticHandler diagHandler(sourceMgr, &context);

  OwningOpRef<ModuleOp> module =
      parseSourceString<ModuleOp>(moduleText, ParserConfig(&context));
  if (!module)
    throw std::runtime_error(
        "tilelang_tsm_exchange: failed to parse MLIR module");

  PassManager passManager(&context);
  passManager.enableVerifier(true);
  for (const auto &pass : passes) {
    // Same CLI spelling as tsm-opt argv / device_passes(); convert once here.
    std::string normalized = tsm::cliPassArgToPipeline(pass);
    if (failed(parsePassPipeline(normalized, passManager)))
      throw std::runtime_error(
          "tilelang_tsm_exchange: cannot parse pass pipeline: " + pass +
          " (normalized: " + normalized + ")");
  }
  if (failed(passManager.run(module->getOperation())))
    throw std::runtime_error("tilelang_tsm_exchange: pass pipeline failed");

  std::string text;
  llvm::raw_string_ostream os(text);
  module->print(os);
  return text;
}

} // namespace mlir::xta
