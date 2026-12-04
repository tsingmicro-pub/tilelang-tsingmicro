// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#ifndef TX81_INIT_ALL_H
#define TX81_INIT_ALL_H

#include "mlir/IR/DialectRegistry.h"

#include "llvm/ADT/StringRef.h"

#include <string>

namespace mlir::tsm {

/// Register every dialect that ``tsm-opt`` and the in-process JIT pipeline
/// accept. Keep this the only dialect registration site for both drivers.
void registerAllDialects(DialectRegistry &registry);

/// Register every TX81/xta pass that ``tsm-opt`` and the in-process JIT
/// pipeline expose. Keep this the only pass registration site for both.
void registerAllPasses();

/// Convert one ``tsm-opt`` CLI pass argument (``--name`` or ``--name=opts``)
/// into a ``parsePassPipeline`` fragment (``name`` or ``name{opts}``).
/// Both drivers must use this helper so option spelling cannot drift.
std::string cliPassArgToPipeline(llvm::StringRef cliArg);

} // namespace mlir::tsm

#endif // TX81_INIT_ALL_H
