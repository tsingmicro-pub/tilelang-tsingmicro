// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- XtaToCpu.h - xta to host MLIR lowering (second-backend spike) -----===//
//
// Lowers the backend-neutral xta tile interface to host memref/SCF/arith/math
// operations. It exists to prove that a second backend can consume the same
// xta IR as the TX81 backend; it is not a production CPU backend.
//
//===----------------------------------------------------------------------===//

#ifndef XTA_CONVERSION_XTATOCPU_XTATOCPU_H
#define XTA_CONVERSION_XTATOCPU_XTATOCPU_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir::xta {

std::unique_ptr<Pass> createXtaToCpuPass();
void registerXtaToCpuPasses();

} // namespace mlir::xta

#endif // XTA_CONVERSION_XTATOCPU_XTATOCPU_H
