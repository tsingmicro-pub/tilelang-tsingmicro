// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#ifndef TSM_RUN_MLIR_PIPELINE_H
#define TSM_RUN_MLIR_PIPELINE_H

#include <string>
#include <vector>

namespace mlir::xta {

/// Parse *moduleText*, run the TX81 dialect pass list, and return the printed
/// module. Pass strings may use the tsm-opt CLI form (``--name`` or
/// ``--name=opts``); they are normalized for ``parsePassPipeline``.
std::string runMlirPipeline(const std::string &moduleText,
                            const std::vector<std::string> &passes);

} // namespace mlir::xta

#endif // TSM_RUN_MLIR_PIPELINE_H
