# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

add_mlir_tool(tsm-opt tsm-opt.cpp)

target_link_libraries(tsm-opt PRIVATE
  TsmInitAll
  MLIROptLib
  MLIRTransforms
)
