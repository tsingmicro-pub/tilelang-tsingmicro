# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

add_library(TileBuilder STATIC TileBuilder.cpp)
set_target_properties(TileBuilder PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_link_libraries(TileBuilder PUBLIC
  XtaDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRSCFDialect
  MLIRIR
  MLIRPass
  MLIRParser
)

target_include_directories(TileBuilder PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
)
