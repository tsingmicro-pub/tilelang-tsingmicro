# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

add_executable(xta-dialect-test XtaDialectTest.cpp)
target_link_libraries(xta-dialect-test PRIVATE
  XtaDialect
  MLIRFuncDialect
)
