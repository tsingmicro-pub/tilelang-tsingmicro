# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

pybind11_add_module(tilelang_tsm_exchange
  TsmIR.cpp
  RunMlirPipeline.cpp
)

target_link_libraries(tilelang_tsm_exchange PRIVATE
  TileBuilder
  XtaDialect
  TsmInitAll
  MLIRArithDialect
  MLIRFuncDialect
  MLIRSCFDialect
  MLIRMemRefDialect
  MLIRMathDialect
  MLIRLLVMDialect
  MLIRIR
  MLIRPass
  MLIRParser
  MLIRTransforms
)

target_include_directories(tilelang_tsm_exchange PRIVATE
  ${TSM_TX81_SOURCE_DIR}/include
  ${TSM_TX81_BINARY_DIR}/include
)

# LLVM/MLIR are built without RTTI; only the binding translation unit needs it.
target_compile_options(tilelang_tsm_exchange PRIVATE -frtti)

target_link_options(tilelang_tsm_exchange PRIVATE
  -Wl,-Bsymbolic-functions
  -Wl,--exclude-libs,ALL
)

if(NOT TSM_MLIR_STANDALONE)
  set_target_properties(tilelang_tsm_exchange PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  )
  install(TARGETS tilelang_tsm_exchange
          LIBRARY DESTINATION tilelang/lib
          RUNTIME DESTINATION tilelang/lib
          ARCHIVE DESTINATION tilelang/lib)
endif()
