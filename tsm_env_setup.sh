#!/bin/bash
BASE_PATH=/login_home/chengwei/workspace/gerrit
export TX8_DEPS_ROOT=$BASE_PATH/tx81_deps
export LLVM_SYSPATH=$BASE_PATH/llvm-22
export LLVM_BINARY_DIR=${LLVM_SYSPATH}/bin
export PYTHONPATH=${LLVM_SYSPATH}/python_packages/mlir_core:$PYTHONPATH
