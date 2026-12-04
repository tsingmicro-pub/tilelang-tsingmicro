// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

module {
  func.func @copy(%args: i64) {
    %base = llvm.inttoptr %args : i64 to !llvm.ptr
    %p0 = llvm.getelementptr %base[0] : (!llvm.ptr) -> !llvm.ptr, i64
    %src = llvm.load %p0 : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %base[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %dst = llvm.load %p1 : !llvm.ptr -> i64
    %spm = arith.constant 65536 : i64
    %c16 = arith.constant 16 : i32
    tx81.rdma1d %src, %spm, %c16 {fmt = 5 : i32} : i64, i64, i32
    tx81.barrier
    tx81.wdma1d %spm, %dst, %c16 {fmt = 5 : i32} : i64, i64, i32
    tx81.barrier
    return
  }
}
