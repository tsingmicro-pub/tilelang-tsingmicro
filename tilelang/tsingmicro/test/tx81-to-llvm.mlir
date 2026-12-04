// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

// RUN: tsm-opt %s --tx81-to-llvm | FileCheck %s


module {
  func.func @kernel(%dst: i64, %src: i64, %count: i32, %value: i32) {
    // CHECK: llvm.call @__Barrier
    tx81.barrier
    // CHECK: llvm.call @__Memset
    tx81.memset %dst, %value, %count {fmt = 5 : i32} : i64, i32, i32
    // CHECK: llvm.call @__Memcpy
    tx81.memcpy %src, %dst, %count {fmt = 5 : i32} : i64, i64, i32
    // CHECK: llvm.call @__Rdma1d
    tx81.rdma1d %src, %dst, %count {fmt = 5 : i32} : i64, i64, i32
    // CHECK: llvm.call @__Wdma1d
    tx81.wdma1d %src, %dst, %count {fmt = 5 : i32} : i64, i64, i32
    // CHECK: llvm.call @__get_pid
    %pid = tx81.program_id {axis = 0 : i32} : i32
    // CHECK: llvm.call @__AbsVV
    tx81.absvv %src, %dst, %count {fmt = 5 : i32} : i64, i64, i32
    // CHECK: llvm.call @__SqrtVV
    tx81.sqrtvv %src, %dst, %count {fmt = 5 : i32} : i64, i64, i32
    // CHECK: llvm.call @__RsqrtVV
    tx81.rsqrtvv %src, %dst, %count {fmt = 5 : i32} : i64, i64, i32
    // CHECK: llvm.call @__ChannelNorm
    tx81.channel_norm %src, %dst {shape = [1, 1, 16, 128], c0_align = 0 : i32, bit_width = 16 : i32} : i64, i64
    // CHECK: llvm.call @__DechannelNorm
    tx81.dechannel_norm %src, %dst {shape = [1, 1, 16, 128], c0_align = 0 : i32, bit_width = 32 : i32} : i64, i64
    return
  }
}

// CHECK-DAG: llvm.func @__Barrier
// CHECK-DAG: llvm.func @__Memset
// CHECK-DAG: llvm.func @__Memcpy
// CHECK-DAG: llvm.func @__Rdma1d
// CHECK-DAG: llvm.func @__Wdma1d
// CHECK-DAG: llvm.func @__get_pid
// CHECK-DAG: llvm.func @__AbsVV
// CHECK-DAG: llvm.func @__SqrtVV
// CHECK-DAG: llvm.func @__RsqrtVV
// CHECK-DAG: llvm.func @__ChannelNorm
// CHECK-DAG: llvm.func @__DechannelNorm
