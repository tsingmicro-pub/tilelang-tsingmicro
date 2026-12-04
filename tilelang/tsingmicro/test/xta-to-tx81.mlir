// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

// RUN: tsm-opt %s --xta-spm-allocate --xta-to-tx81 --tx81-to-llvm | FileCheck %s

// CHECK: llvm.call @__Memset
// CHECK: llvm.call @__Memcpy
// CHECK: llvm.call @__Barrier
// CHECK: llvm.call @__get_pid
// CHECK: llvm.call @__Rdma1d
// CHECK: llvm.call @__Wdma1d
// CHECK: llvm.call @__AbsVV
// CHECK: llvm.call @__SqrtVV
// CHECK: llvm.call @__RsqrtVV

// CHECK-LABEL: func.func @kernel_args
// CHECK-SAME: (%arg0: i64)
// CHECK: llvm.inttoptr
// CHECK: llvm.getelementptr
// CHECK: llvm.load
// CHECK: llvm.call @__Rdma1d
// CHECK: llvm.call @__Wdma1d

module {
  func.func @kernel() {
    %a = xta.alloc {alignment = 64 : i64, layout = #xta.layout<"row_major">, memory_space = 1 : i32} : memref<16xf32>
    %b = xta.alloc {alignment = 64 : i64, layout = #xta.layout<"row_major">, memory_space = 1 : i32} : memref<16xf32>
    %c = arith.constant 0.000000e+00 : f32
    xta.fill %a, %c : memref<16xf32>, f32
    xta.copy %a, %b : memref<16xf32> to memref<16xf32>
    xta.sync
    %pid = xta.program_id {axis = 0 : i32} : i32
    return
  }

  func.func @dma() {
    %global = xta.alloc {alignment = 64 : i64, layout = #xta.layout<"row_major">, memory_space = 0 : i32} : memref<16xf32>
    %shared = xta.alloc {alignment = 64 : i64, layout = #xta.layout<"row_major">, memory_space = 1 : i32} : memref<16xf32>
    xta.copy %global, %shared : memref<16xf32> to memref<16xf32>
    xta.copy %shared, %global : memref<16xf32> to memref<16xf32>
    return
  }

  func.func @unary() {
    %a = xta.alloc {alignment = 64 : i64, layout = #xta.layout<"row_major">, memory_space = 1 : i32} : memref<16xf32>
    %b = xta.alloc {alignment = 64 : i64, layout = #xta.layout<"row_major">, memory_space = 1 : i32} : memref<16xf32>
    xta.unary %a, %b {op = 0 : i32} : memref<16xf32> -> memref<16xf32>
    xta.unary %a, %b {op = 1 : i32} : memref<16xf32> -> memref<16xf32>
    xta.unary %a, %b {op = 2 : i32} : memref<16xf32> -> memref<16xf32>
    return
  }

  func.func @kernel_args(%A: memref<16xf32>, %B: memref<16xf32>) {
    %shared = xta.alloc {alignment = 64 : i64, layout = #xta.layout<"row_major">, memory_space = 1 : i32} : memref<16xf32>
    xta.copy %A, %shared : memref<16xf32> to memref<16xf32>
    xta.copy %shared, %B : memref<16xf32> to memref<16xf32>
    return
  }
}

// CHECK-DAG: llvm.func @__Memset
// CHECK-DAG: llvm.func @__Memcpy
// CHECK-DAG: llvm.func @__Barrier
// CHECK-DAG: llvm.func @__get_pid
// CHECK-DAG: llvm.func @__Rdma1d
// CHECK-DAG: llvm.func @__Wdma1d
// CHECK-DAG: llvm.func @__AbsVV
// CHECK-DAG: llvm.func @__SqrtVV
// CHECK-DAG: llvm.func @__RsqrtVV
