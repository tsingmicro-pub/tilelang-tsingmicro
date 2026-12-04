# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

import os

import pytest

import tilelang
import tilelang.language as T


@T.prim_func
def add_kernel(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        b = T.alloc_shared((16,), T.float32)
        c = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i in T.Parallel(16):
            c[i] = a[i] + b[i]
        T.copy(c, C)


@T.prim_func
def add_global_kernel(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        for i in T.Parallel(16):
            C[i] = A[i] + B[i]


@T.prim_func
def alias_global_kernel(
    A: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        for i in T.Parallel(16):
            C[i] = C[i] + A[i]


@T.prim_func
def multi_store_global_kernel(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
    D: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        for i in T.Parallel(16):
            C[i] = A[i] + B[i]
            D[i] = A[i] * 2.0


@T.prim_func
def multi_alias_global_kernel(
    A: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
    D: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        for i in T.Parallel(16):
            C[i] = C[i] + A[i]
            D[i] = C[i] * 2.0


@T.prim_func
def broadcast_global_kernel(
    A: T.Tensor((4, 8), T.float32),
    B: T.Tensor((4,), T.float32),
    C: T.Tensor((4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        for i, j in T.Parallel(4, 8):
            C[i, j] = A[i, j] + B[i]


@T.prim_func
def cross_parallel_global_kernel(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
    D: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        for i in T.Parallel(16):
            C[i] = A[i] + B[i]
        for i in T.Parallel(16):
            D[i] = C[i] * 2.0


@T.prim_func
def copy_then_parallel_global_kernel(
    A: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        for i in T.Parallel(16):
            C[i] = A[i] * 2.0


@T.prim_func
def mul_scalar_kernel(
    A: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        c = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        for i in T.Parallel(16):
            c[i] = a[i] * 2.0
        T.copy(c, C)


@T.prim_func
def inner_kernel(
    A: T.Tensor((4, 8), T.float32),
    B: T.Tensor((8,), T.float32),
    C: T.Tensor((4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        b = T.alloc_shared((8,), T.float32)
        c = T.alloc_shared((4, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j in T.Parallel(4, 8):
            c[i, j] = a[i, j] + b[j]
        T.copy(c, C)


@T.prim_func
def outer_kernel(
    A: T.Tensor((4, 8), T.float32),
    B: T.Tensor((4,), T.float32),
    C: T.Tensor((4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        b = T.alloc_shared((4,), T.float32)
        c = T.alloc_shared((4, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j in T.Parallel(4, 8):
            c[i, j] = a[i, j] + b[i]
        T.copy(c, C)


@T.prim_func
def outer_param_kernel(
    A: T.Tensor((4, 8), T.float32),
    B: T.Tensor((4,), T.float32),
    C: T.Tensor((4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        c = T.alloc_shared((4, 8), T.float32)
        T.copy(A, a)
        # B is a kernel parameter (DDR); the vector op reads SPM only.
        for i, j in T.Parallel(4, 8):
            c[i, j] = a[i, j] + B[i]
        T.copy(c, C)


@T.prim_func
def select_param_kernel(
    A: T.Tensor((4, 8), T.float32),
    IDX: T.Tensor((4,), T.float32),
    C: T.Tensor((4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        c = T.alloc_shared((4, 8), T.float32)
        T.copy(A, a)
        # The predicate's per-row scalar is a kernel parameter (top-k's chosen id).
        for i, j in T.Parallel(4, 8):
            c[i, j] = T.if_then_else(T.cast(j, "float32") == IDX[i], -1.0, a[i, j])
        T.copy(c, C)


@T.prim_func
def inner_rank3_kernel(
    A: T.Tensor((2, 4, 8), T.float32),
    B: T.Tensor((8,), T.float32),
    C: T.Tensor((2, 4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 4, 8), T.float32)
        b = T.alloc_shared((8,), T.float32)
        c = T.alloc_shared((2, 4, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k in T.Parallel(2, 4, 8):
            c[i, j, k] = a[i, j, k] + b[k]
        T.copy(c, C)


@T.prim_func
def inner_rank3_2d_kernel(
    A: T.Tensor((2, 4, 8), T.float32),
    B: T.Tensor((4, 8), T.float32),
    C: T.Tensor((2, 4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 4, 8), T.float32)
        b = T.alloc_shared((4, 8), T.float32)
        c = T.alloc_shared((2, 4, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k in T.Parallel(2, 4, 8):
            c[i, j, k] = a[i, j, k] + b[j, k]
        T.copy(c, C)


@T.prim_func
def outer_rank3_kernel(
    A: T.Tensor((2, 4, 8), T.float32),
    B: T.Tensor((2,), T.float32),
    C: T.Tensor((2, 4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 4, 8), T.float32)
        b = T.alloc_shared((2,), T.float32)
        c = T.alloc_shared((2, 4, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k in T.Parallel(2, 4, 8):
            c[i, j, k] = a[i, j, k] + b[i]
        T.copy(c, C)


@T.prim_func
def outer_rank3_2d_kernel(
    A: T.Tensor((2, 4, 8), T.float32),
    B: T.Tensor((2, 4), T.float32),
    C: T.Tensor((2, 4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 4, 8), T.float32)
        b = T.alloc_shared((2, 4), T.float32)
        c = T.alloc_shared((2, 4, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k in T.Parallel(2, 4, 8):
            c[i, j, k] = a[i, j, k] + b[i, j]
        T.copy(c, C)


@T.prim_func
def middle_rank3_kernel(
    A: T.Tensor((2, 4, 8), T.float32),
    B: T.Tensor((4,), T.float32),
    C: T.Tensor((2, 4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 4, 8), T.float32)
        b = T.alloc_shared((4,), T.float32)
        c = T.alloc_shared((2, 4, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k in T.Parallel(2, 4, 8):
            c[i, j, k] = a[i, j, k] + b[j]
        T.copy(c, C)


@T.prim_func
def middle_rank4_2d_kernel(
    A: T.Tensor((2, 4, 8, 16), T.float32),
    B: T.Tensor((4, 8), T.float32),
    C: T.Tensor((2, 4, 8, 16), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 4, 8, 16), T.float32)
        b = T.alloc_shared((4, 8), T.float32)
        c = T.alloc_shared((2, 4, 8, 16), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k, l in T.Parallel(2, 4, 8, 16):
            c[i, j, k, l] = a[i, j, k, l] + b[j, k]
        T.copy(c, C)


@T.prim_func
def middle_rank3_i32_kernel(
    A: T.Tensor((2, 4, 8), T.int32),
    B: T.Tensor((4,), T.int32),
    C: T.Tensor((2, 4, 8), T.int32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 4, 8), T.int32)
        b = T.alloc_shared((4,), T.int32)
        c = T.alloc_shared((2, 4, 8), T.int32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k in T.Parallel(2, 4, 8):
            c[i, j, k] = a[i, j, k] + b[j]
        T.copy(c, C)


@T.prim_func
def inner_rank3_i32_kernel(
    A: T.Tensor((2, 4, 8), T.int32),
    B: T.Tensor((4, 8), T.int32),
    C: T.Tensor((2, 4, 8), T.int32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 4, 8), T.int32)
        b = T.alloc_shared((4, 8), T.int32)
        c = T.alloc_shared((2, 4, 8), T.int32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k in T.Parallel(2, 4, 8):
            c[i, j, k] = a[i, j, k] + b[j, k]
        T.copy(c, C)


@T.prim_func
def outer_rank3_i32_kernel(
    A: T.Tensor((2, 4, 8), T.int32),
    B: T.Tensor((2, 4), T.int32),
    C: T.Tensor((2, 4, 8), T.int32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 4, 8), T.int32)
        b = T.alloc_shared((2, 4), T.int32)
        c = T.alloc_shared((2, 4, 8), T.int32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k in T.Parallel(2, 4, 8):
            c[i, j, k] = a[i, j, k] + b[i, j]
        T.copy(c, C)


@T.prim_func
def mul_scalar_i32_kernel(
    A: T.Tensor((16,), T.int32),
    C: T.Tensor((16,), T.int32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.int32)
        c = T.alloc_shared((16,), T.int32)
        T.copy(A, a)
        for i in T.Parallel(16):
            c[i] = a[i] * 2
        T.copy(c, C)


@T.prim_func
def add_f16_kernel(
    A: T.Tensor((16,), T.float16),
    B: T.Tensor((16,), T.float16),
    C: T.Tensor((16,), T.float16),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float16)
        b = T.alloc_shared((16,), T.float16)
        c = T.alloc_shared((16,), T.float16)
        T.copy(A, a)
        T.copy(B, b)
        for i in T.Parallel(16):
            c[i] = a[i] + b[i]
        T.copy(c, C)


@T.prim_func
def add_bf16_kernel(
    A: T.Tensor((16,), T.bfloat16),
    B: T.Tensor((16,), T.bfloat16),
    C: T.Tensor((16,), T.bfloat16),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.bfloat16)
        b = T.alloc_shared((16,), T.bfloat16)
        c = T.alloc_shared((16,), T.bfloat16)
        T.copy(A, a)
        T.copy(B, b)
        for i in T.Parallel(16):
            c[i] = a[i] + b[i]
        T.copy(c, C)


@T.prim_func
def add_i8_kernel(
    A: T.Tensor((16,), T.int8),
    B: T.Tensor((16,), T.int8),
    C: T.Tensor((16,), T.int8),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.int8)
        b = T.alloc_shared((16,), T.int8)
        c = T.alloc_shared((16,), T.int8)
        T.copy(A, a)
        T.copy(B, b)
        for i in T.Parallel(16):
            c[i] = a[i] + b[i]
        T.copy(c, C)


@T.prim_func
def add_i32_kernel(
    A: T.Tensor((16,), T.int32),
    B: T.Tensor((16,), T.int32),
    C: T.Tensor((16,), T.int32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.int32)
        b = T.alloc_shared((16,), T.int32)
        c = T.alloc_shared((16,), T.int32)
        T.copy(A, a)
        T.copy(B, b)
        for i in T.Parallel(16):
            c[i] = a[i] + b[i]
        T.copy(c, C)


@T.prim_func
def abs_kernel(
    A: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        c = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        for i in T.Parallel(16):
            c[i] = T.abs(a[i])
        T.copy(c, C)


@T.prim_func
def sqrt_kernel(
    A: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        c = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        for i in T.Parallel(16):
            c[i] = T.sqrt(a[i])
        T.copy(c, C)


@T.prim_func
def rsqrt_kernel(
    A: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        c = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        for i in T.Parallel(16):
            c[i] = T.rsqrt(a[i])
        T.copy(c, C)


@T.prim_func
def abs_f16_kernel(
    A: T.Tensor((16,), T.float16),
    C: T.Tensor((16,), T.float16),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float16)
        c = T.alloc_shared((16,), T.float16)
        T.copy(A, a)
        for i in T.Parallel(16):
            c[i] = T.abs(a[i])
        T.copy(c, C)


@T.prim_func
def fused_full_kernel(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        b = T.alloc_shared((16,), T.float32)
        c = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i in T.Parallel(16):
            c[i] = a[i] * 2.0 + b[i]
        T.copy(c, C)


@T.prim_func
def fused_inner_kernel(
    A: T.Tensor((4, 8), T.float32),
    B: T.Tensor((8,), T.float32),
    C: T.Tensor((4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        b = T.alloc_shared((8,), T.float32)
        c = T.alloc_shared((4, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j in T.Parallel(4, 8):
            c[i, j] = a[i, j] * 2.0 + b[j]
        T.copy(c, C)


@T.prim_func
def fused_unary_kernel(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        b = T.alloc_shared((16,), T.float32)
        c = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i in T.Parallel(16):
            c[i] = T.abs(a[i] + b[i])
        T.copy(c, C)


@T.prim_func
def fused_tree_kernel(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        b = T.alloc_shared((16,), T.float32)
        c = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i in T.Parallel(16):
            c[i] = (a[i] + b[i]) * (a[i] - b[i])
        T.copy(c, C)


@T.prim_func
def fused_bcast_scalar_kernel(
    A: T.Tensor((4,), T.float32),
    B: T.Tensor((8,), T.float32),
    C: T.Tensor((4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4,), T.float32)
        b = T.alloc_shared((8,), T.float32)
        c = T.alloc_shared((4, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j in T.Parallel(4, 8):
            c[i, j] = a[i] * 2.0 + b[j]
        T.copy(c, C)


@T.prim_func
def fused_i32_kernel(
    A: T.Tensor((16,), T.int32),
    B: T.Tensor((16,), T.int32),
    C: T.Tensor((16,), T.int32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.int32)
        b = T.alloc_shared((16,), T.int32)
        c = T.alloc_shared((16,), T.int32)
        T.copy(A, a)
        T.copy(B, b)
        for i in T.Parallel(16):
            c[i] = a[i] * 2 + b[i]
        T.copy(c, C)


@T.prim_func
def rank4_inner_kernel(
    A: T.Tensor((2, 3, 4, 8), T.float32),
    B: T.Tensor((4, 8), T.float32),
    C: T.Tensor((2, 3, 4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 3, 4, 8), T.float32)
        b = T.alloc_shared((4, 8), T.float32)
        c = T.alloc_shared((2, 3, 4, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k, l in T.Parallel(2, 3, 4, 8):
            c[i, j, k, l] = a[i, j, k, l] + b[k, l]
        T.copy(c, C)


@T.prim_func
def rank4_outer_kernel(
    A: T.Tensor((2, 3, 4, 8), T.float32),
    B: T.Tensor((2, 3), T.float32),
    C: T.Tensor((2, 3, 4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 3, 4, 8), T.float32)
        b = T.alloc_shared((2, 3), T.float32)
        c = T.alloc_shared((2, 3, 4, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k, l in T.Parallel(2, 3, 4, 8):
            c[i, j, k, l] = a[i, j, k, l] + b[i, j]
        T.copy(c, C)


@T.prim_func
def rank5_inner_kernel(
    A: T.Tensor((2, 2, 2, 3, 8), T.float32),
    B: T.Tensor((8,), T.float32),
    C: T.Tensor((2, 2, 2, 3, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 2, 2, 3, 8), T.float32)
        b = T.alloc_shared((8,), T.float32)
        c = T.alloc_shared((2, 2, 2, 3, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k, l, m in T.Parallel(2, 2, 2, 3, 8):
            c[i, j, k, l, m] = a[i, j, k, l, m] + b[m]
        T.copy(c, C)


@T.prim_func
def rank5_outer_kernel(
    A: T.Tensor((2, 2, 2, 3, 8), T.float32),
    B: T.Tensor((2, 2, 2), T.float32),
    C: T.Tensor((2, 2, 2, 3, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 2, 2, 3, 8), T.float32)
        b = T.alloc_shared((2, 2, 2), T.float32)
        c = T.alloc_shared((2, 2, 2, 3, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k, l, m in T.Parallel(2, 2, 2, 3, 8):
            c[i, j, k, l, m] = a[i, j, k, l, m] + b[i, j, k]
        T.copy(c, C)


@T.prim_func
def tail_odd_inner_kernel(
    A: T.Tensor((3, 5), T.float32),
    B: T.Tensor((5,), T.float32),
    C: T.Tensor((3, 5), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((3, 5), T.float32)
        b = T.alloc_shared((5,), T.float32)
        c = T.alloc_shared((3, 5), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j in T.Parallel(3, 5):
            c[i, j] = a[i, j] + b[j]
        T.copy(c, C)


@T.prim_func
def tail_odd_1d_kernel(
    A: T.Tensor((7,), T.float32),
    B: T.Tensor((7,), T.float32),
    C: T.Tensor((7,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((7,), T.float32)
        b = T.alloc_shared((7,), T.float32)
        c = T.alloc_shared((7,), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i in T.Parallel(7):
            c[i] = a[i] + b[i]
        T.copy(c, C)


def _select_device() -> int | None:
    if not os.environ.get("TXDA_VISIBLE_DEVICES"):
        return None
    try:
        import torch
        import torch_txda  # noqa: F401
    except Exception:
        return None
    if not torch.txda.is_available() or torch.txda.device_count() == 0:
        return None
    try:
        torch.txda.set_device(0)
        probe = torch.zeros(1, dtype=torch.float32, device="txda")
        torch.txda.synchronize()
        del probe
        return 0
    except Exception:
        return None


@pytest.fixture(scope="module")
def txda_device() -> int:
    device = _select_device()
    if device is None:
        pytest.skip("no usable TX81 device; set TXDA_VISIBLE_DEVICES (e.g. 26)")
    return device


def _compile(kernel):
    return tilelang.compile(kernel, target="tx81", execution_backend="txda")


def test_elementwise_add(txda_device: int):
    import torch

    dst = _compile(add_kernel)
    a = torch.arange(16, dtype=torch.float32, device="txda")
    b = torch.full((16,), 10.0, dtype=torch.float32, device="txda")
    c = torch.zeros(16, dtype=torch.float32, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    assert torch.equal(c, a + b)


def test_elementwise_add_global(txda_device: int):
    import torch

    # GPU-style Parallel over global tensors; emitter auto-stages DDR↔SPM.
    dst = _compile(add_global_kernel)
    a = torch.arange(16, dtype=torch.float32, device="txda")
    b = torch.full((16,), 10.0, dtype=torch.float32, device="txda")
    c = torch.zeros(16, dtype=torch.float32, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    assert torch.equal(c, a + b)


def test_elementwise_alias_global(txda_device: int):
    import torch

    dst = _compile(alias_global_kernel)
    a = torch.arange(16, dtype=torch.float32, device="txda")
    c = torch.full((16,), 3.0, dtype=torch.float32, device="txda")
    expected = c + a
    dst(a, c)
    torch.txda.synchronize()
    assert torch.equal(c, expected)


def test_elementwise_multi_store_global(txda_device: int):
    import torch

    dst = _compile(multi_store_global_kernel)
    a = torch.arange(16, dtype=torch.float32, device="txda")
    b = torch.full((16,), 10.0, dtype=torch.float32, device="txda")
    c = torch.zeros(16, dtype=torch.float32, device="txda")
    d = torch.zeros(16, dtype=torch.float32, device="txda")
    dst(a, b, c, d)
    torch.txda.synchronize()
    assert torch.equal(c, a + b)
    assert torch.equal(d, a * 2.0)


def test_elementwise_multi_alias_global(txda_device: int):
    import torch

    dst = _compile(multi_alias_global_kernel)
    a = torch.arange(16, dtype=torch.float32, device="txda")
    c = torch.full((16,), 3.0, dtype=torch.float32, device="txda")
    d = torch.zeros(16, dtype=torch.float32, device="txda")
    expected_c = c + a
    expected_d = expected_c * 2.0
    dst(a, c, d)
    torch.txda.synchronize()
    assert torch.equal(c, expected_c)
    assert torch.equal(d, expected_d)


def test_elementwise_broadcast_global(txda_device: int):
    import torch

    dst = _compile(broadcast_global_kernel)
    a = torch.arange(32, dtype=torch.float32, device="txda").reshape(4, 8)
    b = torch.arange(4, dtype=torch.float32, device="txda")
    c = torch.zeros((4, 8), dtype=torch.float32, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    assert torch.equal(c, a + b[:, None])


def test_elementwise_cross_parallel_global(txda_device: int):
    import torch

    dst = _compile(cross_parallel_global_kernel)
    a = torch.arange(16, dtype=torch.float32, device="txda")
    b = torch.full((16,), 10.0, dtype=torch.float32, device="txda")
    c = torch.zeros(16, dtype=torch.float32, device="txda")
    d = torch.zeros(16, dtype=torch.float32, device="txda")
    dst(a, b, c, d)
    torch.txda.synchronize()
    assert torch.equal(c, a + b)
    assert torch.equal(d, (a + b) * 2.0)


def test_elementwise_copy_then_parallel_global(txda_device: int):
    import torch

    dst = _compile(copy_then_parallel_global_kernel)
    a = torch.arange(16, dtype=torch.float32, device="txda")
    c = torch.zeros(16, dtype=torch.float32, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    assert torch.equal(c, a * 2.0)


def test_elementwise_scalar(txda_device: int):
    import torch

    dst = _compile(mul_scalar_kernel)
    a = torch.arange(16, dtype=torch.float32, device="txda")
    c = torch.zeros(16, dtype=torch.float32, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    assert torch.equal(c, a * 2.0)


def test_elementwise_inner_broadcast(txda_device: int):
    import torch

    dst = _compile(inner_kernel)
    a = torch.arange(32, dtype=torch.float32, device="txda").reshape(4, 8)
    b = torch.arange(8, dtype=torch.float32, device="txda")
    c = torch.zeros((4, 8), dtype=torch.float32, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    assert torch.equal(c, a + b)


def test_elementwise_outer_broadcast(txda_device: int):
    import torch

    dst = _compile(outer_kernel)
    a = torch.arange(32, dtype=torch.float32, device="txda").reshape(4, 8)
    b = torch.arange(4, dtype=torch.float32, device="txda")
    c = torch.zeros((4, 8), dtype=torch.float32, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    assert torch.equal(c, a + b[:, None])


def test_elementwise_outer_broadcast_from_parameter(txda_device: int):
    import torch

    # A kernel parameter cannot feed the vector op directly; the emitter stages it.
    dst = _compile(outer_param_kernel)
    a = torch.arange(32, dtype=torch.float32, device="txda").reshape(4, 8)
    b = torch.arange(4, dtype=torch.float32, device="txda")
    c = torch.zeros((4, 8), dtype=torch.float32, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    assert torch.equal(c, a + b[:, None])


def test_elementwise_select_predicate_from_parameter(txda_device: int):
    import torch

    dst = _compile(select_param_kernel)
    a = torch.arange(32, dtype=torch.float32, device="txda").reshape(4, 8)
    idx = torch.tensor([0.0, 3.0, 7.0, 4.0], dtype=torch.float32, device="txda")
    c = torch.zeros((4, 8), dtype=torch.float32, device="txda")
    dst(a, idx, c)
    torch.txda.synchronize()
    reference = torch.where(
        torch.arange(8, dtype=torch.float32, device="txda")[None, :] == idx[:, None],
        torch.full_like(a, -1.0),
        a,
    )
    assert torch.equal(c, reference)


def _rank3_inputs(dtype="float32"):
    import torch

    torch_dtype = getattr(torch, dtype)
    a = torch.arange(2 * 4 * 8, dtype=torch_dtype, device="txda").reshape(2, 4, 8)
    return a


@pytest.mark.parametrize(
    ("kernel", "bcast_shape", "index"),
    [
        (inner_rank3_kernel, (8,), (None, None, slice(None))),
        (inner_rank3_2d_kernel, (4, 8), (None, slice(None), slice(None))),
        (outer_rank3_kernel, (2,), (slice(None), None, None)),
        (outer_rank3_2d_kernel, (2, 4), (slice(None), slice(None), None)),
        (middle_rank3_kernel, (4,), (None, slice(None), None)),
    ],
)
def test_elementwise_rank3_broadcast(txda_device: int, kernel, bcast_shape, index):
    import torch

    dst = _compile(kernel)
    a = _rank3_inputs()
    b = torch.arange(bcast_shape[0] * (bcast_shape[1] if len(bcast_shape) > 1 else 1), dtype=torch.float32, device="txda").reshape(
        bcast_shape
    )
    c = torch.zeros((2, 4, 8), dtype=torch.float32, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    assert torch.equal(c, a + b[index])


@pytest.mark.parametrize(
    ("kernel", "a_shape", "b_shape", "index"),
    [
        (rank4_inner_kernel, (2, 3, 4, 8), (4, 8), (None, None, slice(None), slice(None))),
        (rank4_outer_kernel, (2, 3, 4, 8), (2, 3), (slice(None), slice(None), None, None)),
        (rank5_inner_kernel, (2, 2, 2, 3, 8), (8,), (None, None, None, None, slice(None))),
        (rank5_outer_kernel, (2, 2, 2, 3, 8), (2, 2, 2), (slice(None), slice(None), slice(None), None, None)),
        (tail_odd_inner_kernel, (3, 5), (5,), (None, slice(None))),
        (tail_odd_1d_kernel, (7,), (7,), slice(None)),
        (middle_rank4_2d_kernel, (2, 4, 8, 16), (4, 8), (None, slice(None), slice(None), None)),
    ],
)
def test_elementwise_rank4_5_and_tail(txda_device: int, kernel, a_shape, b_shape, index):
    import torch

    dst = _compile(kernel)
    a_count = 1
    for dim in a_shape:
        a_count *= dim
    b_count = 1
    for dim in b_shape:
        b_count *= dim
    a = torch.arange(a_count, dtype=torch.float32, device="txda").reshape(a_shape)
    b = torch.arange(b_count, dtype=torch.float32, device="txda").reshape(b_shape)
    c = torch.zeros(a_shape, dtype=torch.float32, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    assert torch.equal(c, a + b[index])


@pytest.mark.parametrize(
    ("kernel", "bcast_shape", "index"),
    [
        (inner_rank3_i32_kernel, (4, 8), (None, slice(None), slice(None))),
        (outer_rank3_i32_kernel, (2, 4), (slice(None), slice(None), None)),
        (middle_rank3_i32_kernel, (4,), (None, slice(None), None)),
    ],
)
def test_elementwise_rank3_integer_broadcast(txda_device: int, kernel, bcast_shape, index):
    import torch

    dst = _compile(kernel)
    count = 1
    for dim in bcast_shape:
        count *= dim
    a = torch.arange(2 * 4 * 8, dtype=torch.int32, device="txda").reshape(2, 4, 8)
    b = torch.arange(count, dtype=torch.int32, device="txda").reshape(bcast_shape)
    c = torch.zeros((2, 4, 8), dtype=torch.int32, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    assert torch.equal(c, a + b[index])


def test_elementwise_integer_scalar(txda_device: int):
    import torch

    dst = _compile(mul_scalar_i32_kernel)
    a = torch.arange(16, dtype=torch.int32, device="txda")
    c = torch.zeros(16, dtype=torch.int32, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    assert torch.equal(c, a * 2)


@pytest.mark.parametrize(
    ("kernel", "reference"),
    [
        (abs_kernel, "abs"),
        (sqrt_kernel, "sqrt"),
        (rsqrt_kernel, "rsqrt"),
    ],
)
def test_elementwise_unary(txda_device: int, kernel, reference: str):
    import torch

    dst = _compile(kernel)
    a = torch.arange(1, 17, dtype=torch.float32, device="txda")
    if reference == "abs":
        a = a - 8.0
    c = torch.zeros(16, dtype=torch.float32, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    assert torch.allclose(c, getattr(torch, reference)(a), rtol=1e-5, atol=1e-6)


def test_elementwise_abs_f16(txda_device: int):
    import torch

    dst = _compile(abs_f16_kernel)
    a = torch.arange(-8, 8, dtype=torch.float16, device="txda")
    c = torch.zeros(16, dtype=torch.float16, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    assert torch.equal(c, torch.abs(a))


@pytest.mark.parametrize(
    ("kernel", "reference"),
    [
        (fused_full_kernel, "mul_add"),
        (fused_tree_kernel, "product_of_sum_diff"),
        (fused_unary_kernel, "abs_sum"),
    ],
)
def test_elementwise_fused_1d(txda_device: int, kernel, reference: str):
    import torch

    dst = _compile(kernel)
    a = torch.arange(16, dtype=torch.float32, device="txda")
    b = torch.full((16,), 3.0, dtype=torch.float32, device="txda")
    c = torch.zeros(16, dtype=torch.float32, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    expected = {
        "mul_add": a * 2.0 + b,
        "product_of_sum_diff": (a + b) * (a - b),
        "abs_sum": torch.abs(a + b),
    }[reference]
    assert torch.allclose(c, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    ("kernel", "reference"),
    [
        (fused_inner_kernel, "inner"),
        (fused_bcast_scalar_kernel, "bcast_scalar"),
    ],
)
def test_elementwise_fused_2d(txda_device: int, kernel, reference: str):
    import torch

    dst = _compile(kernel)
    c = torch.zeros((4, 8), dtype=torch.float32, device="txda")
    if reference == "inner":
        a = torch.arange(32, dtype=torch.float32, device="txda").reshape(4, 8)
        b = torch.arange(8, dtype=torch.float32, device="txda")
        dst(a, b, c)
        expected = a * 2.0 + b[None, :]
    else:
        a = torch.arange(4, dtype=torch.float32, device="txda")
        b = torch.arange(8, dtype=torch.float32, device="txda")
        dst(a, b, c)
        expected = a[:, None] * 2.0 + b[None, :]
    torch.txda.synchronize()
    assert torch.allclose(c, expected, rtol=1e-5, atol=1e-6)


def test_elementwise_fused_i32(txda_device: int):
    import torch

    dst = _compile(fused_i32_kernel)
    a = torch.arange(16, dtype=torch.int32, device="txda")
    b = torch.full((16,), 3, dtype=torch.int32, device="txda")
    c = torch.zeros(16, dtype=torch.int32, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    assert torch.equal(c, a * 2 + b)


@pytest.mark.parametrize(
    ("kernel", "dtype"),
    [
        (add_f16_kernel, "float16"),
        (add_bf16_kernel, "bfloat16"),
        (add_i8_kernel, "int8"),
        (add_i32_kernel, "int32"),
    ],
)
def test_elementwise_dtypes(txda_device: int, kernel, dtype: str):
    import torch

    torch_dtype = getattr(torch, dtype)
    dst = _compile(kernel)
    values = torch.arange(16) if torch_dtype.is_floating_point else torch.arange(-8, 8)
    a = values.to(torch_dtype).to("txda")
    b = torch.ones(16, dtype=torch_dtype, device="txda")
    c = torch.zeros(16, dtype=torch_dtype, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    assert torch.equal(c, a + b)


_MATH_UNARY = {
    "exp": T.exp,
    "exp2": T.exp2,
    "log2": T.log2,
    "ln": T.log,
    "tanh": T.tanh,
    "sigmoid": T.sigmoid,
}

_MATH_REFERENCE = {
    "exp": "exp",
    "exp2": "exp2",
    "log2": "log2",
    "ln": "log",
    "tanh": "tanh",
    "sigmoid": "sigmoid",
}

_MATH_INPUT = {
    "exp": (0.25, 4.0),
    "exp2": (0.25, 4.0),
    "log2": (0.25, 4.0),
    "ln": (0.25, 4.0),
    "tanh": (-3.0, 3.0),
    "sigmoid": (-6.0, 6.0),
}

_MATH_TOLERANCE = {
    T.float32: (1e-5, 1e-6),
    T.float16: (3e-3, 2e-2),
    T.bfloat16: (1e-2, 3e-2),
}


def _math_unary_kernel(name, dtype):
    fn = _MATH_UNARY[name]

    @T.prim_func
    def kernel(A: T.Tensor((16,), dtype), C: T.Tensor((16,), dtype)):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((16,), dtype)
            c = T.alloc_shared((16,), dtype)
            T.copy(A, a)
            for i in T.Parallel(16):
                c[i] = fn(a[i])
            T.copy(c, C)

    return kernel


def _scalar_left_kernel(name):
    forms = {
        "neg": lambda x: -x,
        "recip": lambda x: 1.0 / x,
        "sub": lambda x: 2.5 - x,
        "div": lambda x: 2.0 / x,
    }
    fn = forms[name]

    @T.prim_func
    def kernel(A: T.Tensor((16,), T.float32), C: T.Tensor((16,), T.float32)):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((16,), T.float32)
            c = T.alloc_shared((16,), T.float32)
            T.copy(A, a)
            for i in T.Parallel(16):
                c[i] = fn(a[i])
            T.copy(c, C)

    return kernel


def _widen_kernel(narrow_dtype):
    @T.prim_func
    def kernel(A: T.Tensor((16,), narrow_dtype), C: T.Tensor((16,), T.float32)):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((16,), narrow_dtype)
            c = T.alloc_shared((16,), T.float32)
            T.copy(A, a)
            for i in T.Parallel(16):
                c[i] = a[i] + 1.0
            T.copy(c, C)

    return kernel


@pytest.mark.parametrize("name", list(_MATH_UNARY))
@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16])
def test_elementwise_math_unary(txda_device: int, name: str, dtype):
    import torch

    torch_dtype = getattr(torch, str(dtype))
    dst = _compile(_math_unary_kernel(name, dtype))
    low, high = _MATH_INPUT[name]
    a = torch.linspace(low, high, 16, dtype=torch.float32).to(torch_dtype).to("txda")
    c = torch.zeros(16, dtype=torch_dtype, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    expected = getattr(torch, _MATH_REFERENCE[name])(a.float().cpu())
    rtol, atol = _MATH_TOLERANCE[dtype]
    assert torch.allclose(c.float().cpu(), expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    ("name", "reference"),
    [
        ("neg", lambda a: -a),
        ("recip", lambda a: 1.0 / a),
        ("sub", lambda a: 2.5 - a),
        ("div", lambda a: 2.0 / a),
    ],
)
def test_elementwise_scalar_left(txda_device: int, name: str, reference):
    import torch

    dst = _compile(_scalar_left_kernel(name))
    a = torch.arange(1, 17, dtype=torch.float32, device="txda")
    c = torch.zeros(16, dtype=torch.float32, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    # The CT divider keeps about 10 mantissa bits.
    assert torch.allclose(c, reference(a), rtol=2e-3, atol=1e-3)


@pytest.mark.parametrize("narrow_dtype", [T.float16, T.bfloat16])
def test_elementwise_narrow_to_f32(txda_device: int, narrow_dtype):
    import torch

    torch_dtype = getattr(torch, str(narrow_dtype))
    dst = _compile(_widen_kernel(narrow_dtype))
    a = torch.arange(-8, 8, dtype=torch.float32).to(torch_dtype).to("txda")
    c = torch.zeros(16, dtype=torch.float32, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    assert torch.equal(c, a.float() + 1.0)


def _noncontig_add_kernel(dtype):
    @T.prim_func
    def kernel(
        A: T.Tensor((2, 4, 8), dtype),
        B: T.Tensor((2, 8), dtype),
        C: T.Tensor((2, 4, 8), dtype),
    ):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((2, 4, 8), dtype)
            b = T.alloc_shared((2, 8), dtype)
            c = T.alloc_shared((2, 4, 8), dtype)
            T.copy(A, a)
            T.copy(B, b)
            for i, j, k in T.Parallel(2, 4, 8):
                c[i, j, k] = a[i, j, k] + b[i, k]
            T.copy(c, C)

    return kernel


def _noncontig_trailing_gap_kernel(dtype):
    @T.prim_func
    def kernel(
        A: T.Tensor((2, 3, 4, 5), dtype),
        B: T.Tensor((2, 4), dtype),
        C: T.Tensor((2, 3, 4, 5), dtype),
    ):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((2, 3, 4, 5), dtype)
            b = T.alloc_shared((2, 4), dtype)
            c = T.alloc_shared((2, 3, 4, 5), dtype)
            T.copy(A, a)
            T.copy(B, b)
            for i, j, k, l in T.Parallel(2, 3, 4, 5):
                c[i, j, k, l] = a[i, j, k, l] + b[i, k]
            T.copy(c, C)

    return kernel


def _noncontig_scalar_kernel(dtype):
    @T.prim_func
    def kernel(B: T.Tensor((2, 8), dtype), C: T.Tensor((2, 4, 8), dtype)):
        with T.Kernel(1, threads=32):
            b = T.alloc_shared((2, 8), dtype)
            c = T.alloc_shared((2, 4, 8), dtype)
            T.copy(B, b)
            for i, j, k in T.Parallel(2, 4, 8):
                c[i, j, k] = 2.0 + b[i, k]
            T.copy(c, C)

    return kernel


@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16])
def test_elementwise_noncontiguous_broadcast(txda_device: int, dtype):
    # K71: b[i, k] over [i, j, k]; integer values stay exact in f16/bf16.
    import torch

    torch_dtype = getattr(torch, str(dtype))
    dst = _compile(_noncontig_add_kernel(dtype))
    a = torch.arange(64, dtype=torch.float32).reshape(2, 4, 8).to(torch_dtype).to("txda")
    b = torch.arange(1, 17, dtype=torch.float32).reshape(2, 8).to(torch_dtype).to("txda")
    c = torch.zeros((2, 4, 8), dtype=torch_dtype, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    assert torch.equal(c.float().cpu(), a.float().cpu() + b.float().cpu()[:, None, :])


@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16])
def test_elementwise_noncontiguous_trailing_gap(txda_device: int, dtype):
    import torch

    torch_dtype = getattr(torch, str(dtype))
    dst = _compile(_noncontig_trailing_gap_kernel(dtype))
    a = torch.arange(120, dtype=torch.float32).reshape(2, 3, 4, 5).to(torch_dtype).to("txda")
    b = torch.arange(1, 9, dtype=torch.float32).reshape(2, 4).to(torch_dtype).to("txda")
    c = torch.zeros((2, 3, 4, 5), dtype=torch_dtype, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    assert torch.equal(c.float().cpu(), a.float().cpu() + b.float().cpu()[:, None, :, None])


@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16])
def test_elementwise_noncontiguous_scalar(txda_device: int, dtype):
    import torch

    torch_dtype = getattr(torch, str(dtype))
    dst = _compile(_noncontig_scalar_kernel(dtype))
    b = torch.arange(1, 17, dtype=torch.float32).reshape(2, 8).to(torch_dtype).to("txda")
    c = torch.zeros((2, 4, 8), dtype=torch_dtype, device="txda")
    dst(b, c)
    torch.txda.synchronize()
    expected = (2.0 + b.float().cpu()[:, None, :]).expand(2, 4, 8)
    assert torch.equal(c.float().cpu(), expected)


def _noncontig_add_i32_kernel():
    @T.prim_func
    def kernel(
        A: T.Tensor((2, 4, 8), T.int32),
        B: T.Tensor((2, 8), T.int32),
        C: T.Tensor((2, 4, 8), T.int32),
    ):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((2, 4, 8), T.int32)
            b = T.alloc_shared((2, 8), T.int32)
            c = T.alloc_shared((2, 4, 8), T.int32)
            T.copy(A, a)
            T.copy(B, b)
            for i, j, k in T.Parallel(2, 4, 8):
                c[i, j, k] = a[i, j, k] + b[i, k]
            T.copy(c, C)

    return kernel


def test_elementwise_noncontiguous_i32(txda_device: int):
    # Integer elementwise converts through f32 shadows; the axes broadcast
    # runs on the converted buffers.
    import torch

    dst = _compile(_noncontig_add_i32_kernel())
    a = torch.arange(-32, 32, dtype=torch.int32, device="txda").reshape(2, 4, 8)
    b = torch.arange(-8, 8, dtype=torch.int32, device="txda").reshape(2, 8)
    c = torch.zeros((2, 4, 8), dtype=torch.int32, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    assert torch.equal(c, a + b[:, None, :])


def _fused_chain_kernel(dtype):
    @T.prim_func
    def kernel(A: T.Tensor((16,), dtype), B: T.Tensor((16,), dtype), C: T.Tensor((16,), dtype)):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((16,), dtype)
            b = T.alloc_shared((16,), dtype)
            c = T.alloc_shared((16,), dtype)
            T.copy(A, a)
            T.copy(B, b)
            for i in T.Parallel(16):
                c[i] = (a[i] * 2.0 + b[i]) * 3.0 - a[i]
            T.copy(c, C)

    return kernel


@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16])
def test_elementwise_fused_chain_device(txda_device: int, dtype):
    # K15: the chain reuses one in-place temporary; the values are exact for
    # the small integers used here.
    import torch

    torch_dtype = getattr(torch, str(dtype))
    dst = _compile(_fused_chain_kernel(dtype))
    a = torch.arange(16, dtype=torch.float32).to(torch_dtype).to("txda")
    b = (torch.arange(16, dtype=torch.float32).remainder(3) + 1).to(torch_dtype).to("txda")
    c = torch.zeros(16, dtype=torch_dtype, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    expected = (a.float().cpu() * 2.0 + b.float().cpu()) * 3.0 - a.float().cpu()
    assert torch.equal(c.float().cpu(), expected)


def _scalar_broadcast_chain_kernel(dtype):
    @T.prim_func
    def kernel(
        A: T.Tensor((16,), dtype),
        B: T.Tensor((8,), dtype),
        C: T.Tensor((16, 8), dtype),
    ):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((16,), dtype)
            b = T.alloc_shared((8,), dtype)
            c = T.alloc_shared((16, 8), dtype)
            T.copy(A, a)
            T.copy(B, b)
            for i, j in T.Parallel(16, 8):
                c[i, j] = a[i] * 2.0 + b[j]
            T.copy(c, C)

    return kernel


@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16])
def test_elementwise_scalar_broadcast_chain_device(txda_device: int, dtype):
    # K16: a[i] * 2.0 is scaled in the small [16] shape.
    import torch

    torch_dtype = getattr(torch, str(dtype))
    dst = _compile(_scalar_broadcast_chain_kernel(dtype))
    a = torch.arange(16, dtype=torch.float32).to(torch_dtype).to("txda")
    b = torch.arange(8, dtype=torch.float32).to(torch_dtype).to("txda")
    c = torch.zeros((16, 8), dtype=torch_dtype, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    expected = a.float().cpu()[:, None] * 2.0 + b.float().cpu()[None, :]
    assert torch.equal(c.float().cpu(), expected)


@T.prim_func
def exp_inplace_kernel(A: T.Tensor((16,), T.float32), C: T.Tensor((16,), T.float32)):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        for i in T.Parallel(16):
            a[i] = T.exp(a[i])
        T.copy(a, C)


def test_elementwise_inplace_unary_device(txda_device: int):
    # K15 relies on in-place vector ops; the unary form is the riskiest.
    import torch

    dst = _compile(exp_inplace_kernel)
    a = torch.arange(16, dtype=torch.float32, device="txda") / 8.0
    c = torch.zeros(16, dtype=torch.float32, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    assert torch.allclose(c, torch.exp(a), rtol=1e-5, atol=1e-6)


@T.prim_func
def fused_i32_inplace_kernel(A: T.Tensor((16,), T.int32), C: T.Tensor((16,), T.int32)):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.int32)
        T.copy(A, a)
        for i in T.Parallel(16):
            a[i] = a[i] * 2 + 1
        T.copy(a, C)


def test_elementwise_inplace_integer_device(txda_device: int):
    import torch

    dst = _compile(fused_i32_inplace_kernel)
    a = torch.arange(16, dtype=torch.int32, device="txda")
    c = torch.zeros(16, dtype=torch.int32, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    assert torch.equal(c, a * 2 + 1)


def _dual_broadcast_kernel(dtype, op):
    @T.prim_func
    def kernel(
        A: T.Tensor((16,), dtype),
        B: T.Tensor((8,), dtype),
        C: T.Tensor((16, 8), dtype),
    ):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((16,), dtype)
            b = T.alloc_shared((8,), dtype)
            c = T.alloc_shared((16, 8), dtype)
            T.copy(A, a)
            T.copy(B, b)
            for i, j in T.Parallel(16, 8):
                if op == "add":
                    c[i, j] = a[i] + b[j]
                elif op == "sub":
                    c[i, j] = a[i] - b[j]
                else:
                    c[i, j] = a[i] * b[j]
            T.copy(c, C)

    return kernel


@pytest.mark.parametrize("op", ["add", "sub", "mul"])
@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16, T.int32])
def test_elementwise_dual_broadcast_device(txda_device: int, dtype, op):
    # K82: outer x inner with no full-shape operand. The integer case checks
    # the f32-shadow path as well.
    import torch

    torch_dtype = getattr(torch, str(dtype))
    dst = _compile(_dual_broadcast_kernel(dtype, op))
    a = torch.arange(16, dtype=torch.float32).remainder(5).to(torch_dtype).to("txda")
    b = (torch.arange(8, dtype=torch.float32).remainder(4) + 1).to(torch_dtype).to("txda")
    c = torch.zeros((16, 8), dtype=torch_dtype, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    a_cpu = a.float().cpu()[:, None]
    b_cpu = b.float().cpu()[None, :]
    expected = {"add": a_cpu + b_cpu, "sub": a_cpu - b_cpu, "mul": a_cpu * b_cpu}[op]
    assert torch.equal(c.float().cpu(), expected)


@T.prim_func
def broadcast_left_sub_kernel(
    A: T.Tensor((16, 8), T.float32),
    B: T.Tensor((8,), T.float32),
    C: T.Tensor((16, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16, 8), T.float32)
        b = T.alloc_shared((8,), T.float32)
        c = T.alloc_shared((16, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j in T.Parallel(16, 8):
            c[i, j] = b[j] - a[i, j]
        T.copy(c, C)


def test_elementwise_broadcast_left_sub_device(txda_device: int):
    # A full operand on the right of a non-commutative op must not be moved to
    # the left; the broadcast side is expanded first instead.
    import torch

    dst = _compile(broadcast_left_sub_kernel)
    a = torch.arange(128, dtype=torch.float32, device="txda").reshape(16, 8) % 17
    b = torch.arange(8, dtype=torch.float32, device="txda") + 1
    c = torch.zeros((16, 8), dtype=torch.float32, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    assert torch.equal(c, b[None, :] - a)


@T.prim_func
def aliased_output_broadcast_kernel(
    A: T.Tensor((2, 16, 8), T.float32),
    B: T.Tensor((16,), T.float32),
    C: T.Tensor((2, 16, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 16, 8), T.float32)
        b = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k in T.Parallel(2, 16, 8):
            a[i, j, k] = a[i, j, k] + b[j]
        T.copy(a, C)


def test_elementwise_inplace_broadcast_device(txda_device: int):
    # K82: the store output is also a full operand here, so the middle-axis
    # expansion must go to a temporary instead of zero-filling the output.
    import torch

    dst = _compile(aliased_output_broadcast_kernel)
    a = torch.arange(256, dtype=torch.float32, device="txda").reshape(2, 16, 8) % 13
    b = torch.arange(16, dtype=torch.float32, device="txda")
    c = torch.zeros((2, 16, 8), dtype=torch.float32, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    assert torch.equal(c, a + b[None, :, None])


@T.prim_func
def unit_extent_parallel_kernel(
    A: T.Tensor((1, 16), T.float32),
    C: T.Tensor((1, 16), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((1, 16), T.float32)
        c = T.alloc_shared((1, 16), T.float32)
        T.copy(A, a)
        for i, j in T.Parallel(1, 16):
            c[i, j] = a[i, j] * 2.0
        T.copy(c, C)


@T.prim_func
def bare_widening_cast_kernel(
    A: T.Tensor((16,), T.float16),
    C: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float16)
        c = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        for i in T.Parallel(16):
            c[i] = T.cast(a[i], T.float32)
        T.copy(c, C)


@T.prim_func
def div_buffer_kernel(
    A: T.Tensor((4096,), T.float32),
    B: T.Tensor((4096,), T.float32),
    C: T.Tensor((4096,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4096,), T.float32)
        b = T.alloc_shared((4096,), T.float32)
        c = T.alloc_shared((4096,), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i in T.Parallel(4096):
            c[i] = a[i] / b[i]
        T.copy(c, C)


def test_elementwise_unit_extent_parallel(txda_device: int):
    import torch

    dst = _compile(unit_extent_parallel_kernel)
    a = torch.randn(1, 16, dtype=torch.float32, device="txda")
    c = torch.zeros(1, 16, dtype=torch.float32, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    assert torch.allclose(c, a * 2.0, rtol=0, atol=1e-6)


def test_elementwise_bare_widening_cast(txda_device: int):
    import torch

    dst = _compile(bare_widening_cast_kernel)
    a = torch.randn(16, dtype=torch.float16, device="txda")
    c = torch.zeros(16, dtype=torch.float32, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    assert torch.equal(c, a.float())


def test_elementwise_division_is_precise(txda_device: int):
    import torch

    dst = _compile(div_buffer_kernel)
    a = torch.rand(4096, device="txda") + 0.5
    b = torch.rand(4096, device="txda") + 0.5
    c = torch.zeros(4096, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    # The reciprocal-multiply lowering keeps f32 accuracy; the CT divider was ~1e-3.
    relative = ((c - a / b).abs() / (a / b).abs()).max().item()
    assert relative < 1e-5


@T.prim_func
def int8_round_nearest_kernel(
    A: T.Tensor((17,), T.float32),
    Q: T.Tensor((17,), T.int8),
):
    """A unique shape keeps this kernel's JIT entry separate from other tests."""

    with T.Kernel(1, threads=32):
        a = T.alloc_shared((17,), T.float32)
        q = T.alloc_shared((17,), T.int8)
        T.copy(A, a)
        for i in T.Parallel(17):
            q[i] = T.cast(T.max(T.min(a[i], 127.0), -127.0), "int8")
        T.copy(q, Q)


def test_elementwise_int8_round_nearest(txda_device: int, monkeypatch):
    import torch

    # Quantization needs torch.round's half-to-even; the switch is read when the
    # kernel is compiled, and the kernel above is unique to this test.
    monkeypatch.setenv("TSM_INT8_ROUND_NEAREST", "1")
    dst = _compile(int8_round_nearest_kernel)
    x = torch.tensor(
        [0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 3.49, 3.51, -3.49, -3.51, 127.4, 127.6, -127.4, -127.6, 200.0, -200.0, 0.0],
        dtype=torch.float32,
        device="txda",
    )
    q = torch.zeros(17, dtype=torch.int8, device="txda")
    dst(x, q)
    torch.txda.synchronize()
    assert torch.equal(q.cpu(), torch.round(x.cpu()).clamp(-127, 127).to(torch.int8))
