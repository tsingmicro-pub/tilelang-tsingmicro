# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

import subprocess
from pathlib import Path

import pytest

import tilelang.language as T
from tilelang.tsingmicro.emit.emitter import EmitError, emit_prim_func

ROOT = Path(__file__).resolve().parents[3]


@T.prim_func
def add_shared(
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
def add_global(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    # GPU-style: Parallel over global parameters; emitter stages DDR↔SPM.
    with T.Kernel(1, threads=32):
        for i in T.Parallel(16):
            C[i] = A[i] + B[i]


@T.prim_func
def alias_global(
    A: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    # Read-write alias on a global buffer: stage the old tile, write a new one.
    with T.Kernel(1, threads=32):
        for i in T.Parallel(16):
            C[i] = C[i] + A[i]


@T.prim_func
def multi_store_global(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
    D: T.Tensor((16,), T.float32),
):
    # Two stores in one Parallel body; A should be DDR-staged once (P1 cache).
    with T.Kernel(1, threads=32):
        for i in T.Parallel(16):
            C[i] = A[i] + B[i]
            D[i] = A[i] * 2.0


@T.prim_func
def multi_alias_global(
    A: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
    D: T.Tensor((16,), T.float32),
):
    # Second store reads C after the first wrote it; reuse the SPM result tile.
    with T.Kernel(1, threads=32):
        for i in T.Parallel(16):
            C[i] = C[i] + A[i]
            D[i] = C[i] * 2.0


@T.prim_func
def broadcast_global(
    A: T.Tensor((4, 8), T.float32),
    B: T.Tensor((4,), T.float32),
    C: T.Tensor((4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        for i, j in T.Parallel(4, 8):
            C[i, j] = A[i, j] + B[i]


@T.prim_func
def cross_parallel_global(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
    D: T.Tensor((16,), T.float32),
):
    # Two Parallel nests: second reads C from the first nest's SPM result (P2).
    with T.Kernel(1, threads=32):
        for i in T.Parallel(16):
            C[i] = A[i] + B[i]
        for i in T.Parallel(16):
            D[i] = C[i] * 2.0


@T.prim_func
def cross_parallel_reread_a(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
    D: T.Tensor((16,), T.float32),
):
    # Second nest rereads A; P2 cache avoids a second DDR→SPM of A.
    with T.Kernel(1, threads=32):
        for i in T.Parallel(16):
            C[i] = A[i] + B[i]
        for i in T.Parallel(16):
            D[i] = A[i] * 2.0


@T.prim_func
def copy_then_parallel_global(
    A: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    # Explicit DDR→SPM copy publishes A's image for the following Parallel.
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        for i in T.Parallel(16):
            C[i] = A[i] * 2.0


@T.prim_func
def mul_scalar_shared(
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
def inner_shared(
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
def outer_shared(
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
def middle_broadcast_shared(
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
def middle_two_axis_broadcast_shared(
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
def non_contiguous_broadcast_shared(
    A: T.Tensor((2, 4, 8), T.float32),
    B: T.Tensor((2, 8), T.float32),
    C: T.Tensor((2, 4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 4, 8), T.float32)
        b = T.alloc_shared((2, 8), T.float32)
        c = T.alloc_shared((2, 4, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k in T.Parallel(2, 4, 8):
            c[i, j, k] = a[i, j, k] + b[i, k]
        T.copy(c, C)


@T.prim_func
def add_i32_shared(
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
def div_i32_shared(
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
            c[i] = T.truncdiv(a[i], b[i])
        T.copy(c, C)


@T.prim_func
def add_i8_shared(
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
def rank3_inner_shared(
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
def rank3_outer_shared(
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
def rank3_outer2_shared(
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
def abs_shared(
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
def sqrt_shared(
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
def rsqrt_shared(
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
def abs_f16_shared(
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


_MATH_UNARY = {
    "exp": T.exp,
    "exp2": T.exp2,
    "log2": T.log2,
    "ln": T.log,
    "tanh": T.tanh,
    "sigmoid": T.sigmoid,
}


def _math_unary_shared(name, dtype=T.float32):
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


@T.prim_func
def _legalized_sigmoid_shared(
    A: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    """The arithmetic form TVM legalizes ``tirx.sigmoid`` to (K76)."""

    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        c = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        for i in T.Parallel(16):
            c[i] = 1.0 / (1.0 + T.exp(0.0 - a[i]))
        T.copy(c, C)


@T.prim_func
def _lookalike_reciprocal_shared(
    A: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    """A reciprocal expression that must not be folded to sigmoid."""

    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        c = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        for i in T.Parallel(16):
            c[i] = 1.0 / (2.0 + T.exp(0.0 - a[i]))
        T.copy(c, C)


def _scalar_left_shared(name):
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


def _widen_shared(narrow_dtype):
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


@T.prim_func
def fused_full_shared(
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
def fused_inner_shared(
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
def fused_unary_shared(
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
def fused_tree_shared(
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
def fused_bcast_scalar_shared(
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
def fused_i32_shared(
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
def rank4_inner_shared(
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
def rank4_outer_shared(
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
def rank5_inner_shared(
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
def rank5_outer_shared(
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
def tail_odd_inner_shared(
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
def tail_odd_1d_shared(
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


def _tsm_opt() -> Path | None:
    for candidate in (
        ROOT / "build-tsm-opt" / "bin" / "tsm-opt",
        ROOT / "tilelang" / "tsingmicro" / "build" / "bin" / "tsm-opt",
    ):
        if candidate.is_file():
            return candidate
    return None


def _lower(tmp_path: Path, kernel, *passes: str):
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt not built; run ./build_tsm_mlir.sh (full build)")
    source = tmp_path / f"{kernel.attrs['global_symbol']}.mlir"
    source.write_text(emit_prim_func(kernel))
    return subprocess.run(
        [str(tool), str(source), *passes],
        capture_output=True,
        text=True,
    )


def test_emit_elementwise():
    text = emit_prim_func(add_shared)
    assert "xta.elementwise" in text
    assert "ins(" in text


def test_emit_global_elementwise_stages_spm():
    # Identity Parallel store to a global buffer must stage through shared:
    # DDR loads → SPM temps, elementwise into SPM, then SPM → DDR.
    text = emit_prim_func(add_global)
    assert "xta.elementwise" in text
    assert text.count("xta.copy") >= 3
    # Shared staging tiles: memory_space = 1 (shared) on xta.alloc.
    assert text.count("memory_space = 1") >= 3


def test_emit_alias_global_double_buffers():
    # C[i] = C[i] + A[i]: old C is copied into SPM, result lands in a distinct
    # tile, then writeback — never in-place on the input staging tile.
    text = emit_prim_func(alias_global)
    assert "xta.elementwise" in text
    assert text.count("xta.copy") >= 3


def test_emit_multi_store_reuses_staged_input():
    # A is read by both stores; P1 cache keeps a single DDR→SPM copy of A.
    text = emit_prim_func(multi_store_global)
    assert text.count("xta.elementwise") == 2
    # A, B in; C out; A reused; D out → 4 copies (not 5 with a second A load).
    assert text.count("xta.copy") == 4


def test_emit_multi_alias_reuses_store_result():
    # After C is written, D reads C from the published SPM result (no re-load).
    text = emit_prim_func(multi_alias_global)
    assert text.count("xta.elementwise") == 2
    # C_old, A in; C out; D out — C is not loaded again for the second store.
    assert text.count("xta.copy") == 4


def test_emit_broadcast_global():
    text = emit_prim_func(broadcast_global)
    assert "xta.elementwise" in text
    assert text.count("xta.copy") >= 3


def test_emit_cross_parallel_reuses_result():
    # C is not reloaded from DDR for the second Parallel nest.
    text = emit_prim_func(cross_parallel_global)
    assert text.count("xta.elementwise") == 2
    # A, B in; C out; D out — no C reload between nests.
    assert text.count("xta.copy") == 4


def test_emit_cross_parallel_reuses_input():
    text = emit_prim_func(cross_parallel_reread_a)
    assert text.count("xta.elementwise") == 2
    # A, B in; C out; D out — A not staged again.
    assert text.count("xta.copy") == 4


def test_emit_copy_publishes_staged_input():
    # T.copy(A, a) publishes A; Parallel read of A should not add another RDMA.
    text = emit_prim_func(copy_then_parallel_global)
    # One user copy A→a, then writeback of C's SPM result. A is reused from
    # the published shared tile (no second DDR→SPM).
    assert text.count("xta.copy") == 2
    assert "xta.elementwise" in text


def test_lower_no_broadcast(tmp_path):
    completed = _lower(tmp_path, add_shared, "--xta-spm-allocate", "--xta-to-tx81")
    assert completed.returncode == 0, completed.stderr
    assert "tx81.addvv" in completed.stdout


def test_lower_global_elementwise(tmp_path):
    completed = _lower(tmp_path, add_global, "--xta-spm-allocate", "--xta-to-tx81")
    assert completed.returncode == 0, completed.stderr
    assert "tx81.addvv" in completed.stdout


def test_lower_alias_and_multi_global(tmp_path):
    for kernel in (alias_global, multi_store_global, multi_alias_global, broadcast_global):
        completed = _lower(tmp_path, kernel, "--xta-spm-allocate", "--xta-to-tx81")
        assert completed.returncode == 0, completed.stderr


def test_lower_cross_parallel_global(tmp_path):
    for kernel in (cross_parallel_global, cross_parallel_reread_a, copy_then_parallel_global):
        completed = _lower(tmp_path, kernel, "--xta-spm-allocate", "--xta-to-tx81")
        assert completed.returncode == 0, completed.stderr


def test_lower_scalar_broadcast(tmp_path):
    completed = _lower(tmp_path, mul_scalar_shared, "--xta-spm-allocate", "--xta-to-tx81")
    assert completed.returncode == 0, completed.stderr
    assert "tx81.mulvs" in completed.stdout


def test_lower_inner_broadcast(tmp_path):
    completed = _lower(tmp_path, inner_shared, "--xta-spm-allocate", "--xta-to-tx81")
    assert completed.returncode == 0, completed.stderr
    assert "tx81.addvv" in completed.stdout


def test_lower_outer_broadcast(tmp_path):
    completed = _lower(tmp_path, outer_shared, "--xta-spm-allocate", "--xta-to-tx81")
    assert completed.returncode == 0, completed.stderr
    assert "tx81.addvs" in completed.stdout


@pytest.mark.parametrize("kernel", [middle_broadcast_shared, middle_two_axis_broadcast_shared])
def test_lower_middle_broadcast(tmp_path, kernel):
    # K14: a middle-axis (or contiguous multi-axis) operand is expanded with
    # one inner broadcast that prepends the leading axes and one outer
    # broadcast that appends the trailing axes, then combined full-shape.
    completed = _lower(tmp_path, kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert completed.returncode == 0, completed.stderr
    assert "tx81.addvv" in completed.stdout
    assert "tx81.addvs" in completed.stdout


def test_emit_non_contiguous_broadcast_uses_axes(tmp_path):
    # K71: axes {0, 2} of [i, j, k] are emitted as an explicit axes broadcast
    # instead of being materialized with the prefix/suffix primitives.
    text = emit_prim_func(non_contiguous_broadcast_shared)
    assert "broadcast = 4 : i32" in text
    assert "axes = array<i64: 0, 2>" in text
    lowered = _lower_ok(tmp_path, non_contiguous_broadcast_shared)
    assert "tx81.addvv" in lowered


def test_lower_to_crt(tmp_path):
    completed = _lower(
        tmp_path,
        add_shared,
        "--xta-spm-allocate",
        "--xta-to-tx81",
        "--tx81-to-llvm",
    )
    assert completed.returncode == 0, completed.stderr
    assert "llvm.call @__AddVV" in completed.stdout


def _lower_ok(tmp_path, kernel):
    completed = _lower(tmp_path, kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert completed.returncode == 0, completed.stderr
    return completed.stdout


def test_lower_integer_elementwise_converts_through_f32(tmp_path):
    # TX81 has no integer vector arithmetic: integer elementwise converts to
    # f32, runs the CT vector op, and converts back.
    for kernel, convert_to, convert_from in (
        (add_i8_shared, "tx81.int8_fp32", "tx81.fp32_int8"),
        (add_i32_shared, "tx81.int32_fp32", "tx81.fp32_int32"),
    ):
        text = _lower_ok(tmp_path, kernel)
        assert convert_to in text
        assert convert_from in text
        assert "tx81.addvv" in text
        assert "{fmt = 5 : i32}" in text
        assert "rnd = 1 : i32" in text
        assert "arith.addi" not in text


def test_lower_rejects_integer_div(tmp_path):
    completed = _lower(tmp_path, div_i32_shared, "--xta-spm-allocate", "--xta-to-tx81")
    assert completed.returncode != 0
    assert "integer division is not supported" in completed.stderr


def test_lower_rank3_inner_broadcast(tmp_path):
    text = _lower_ok(tmp_path, rank3_inner_shared)
    assert "tx81.addvv" in text


def test_lower_rank3_outer_broadcast(tmp_path):
    text = _lower_ok(tmp_path, rank3_outer_shared)
    assert "tx81.addvs" in text


def test_lower_rank3_outer2_broadcast(tmp_path):
    text = _lower_ok(tmp_path, rank3_outer2_shared)
    assert "tx81.addvs" in text


def test_emit_unary():
    text = emit_prim_func(abs_shared)
    assert "xta.unary" in text
    assert "op = 0 : i32" in text


@pytest.mark.parametrize(
    ("kernel", "tx81_op", "crt_symbol"),
    [
        (abs_shared, "tx81.absvv", "__AbsVV"),
        (sqrt_shared, "tx81.sqrtvv", "__SqrtVV"),
        (rsqrt_shared, "tx81.rsqrtvv", "__RsqrtVV"),
    ],
)
def test_lower_unary(tmp_path, kernel, tx81_op, crt_symbol):
    text = _lower_ok(tmp_path, kernel)
    assert tx81_op in text
    assert "xta.unary" not in text
    assert "{fmt = 5 : i32}" in text

    completed = _lower(
        tmp_path,
        kernel,
        "--xta-spm-allocate",
        "--xta-to-tx81",
        "--tx81-to-llvm",
    )
    assert completed.returncode == 0, completed.stderr
    assert f"llvm.call @{crt_symbol}" in completed.stdout


def test_lower_unary_f16(tmp_path):
    text = _lower_ok(tmp_path, abs_f16_shared)
    assert "tx81.absvv" in text
    assert "{fmt = 2 : i32}" in text


def test_emit_fused_temporaries():
    text = emit_prim_func(fused_full_shared)
    assert text.count("xta.elementwise") == 2
    # a, b, c plus one SPM temporary for a * 2.0.
    assert text.count("xta.alloc") == 4


@pytest.mark.parametrize(
    ("kernel", "tx81_ops"),
    [
        (fused_full_shared, ("tx81.mulvs", "tx81.addvv")),
        (fused_inner_shared, ("tx81.mulvs", "tx81.addvv")),
        (fused_unary_shared, ("tx81.addvv", "tx81.absvv")),
        (fused_tree_shared, ("tx81.addvv", "tx81.subvv", "tx81.mulvv")),
        (
            fused_bcast_scalar_shared,
            ("tx81.mulvs", "tx81.addvs", "tx81.addvv"),
        ),
        (
            fused_i32_shared,
            ("tx81.int32_fp32", "tx81.mulvs", "tx81.addvv", "tx81.fp32_int32"),
        ),
    ],
)
def test_lower_fused_expression(tmp_path, kernel, tx81_ops):
    text = _lower_ok(tmp_path, kernel)
    for op in tx81_ops:
        assert op in text


@pytest.mark.parametrize(
    ("kernel", "tx81_op"),
    [
        (rank4_inner_shared, "tx81.addvv"),
        (rank4_outer_shared, "tx81.addvs"),
        (rank5_inner_shared, "tx81.addvv"),
        (rank5_outer_shared, "tx81.addvs"),
        (tail_odd_inner_shared, "tx81.addvv"),
        (tail_odd_1d_shared, "tx81.addvv"),
    ],
)
def test_lower_rank4_5_and_tail(tmp_path, kernel, tx81_op):
    assert tx81_op in _lower_ok(tmp_path, kernel)


@pytest.mark.parametrize(
    ("name", "tx81_op", "crt_symbol"),
    [
        ("exp", "tx81.exp", "__Exp"),
        ("exp2", "tx81.exp2", "__Pow2"),
        ("log2", "tx81.log2", "__Log2"),
        ("ln", "tx81.ln", "__Ln"),
        ("tanh", "tx81.tanh", "__Tanh"),
    ],
)
def test_lower_math_unary(tmp_path, name, tx81_op, crt_symbol):
    # K18/K76: the transcendental and activation units are exposed as unary
    # ops; the hardware sigmoid is not, so it is expanded in the emitter.
    kernel = _math_unary_shared(name)
    text = _lower_ok(tmp_path, kernel)
    assert tx81_op in text
    assert "{fmt = 5 : i32}" in text

    lowered = _lower(
        tmp_path,
        kernel,
        "--xta-spm-allocate",
        "--xta-to-tx81",
        "--tx81-to-llvm",
    )
    assert lowered.returncode == 0, lowered.stderr
    assert f"llvm.call @{crt_symbol}" in lowered.stdout


@pytest.mark.parametrize(("dtype", "fmt"), [(T.float16, 2), (T.bfloat16, 3)])
def test_lower_math_unary_narrow(tmp_path, dtype, fmt):
    text = _lower_ok(tmp_path, _math_unary_shared("exp", dtype))
    assert "tx81.exp" in text
    assert f"{{fmt = {fmt} : i32}}" in text


def test_lower_unary_neg_recip(tmp_path):
    # -x is a scalar multiply, 1/x and 2/x use the reciprocal unary.
    text = _lower_ok(tmp_path, _scalar_left_shared("neg"))
    assert "tx81.mulvs" in text
    # -1.0f is passed as its raw 32-bit pattern.
    assert "arith.constant -1082130432 : i32" in text

    text = _lower_ok(tmp_path, _scalar_left_shared("recip"))
    assert "tx81.recipvv" in text
    assert "tx81.mulvs" not in text

    text = _lower_ok(tmp_path, _scalar_left_shared("div"))
    assert "tx81.recipvv" in text
    assert "tx81.mulvs" in text


def test_lower_scalar_left_operand(tmp_path):
    # The vector-scalar instructions take the buffer on the left, so a scalar
    # left operand is rewritten: c - x -> -x + c.
    text = _lower_ok(tmp_path, _scalar_left_shared("sub"))
    assert "tx81.negvv" in text
    assert "tx81.addvs" in text
    assert "tx81.subvs" not in text


def test_lower_sigmoid_uses_hardware_op(tmp_path):
    # K76: the activation unit has a working sigmoid; it must be one
    # instruction, not a neg/exp/add/recip expansion.
    kernel = _math_unary_shared("sigmoid")
    text = _lower_ok(tmp_path, kernel)
    assert "tx81.sigmoid" in text
    assert "tx81.exp" not in text
    assert "tx81.recipvv" not in text

    lowered = _lower(
        tmp_path,
        kernel,
        "--xta-spm-allocate",
        "--xta-to-tx81",
        "--tx81-to-llvm",
    )
    assert lowered.returncode == 0, lowered.stderr
    assert "llvm.call @__Sigmoid" in lowered.stdout


def test_lower_legalized_sigmoid_folds_to_hardware(tmp_path):
    # TVM legalizes tirx.sigmoid to 1 / (1 + exp(-x)) before the backend
    # pipeline; the emitter folds that exact pattern back to the hardware op.
    text = _lower_ok(tmp_path, _legalized_sigmoid_shared)
    assert "tx81.sigmoid" in text
    assert "tx81.exp" not in text
    assert "tx81.recipvv" not in text


def test_lower_keeps_non_sigmoid_reciprocal_expression(tmp_path):
    # A similar expression with a different constant is not a sigmoid.
    text = _lower_ok(tmp_path, _lookalike_reciprocal_shared)
    assert "tx81.sigmoid" not in text
    assert "tx81.exp" in text
    assert "tx81.recipvv" in text


@pytest.mark.parametrize(
    ("narrow_dtype", "convert_op", "crt_symbol"),
    [
        (T.float16, "tx81.fp16_fp32", "__FP16_FP32"),
        (T.bfloat16, "tx81.bf16_fp32", "__BF16_FP32"),
    ],
)
def test_lower_narrow_float_widening(tmp_path, narrow_dtype, convert_op, crt_symbol):
    kernel = _widen_shared(narrow_dtype)
    text = _lower_ok(tmp_path, kernel)
    assert convert_op in text
    assert "tx81.addvs" in text

    lowered = _lower(
        tmp_path,
        kernel,
        "--xta-spm-allocate",
        "--xta-to-tx81",
        "--tx81-to-llvm",
    )
    assert lowered.returncode == 0, lowered.stderr
    assert f"llvm.call @{crt_symbol}" in lowered.stdout


def test_lower_outer_broadcast_invalidates_cpu_cache(tmp_path):
    # K78: the outer broadcast reads the scalar buffer from the RISC-V CPU, so
    # the lowering invalidates the cache lines before the loads.
    text = _lower_ok(tmp_path, rank3_outer_shared)
    assert "tx81.spm_invalidate" in text

    lowered = _lower(
        tmp_path,
        rank3_outer_shared,
        "--xta-spm-allocate",
        "--xta-to-tx81",
        "--tx81-to-llvm",
    )
    assert lowered.returncode == 0, lowered.stderr
    assert "llvm.call @__SpmInvalidate" in lowered.stdout


@T.prim_func
def noncontig_bcast_shared(
    A: T.Tensor((2, 4, 8), T.float32),
    B: T.Tensor((2, 8), T.float32),
    C: T.Tensor((2, 4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 4, 8), T.float32)
        b = T.alloc_shared((2, 8), T.float32)
        c = T.alloc_shared((2, 4, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k in T.Parallel(2, 4, 8):
            c[i, j, k] = a[i, j, k] + b[i, k]
        T.copy(c, C)


@T.prim_func
def noncontig_trailing_gap_shared(
    A: T.Tensor((2, 3, 4, 5), T.float32),
    B: T.Tensor((2, 4), T.float32),
    C: T.Tensor((2, 3, 4, 5), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 3, 4, 5), T.float32)
        b = T.alloc_shared((2, 4), T.float32)
        c = T.alloc_shared((2, 3, 4, 5), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k, l in T.Parallel(2, 3, 4, 5):
            c[i, j, k, l] = a[i, j, k, l] + b[i, k]
        T.copy(c, C)


@T.prim_func
def noncontig_scalar_shared(
    B: T.Tensor((2, 8), T.float32),
    C: T.Tensor((2, 4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        b = T.alloc_shared((2, 8), T.float32)
        c = T.alloc_shared((2, 4, 8), T.float32)
        T.copy(B, b)
        for i, j, k in T.Parallel(2, 4, 8):
            c[i, j, k] = 2.0 + b[i, k]
        T.copy(c, C)


@T.prim_func
def noncontig_unary_shared(
    B: T.Tensor((2, 8), T.float32),
    C: T.Tensor((2, 4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        b = T.alloc_shared((2, 8), T.float32)
        c = T.alloc_shared((2, 4, 8), T.float32)
        T.copy(B, b)
        for i, j, k in T.Parallel(2, 4, 8):
            c[i, j, k] = T.exp(b[i, k])
        T.copy(c, C)


@T.prim_func
def dual_noncontig_shared(
    B: T.Tensor((2, 8), T.float32),
    D: T.Tensor((2, 8), T.float32),
    C: T.Tensor((2, 4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        b = T.alloc_shared((2, 8), T.float32)
        d = T.alloc_shared((2, 8), T.float32)
        c = T.alloc_shared((2, 4, 8), T.float32)
        T.copy(B, b)
        T.copy(D, d)
        for i, j, k in T.Parallel(2, 4, 8):
            c[i, j, k] = b[i, k] + d[i, k]
        T.copy(c, C)


def test_emit_noncontiguous_broadcast():
    # K71: the operand's output axes are recorded explicitly.
    text = emit_prim_func(noncontig_bcast_shared)
    assert "broadcast = 4 : i32" in text
    assert "axes = array<i64: 0, 2>" in text


def test_lower_noncontiguous_broadcast(tmp_path):
    # Split on the leading operand axis, then one inner-broadcast VV per row.
    text = _lower_ok(tmp_path, noncontig_bcast_shared)
    assert text.count("tx81.addvv") == 8


def test_lower_noncontiguous_trailing_gap(tmp_path):
    # A trailing gap leaves one VS per prefix position in the 2-D sub-block.
    text = _lower_ok(tmp_path, noncontig_trailing_gap_shared)
    assert text.count("tx81.addvs") == 24


def test_lower_noncontiguous_scalar(tmp_path):
    # A scalar combined with a non-contiguous operand is filled into a
    # full-shape temporary first.
    text = _lower_ok(tmp_path, noncontig_scalar_shared)
    assert "tx81.memset" in text
    assert "tx81.addvv" in text


def test_emit_rejects_unary_over_noncontiguous():
    with pytest.raises(EmitError, match="full-shape input for unary"):
        emit_prim_func(noncontig_unary_shared)


def test_emit_rejects_two_noncontiguous_operands():
    with pytest.raises(EmitError, match="one non-contiguous broadcast operand"):
        emit_prim_func(dual_noncontig_shared)


@T.prim_func
def fused_chain_shared(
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
            c[i] = (a[i] * 2.0 + b[i]) * 3.0 - a[i]
        T.copy(c, C)


@T.prim_func
def scalar_broadcast_shared(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((8,), T.float32),
    C: T.Tensor((16, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        b = T.alloc_shared((8,), T.float32)
        c = T.alloc_shared((16, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j in T.Parallel(16, 8):
            c[i, j] = a[i] * 2.0 + b[j]
        T.copy(c, C)


def test_emit_reuses_fused_temporaries():
    # K15: the chain's three node temporaries collapse to one buffer that the
    # next node writes in place.
    import re

    text = emit_prim_func(fused_chain_shared)
    assert text.count("xta.alloc") == 4  # a, b, c + one reused temporary
    assert text.count("xta.elementwise") == 4
    # At least one node writes its result into its left operand.
    pairs = re.findall(r"xta\.elementwise ins\(%(\w+)[^)]*\), %(\w+)", text)
    assert any(source == destination for source, destination in pairs)


def test_emit_scales_broadcast_operand_in_place():
    # K16: a[i] * 2.0 runs on the small [16] buffer instead of materializing
    # a[i] to the full [16, 8] shape first.
    text = emit_prim_func(scalar_broadcast_shared)
    assert "memref<16xf32> -> memref<16xf32>" in text
    assert text.count("xta.alloc") == 4  # a, b, c + the small scaled operand
    assert text.count("xta.fill") == 1
    assert text.count("xta.elementwise") == 3


@T.prim_func
def dual_broadcast_add_shared(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((8,), T.float32),
    C: T.Tensor((16, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        b = T.alloc_shared((8,), T.float32)
        c = T.alloc_shared((16, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j in T.Parallel(16, 8):
            c[i, j] = a[i] + b[j]
        T.copy(c, C)


@T.prim_func
def dual_broadcast_mul_shared(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((8,), T.float32),
    C: T.Tensor((16, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        b = T.alloc_shared((8,), T.float32)
        c = T.alloc_shared((16, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j in T.Parallel(16, 8):
            c[i, j] = a[i] * b[j]
        T.copy(c, C)


@T.prim_func
def dual_broadcast_sub_shared(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((8,), T.float32),
    C: T.Tensor((16, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        b = T.alloc_shared((8,), T.float32)
        c = T.alloc_shared((16, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j in T.Parallel(16, 8):
            c[i, j] = a[i] - b[j]
        T.copy(c, C)


@T.prim_func
def broadcast_left_sub_shared(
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


@T.prim_func
def middle_broadcast_shared(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((8,), T.float32),
    C: T.Tensor((2, 16, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        b = T.alloc_shared((8,), T.float32)
        c = T.alloc_shared((2, 16, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k in T.Parallel(2, 16, 8):
            c[i, j, k] = a[j] + b[k]
        T.copy(c, C)


@T.prim_func
def noncontig_broadcast_shared(
    A: T.Tensor((2, 8), T.float32),
    B: T.Tensor((3,), T.float32),
    C: T.Tensor((2, 3, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 8), T.float32)
        b = T.alloc_shared((3,), T.float32)
        c = T.alloc_shared((2, 3, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k in T.Parallel(2, 3, 8):
            c[i, j, k] = a[i, k] + b[j]
        T.copy(c, C)


@T.prim_func
def aliased_output_broadcast_shared(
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


def test_emit_dual_broadcast_uses_output():
    # K82: both operands are broadcasts, so the expanded side is written into
    # the output instead of two full-shape temporaries.
    for kernel in (dual_broadcast_add_shared, dual_broadcast_mul_shared, dual_broadcast_sub_shared):
        text = emit_prim_func(kernel)
        assert text.count("xta.alloc") == 3  # a, b, c only
        assert text.count("xta.fill") == 1
        assert text.count("xta.elementwise") == 2


def test_emit_dual_broadcast_expands_inner_side():
    # K82: an inner expansion is pure VV, while an outer expansion adds an SPM
    # invalidation and one CPU scalar load per row, so the inner side is the
    # one materialized.
    text = emit_prim_func(dual_broadcast_add_shared)
    first = next(line for line in text.splitlines() if "xta.elementwise" in line)
    assert "memref<8xf32>" in first
    assert "broadcast = 2 : i32" in first  # inner


def test_emit_keeps_operand_order_for_broadcast_left():
    # A non-commutative operation with the full buffer on the right cannot put
    # it first; the broadcast side is expanded instead (previously the operands
    # were silently swapped).
    text = emit_prim_func(broadcast_left_sub_shared)
    assert text.count("xta.elementwise") == 2
    sub = [line for line in text.splitlines() if "op = 1 : i32" in line]
    assert len(sub) == 1
    assert "broadcast = 0 : i32" in sub[0]


@T.prim_func
def noncontig_left_sub_shared(
    A: T.Tensor((2, 8), T.float32),
    B: T.Tensor((2, 3, 8), T.float32),
    C: T.Tensor((2, 3, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 8), T.float32)
        b = T.alloc_shared((2, 3, 8), T.float32)
        c = T.alloc_shared((2, 3, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k in T.Parallel(2, 3, 8):
            c[i, j, k] = a[i, k] - b[i, j, k]
        T.copy(c, C)


def test_emit_keeps_operand_order_for_noncontiguous_left():
    # The axes form computes "full op axes", so an axes operand on the left of
    # a subtraction must be materialized instead of being swapped to the right.
    text = emit_prim_func(noncontig_left_sub_shared)
    assert text.count("xta.elementwise") == 2
    sub = [line for line in text.splitlines() if "op = 1 : i32" in line]
    assert len(sub) == 1
    assert "broadcast = 0 : i32" in sub[0]


def test_emit_middle_broadcast_uses_output():
    # K14 + K82: the trailing full-shape expansion goes into the output.
    text = emit_prim_func(middle_broadcast_shared)
    assert text.count("xta.alloc") == 4  # a, b, c + one intermediate
    assert text.count("xta.fill") == 2


def test_emit_noncontiguous_broadcast_uses_output():
    # K71 + K82: the other side is expanded into the output before the axes op.
    text = emit_prim_func(noncontig_broadcast_shared)
    assert text.count("xta.alloc") == 4  # a, b, c + one intermediate
    assert text.count("xta.fill") == 2


def test_emit_does_not_fill_a_read_output():
    # K82: the output is also a full operand of this store, so expanding into
    # it would destroy the input; a temporary must be used instead.
    import re

    text = emit_prim_func(aliased_output_broadcast_shared)
    store_target = re.search(r"xta\.copy %(\w+), %arg2", text).group(1)
    fills = re.findall(r"xta\.fill %(\w+)", text)
    assert fills
    assert store_target not in fills


def test_lower_dual_broadcast_uses_only_spm_runs(tmp_path):
    # K82: the expansion into the output lowers to one memset plus contiguous
    # vector runs; the real operation then combines the outer operand.
    lowered = _lower_ok(tmp_path, dual_broadcast_add_shared)
    assert lowered.count("tx81.memset") == 1
    assert "tx81.addvv" in lowered
    assert "tx81.addvs" in lowered
    assert "tx81.gatherscatter" not in lowered


@T.prim_func
def div_buffer_shared(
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
            c[i] = a[i] / b[i]
        T.copy(c, C)


@T.prim_func
def div_scalar_right_shared(
    A: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        c = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        for i in T.Parallel(16):
            c[i] = a[i] / 3.0
        T.copy(c, C)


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


def test_lower_division_uses_reciprocal(tmp_path):
    # The CT divider keeps about 10 mantissa bits, so a / b is a * recip(b).
    text = _lower_ok(tmp_path, div_buffer_shared)
    assert "tx81.recipvv" in text
    assert "tx81.mulvv" in text
    assert "tx81.div" not in text

    # A constant divisor folds into one scalar multiply by its reciprocal.
    text = _lower_ok(tmp_path, div_scalar_right_shared)
    assert "tx81.mulvs" in text
    assert "tx81.div" not in text


def test_emit_unit_extent_parallel():
    # TVM spells the unit loop's uses as 0 while keeping the loop; both spellings
    # must be accepted as the same axis.
    text = emit_prim_func(unit_extent_parallel_kernel)
    assert "xta.elementwise" in text


def test_emit_bare_widening_cast():
    # f32[i] = cast(f16, a[i]) is a widening conversion store, not an expression.
    text = emit_prim_func(bare_widening_cast_kernel)
    assert "xta.elementwise" in text


@T.prim_func
def int8_quant_store_kernel(
    A: T.Tensor((16,), T.float32),
    Q: T.Tensor((16,), T.int8),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        q = T.alloc_shared((16,), T.int8)
        T.copy(A, a)
        for i in T.Parallel(16):
            q[i] = T.cast(T.max(T.min(a[i], 127.0), -127.0), "int8")
        T.copy(q, Q)


def test_lower_int8_rounding_option(tmp_path):
    # The conversion instruction takes its rounding mode as an operand; the pass
    # option switches truncation (1, the default) to nearest even (0).
    text = _lower_ok(tmp_path, int8_quant_store_kernel)
    assert "tx81.fp32_int8" in text
    assert "rnd = 1" in text

    completed = _lower(
        tmp_path,
        int8_quant_store_kernel,
        "--xta-spm-allocate",
        "--xta-to-tx81=int8-round-nearest=true",
    )
    assert completed.returncode == 0, completed.stderr
    assert "rnd = 0" in completed.stdout


# ---------------------------------------------------------------------------
# Comparisons: the relation op writes an f32 1.0/0.0 mask.


@T.prim_func
def gt_shared(
    A: T.Tensor((16,), T.float16),
    B: T.Tensor((16,), T.float16),
    C: T.Tensor((16,), "int8"),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float16)
        b = T.alloc_shared((16,), T.float16)
        c = T.alloc_shared((16,), "int8")
        T.copy(A, a)
        T.copy(B, b)
        for i in T.Parallel(16):
            c[i] = T.cast(a[i] > b[i], "int8")
        T.copy(c, C)


@T.prim_func
def scalar_left_shared(
    A: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), "int8"),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        c = T.alloc_shared((16,), "int8")
        T.copy(A, a)
        for i in T.Parallel(16):
            c[i] = T.cast(a[i] < 1.0, "int8")
        T.copy(c, C)


def test_emit_compare():
    text = emit_prim_func(gt_shared)
    assert "xta.elementwise" in text
    # Gt is elementwise kind 10; the mask is f32.
    assert "op = 10 : i32" in text


def test_lower_compare(tmp_path):
    text = _lower_ok(tmp_path, gt_shared)
    # The f16 operands widen to f32 shadows, then the relation runs in f32.
    assert "tx81.fp16_fp32" in text
    assert "tx81.gtvv" in text
    assert "{fmt = 5 : i32}" in text


def test_lower_compare_to_crt(tmp_path):
    completed = _lower(
        tmp_path,
        gt_shared,
        "--xta-spm-allocate",
        "--xta-to-tx81",
        "--tx81-to-llvm",
    )
    assert completed.returncode == 0, completed.stderr
    assert "llvm.call @__GreaterVV" in completed.stdout


@T.prim_func
def triang_shared(
    A: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        c = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        for i in T.Parallel(16):
            c[i] = T.sin(a[i]) + T.cos(a[i]) + T.erf(a[i])
        T.copy(c, C)


def test_lower_trig_unary_ops(tmp_path):
    completed = _lower(
        tmp_path,
        triang_shared,
        "--xta-spm-allocate",
        "--xta-to-tx81",
        "--tx81-to-llvm",
    )
    assert completed.returncode == 0, completed.stderr
    assert "llvm.call @__Sin" in completed.stdout
    assert "llvm.call @__Cos" in completed.stdout
    assert "llvm.call @__Erf" in completed.stdout


def test_lower_compare_swaps_a_scalar_left_operand(tmp_path):
    # ``1.0 > a`` becomes ``a < 1.0`` so the relation takes the buffer first.
    text = _lower_ok(tmp_path, scalar_left_shared)
    assert "tx81.ltvs" in text
    assert "tx81.gtvs" not in text
