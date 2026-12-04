"""Kernels for the SPM slack gate.

Kept in a module without ``from __future__ import annotations``: the eager
TileLang DSL evaluates the parameter annotations (``T.Tensor(...)``) at
definition time, and postponed evaluation turns them into strings.
"""

import tilelang.language as T


def build_kernel(m: int, n: int, k: int, bm: int, bn: int, bk: int):
    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), T.float16),
        B: T.Tensor((k, n), T.float16),
        C: T.Tensor((m, n), T.float16),
    ):
        with T.Kernel(T.ceildiv(n, bn), T.ceildiv(m, bm)) as (bx, by):
            a = T.alloc_shared((bm, bk), T.float16)
            b = T.alloc_shared((bk, bn), T.float16)
            c = T.alloc_fragment((bm, bn), T.float32)
            T.clear(c)
            for kk in T.Pipelined(T.ceildiv(k, bk), num_stages=1):
                T.copy(A[by * bm, kk * bk], a)
                T.copy(B[kk * bk, bx * bn], b)
                T.gemm(a, b, c)
            c_out = T.alloc_shared((bm, bn), T.float16)
            for i, j in T.Parallel(bm, bn):
                c_out[i, j] = T.cast(c[i, j], T.float16)
            T.copy(c_out, C[by * bm, bx * bn])

    return kernel
