"""Dense GEMM and batched GEMM kernels for TileOPs.

The problem is tiled over M and N with a K loop; the accumulator is f32 and the bias is
added in the epilogue, matching the TileOPs reference (an f32 product reduced in f32, then
cast to the input dtype).  Stored layouts follow the manifest:

- ``a`` is ``[M, K]``, or ``[K, M]`` when ``trans_a``;
- ``b`` is ``[K, N]``, or ``[N, K]`` when ``trans_b``;
- ``bias`` is ``[N]`` and is added to every row.

A batched problem runs every batch item in an unrolled serial loop, so all global indices
are a program id plus a compile-time constant.
"""

import torch

import tilelang.language as T

from ..common import Kernel, OutputSpec, compile, require_float, tl_dtype
from ..device import facts_of
from ..errors import refuse

__all__ = ["BUILDERS"]

_M_TILES = (128, 64, 32, 16, 8, 4)
_N_TILES = (128, 64, 32, 16, 8, 4)
_K_TILES = (512, 256, 128, 64, 32, 16, 8, 4)
_MAX_K_STEPS = 256


def _itemsize(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def _plan(op: str, m: int, n: int, k: int, dtype: torch.dtype, device: torch.device):
    """Pick block extents that divide the shape and fit one block's SPM.

    The estimate counts both operand tiles, the f32 accumulator and the channel-norm
    scratch the lowering may add for a non-tier channel extent.
    """
    budget = facts_of(device).spm_budget
    itemsize = _itemsize(dtype)
    for bm in _M_TILES:
        if m % bm:
            continue
        for bn in _N_TILES:
            if n % bn:
                continue
            for bk in _K_TILES:
                if k % bk or k // bk > _MAX_K_STEPS:
                    continue
                operands = (bm * bk + bk * bn) * itemsize
                scratch = (bm * bk + bk * bn + bm * bn) * 4
                accumulator = bm * bn * 4
                if operands + scratch + accumulator <= budget:
                    return bm, bn, bk
    raise refuse(
        op,
        "shape.tile",
        f"M={m}, N={n}, K={k} have no block tiling that fits the SPM budget for {dtype}",
    )


def _gemm_kernel(
    op: str,
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    trans_a: bool,
    trans_b: bool,
    device: torch.device,
):
    bm, bn, bk = _plan(op, m, n, k, dtype, device)
    dt = tl_dtype(dtype, op)
    a_shape = (k, m) if trans_a else (m, k)
    b_shape = (n, k) if trans_b else (k, n)
    a_tile = (bk, bm) if trans_a else (bm, bk)
    b_tile = (bn, bk) if trans_b else (bk, bn)
    steps = k // bk

    @T.prim_func
    def kernel(
        A: T.Tensor(a_shape, dt),
        B: T.Tensor(b_shape, dt),
        Bias: T.Tensor((n,), dt),
        O: T.Tensor((m, n), dt),
    ):
        with T.Kernel(n // bn, m // bm, threads=32) as (bx, by):
            a = T.alloc_shared(a_tile, dt)
            b = T.alloc_shared(b_tile, dt)
            c = T.alloc_fragment((bm, bn), "float32")
            bias = T.alloc_shared((bn,), dt)
            T.copy(Bias[bx * bn], bias)
            T.clear(c)
            for kk in T.Pipelined(steps, num_stages=1):
                if trans_a:
                    T.copy(A[kk * bk, by * bm], a)
                else:
                    T.copy(A[by * bm, kk * bk], a)
                if trans_b:
                    T.copy(B[bx * bn, kk * bk], b)
                else:
                    T.copy(B[kk * bk, bx * bn], b)
                T.gemm(a, b, c, transpose_A=trans_a, transpose_B=trans_b)
            out = T.alloc_shared((bm, bn), dt)
            for i, j in T.Parallel(bm, bn):
                out[i, j] = T.cast(
                    c[i, j] + T.cast(bias[j], "float32"),
                    dt,
                )
            T.copy(out, O[by * bm, bx * bn])

    return compile(kernel, device)


def _bmm_kernel(
    op: str,
    batch: int,
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    device: torch.device,
):
    bm, bn, bk = _plan(op, m, n, k, dtype, device)
    dt = tl_dtype(dtype, op)
    a_shape = (batch * m, k)
    b_shape = (batch * k, n)
    o_shape = (batch * m, n)
    steps = k // bk

    @T.prim_func
    def kernel(
        A: T.Tensor(a_shape, dt),
        B: T.Tensor(b_shape, dt),
        O: T.Tensor(o_shape, dt),
    ):
        with T.Kernel(n // bn, m // bm, threads=32) as (bx, by):
            a = T.alloc_shared((bm, bk), dt)
            b = T.alloc_shared((bk, bn), dt)
            c = T.alloc_fragment((bm, bn), "float32")
            out = T.alloc_shared((bm, bn), dt)
            # The batch axis is unrolled: every global index is a program id plus a
            # compile-time constant, which the emitter resolves.
            for item in T.serial(batch):
                T.clear(c)
                for kk in T.serial(steps):
                    T.copy(A[item * m + by * bm, kk * bk], a)
                    T.copy(B[item * k + kk * bk, bx * bn], b)
                    T.gemm(a, b, c)
                for i, j in T.Parallel(bm, bn):
                    out[i, j] = T.cast(c[i, j], dt)
                T.copy(out, O[item * m + by * bm, bx * bn])

    return compile(kernel, device)


def _zero_bias(n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.zeros((n,), dtype=dtype, device=device)


def _gemm_builder(*specs, **params):
    op = "GEMMFwdOp"
    a, b, bias = specs
    require_float(a.dtype, op)
    if b.dtype != a.dtype:
        raise refuse(op, "dtype.mixed", "the two operands have different dtypes")
    trans_a = bool(params.get("trans_a", False))
    trans_b = bool(params.get("trans_b", True))
    a_shape = tuple(a.shape)
    b_shape = tuple(b.shape)
    if trans_a:
        k, m = a_shape
    else:
        m, k = a_shape
    if trans_b:
        n = b_shape[0]
    else:
        n = b_shape[1]
    device = a.device
    fn = _gemm_kernel(op, m, n, k, a.dtype, trans_a, trans_b, device)
    dummy = _zero_bias(n, a.dtype, device) if bias is None else None
    return Kernel(
        fn,
        [OutputSpec((m, n), a.dtype)],
        device,
        op=op,
        pre=[
            lambda t: t.reshape(a_shape),
            lambda t: t.reshape(b_shape),
            (lambda t: t.reshape(n)) if bias is not None else (lambda t: t),
        ],
        fill_none=[None, None, dummy],
    )


def _bmm_builder(*specs, **params):
    del params
    op = "BMMFwdOp"
    a, b = specs
    require_float(a.dtype, op)
    if b.dtype != a.dtype:
        raise refuse(op, "dtype.mixed", "the two operands have different dtypes")
    batch, m, k = tuple(a.shape)
    if tuple(b.shape)[0] != batch or tuple(b.shape)[1] != k:
        raise refuse(op, "shape.batch", "the two operands disagree on the batch or K extent")
    n = int(tuple(b.shape)[2])
    device = a.device
    fn = _bmm_kernel(op, batch, m, n, k, a.dtype, device)
    return Kernel(
        fn,
        [OutputSpec((batch, m, n), a.dtype)],
        device,
        op=op,
        pre=[
            lambda t: t.reshape(batch * m, k),
            lambda t: t.reshape(batch * k, n),
        ],
        out_pre=lambda t: t.reshape(batch * m, n),
    )


BUILDERS = {
    "GEMMFwdOp": _gemm_builder,
    "BMMFwdOp": _bmm_builder,
}
