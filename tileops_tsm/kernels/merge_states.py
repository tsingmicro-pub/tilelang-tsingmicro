"""Merge two partial attention states with the stable fp32 formula.

For each ``(token, head)`` the merged log-sum-exp is the larger input one, the
two states are renormalized against it, and the values are combined by their
normalized weights. A state at ``-inf`` contributes nothing (its weight is
``exp(-inf) = 0``), which matches the reference's explicit zeroing.
"""

import torch

import tilelang.language as T

from ..common import compile, require_float, row_plan, tl_dtype
from ..device import device_guard, facts_of
from ..errors import refuse

__all__ = ["BUILDERS"]


def _merge_kernel(
    op: str,
    device,
    rows: int,
    heads: int,
    dim: int,
    dtype: torch.dtype,
    base2: bool,
):
    """A block covers a whole ``(token, head)`` row of ``dim`` values."""

    plan = row_plan(op, rows, dim, 4, 8, facts_of(device).spm_budget)
    if plan.col_blocks != 1 or plan.inner_per_block != dim:
        raise refuse(op, "shape.spm", f"a {dim}-wide state does not fit one SPM tile")
    rpb = plan.rows_per_block
    blocks = plan.row_blocks
    dt = tl_dtype(dtype, op)

    @T.prim_func
    def kernel(
        VA: T.Tensor((rows, dim), dt),
        SA: T.Tensor((rows,), "float32"),
        VB: T.Tensor((rows, dim), dt),
        SB: T.Tensor((rows,), "float32"),
        V: T.Tensor((rows, dim), dt),
        S: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(blocks, threads=32) as bx:
            va = T.alloc_shared((rpb, dim), dt)
            vb = T.alloc_shared((rpb, dim), dt)
            fa = T.alloc_shared((rpb, dim), "float32")
            fb = T.alloc_shared((rpb, dim), "float32")
            o = T.alloc_shared((rpb, dim), dt)
            sa = T.alloc_shared((rpb,), "float32")
            sb = T.alloc_shared((rpb,), "float32")
            maximum = T.alloc_shared((rpb,), "float32")
            wa = T.alloc_shared((rpb,), "float32")
            wb = T.alloc_shared((rpb,), "float32")
            total = T.alloc_shared((rpb,), "float32")
            merged = T.alloc_shared((rpb,), "float32")
            T.copy(VA[bx * rpb, 0], va)
            T.copy(VB[bx * rpb, 0], vb)
            T.copy(SA[bx * rpb], sa)
            T.copy(SB[bx * rpb], sb)
            for i in T.Parallel(rpb):
                # max(-inf, -inf) is -inf; the reference substitutes 0 there.
                maximum[i] = T.max(sa[i], sb[i])
            for i, j in T.Parallel(rpb, dim):
                fa[i, j] = T.if_then_else(sa[i] == T.cast(-3.4028234663852886e38, "float32"), 0.0, T.cast(va[i, j], "float32"))
            for i, j in T.Parallel(rpb, dim):
                fb[i, j] = T.if_then_else(sb[i] == T.cast(-3.4028234663852886e38, "float32"), 0.0, T.cast(vb[i, j], "float32"))
            if base2:
                for i in T.Parallel(rpb):
                    wa[i] = T.exp2(sa[i] - maximum[i])
                for i in T.Parallel(rpb):
                    wb[i] = T.exp2(sb[i] - maximum[i])
            else:
                for i in T.Parallel(rpb):
                    wa[i] = T.exp(sa[i] - maximum[i])
                for i in T.Parallel(rpb):
                    wb[i] = T.exp(sb[i] - maximum[i])
            for i in T.Parallel(rpb):
                total[i] = wa[i] + wb[i]
            for i in T.Parallel(rpb):
                # The reference clamps the denominator at 1 so an all -inf pair stays finite.
                total[i] = T.max(total[i], 1.0)
            for i, j in T.Parallel(rpb, dim):
                o[i, j] = T.cast(fa[i, j] * (wa[i] / total[i]) + fb[i, j] * (wb[i] / total[i]), dt)
            if base2:
                for i in T.Parallel(rpb):
                    merged[i] = T.log2(total[i]) + maximum[i]
            else:
                for i in T.Parallel(rpb):
                    merged[i] = T.log(total[i]) + maximum[i]
            T.copy(o, V[bx * rpb, 0])
            T.copy(merged, S[bx * rpb])

    return compile(kernel, device)


def _merge_builder(*specs, **params):
    op = "MergeAttentionStatesFwdOp"
    v_a, s_a, v_b, s_b = specs
    require_float(v_a.dtype, op)
    if tuple(v_a.shape) != tuple(v_b.shape):
        raise refuse(op, "shape.values", "the two states must share a shape")
    if tuple(s_a.shape) != tuple(v_a.shape[:-1]) or tuple(s_b.shape) != tuple(v_b.shape[:-1]):
        raise refuse(op, "shape.lse", "each lse must hold one scalar per (token, head)")
    if len(v_a.shape) != 3:
        raise refuse(op, "shape.rank", "a state is [tokens, heads, dim]")
    tokens, heads, dim = (int(v) for v in v_a.shape)
    base = params.get("lse_base", "e")
    if base not in ("e", "2"):
        raise refuse(op, "param.lse_base", f"unsupported lse_base {base!r}")
    device = v_a.device
    rows = tokens * heads
    kernel = _merge_kernel(op, device, rows, heads, dim, v_a.dtype, base == "2")

    class _Callable:
        def __call__(self, value_a, lse_a, value_b, lse_b, **writes):
            del writes
            values = torch.empty((rows, dim), dtype=value_a.dtype, device=device)
            merged = torch.empty((rows,), dtype=torch.float32, device=device)
            with device_guard(device):
                kernel(
                    value_a.reshape(rows, dim),
                    lse_a.reshape(rows),
                    value_b.reshape(rows, dim),
                    lse_b.reshape(rows),
                    values,
                    merged,
                )
            return (
                values.reshape(tokens, heads, dim),
                merged.reshape(tokens, heads),
            )

    return _Callable()


BUILDERS = {"MergeAttentionStatesFwdOp": _merge_builder}
