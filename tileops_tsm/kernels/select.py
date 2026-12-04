"""Select-family operators, composed from exact 0/1 arithmetic.

A bool tensor's storage is one byte holding 0 or 1. With that mask ``m``::

    where(m, a, b)       = a * m + (b - b * m)
    masked_fill(x, m, v) = x - x * m + v * m

Both forms are exact for ``m`` in {0, 1}: the masked product is either the value
itself or a true zero, so the subtraction and addition only add an exact zero.
The arithmetic runs in f32 (the integer mask is widened by the elementwise
lowering), and the store narrows once to the output dtype.
"""

import torch

import tilelang.language as T

from ..common import Kernel, OutputSpec, broadcast_shape, compile, row_plan, tl_dtype
from ..device import facts_of
from ..errors import refuse
from .elementwise import _full, _inner, _operand_view, _outer, _plan

__all__ = ["BUILDERS"]


def _require_float_operand(op: str, spec) -> None:
    if not spec.dtype.is_floating_point:
        raise refuse(op, "dtype.unsupported", f"{op} serves float operands; got {spec.dtype}")


def _require_mask(op: str, spec) -> None:
    if spec.dtype != torch.bool:
        raise refuse(op, "dtype.mask", f"{op} takes a bool mask; got {spec.dtype}")


def _kernel_dtype(op: str, spec) -> str:
    return "int8" if spec.dtype == torch.bool else tl_dtype(spec.dtype, op)


def _layout3(op: str, specs, out_shape):
    layout = _plan(op, specs, out_shape)
    if layout.flat:
        raise refuse(op, "broadcast.flat", "a flat output with a mask and two operands is not planned yet")
    return layout


def _input_pre(spec, kind, out_shape, layout, kernel_dtype):
    view, transform = _operand_view(spec, kind, out_shape, layout)
    if kernel_dtype == "int8":
        return view, lambda tensor: transform(tensor.view(torch.int8))
    return view, transform


def _select3(op: str, specs, expr, out_spec) -> Kernel:
    for spec in specs:
        if spec.dtype == torch.bool:
            _require_mask(op, spec)
        else:
            _require_float_operand(op, spec)
    out_shape = broadcast_shape(*(tuple(spec.shape) for spec in specs))
    layout = _layout3(op, specs, out_shape)
    device = out_spec.device
    budget = facts_of(device).spm_budget
    rows, inner = layout.rows, layout.inner
    plan = row_plan(op, layout.rows_per_active, inner, 4, 10, budget)
    rpb, cpb = plan.rows_per_block, plan.inner_per_block
    dto = tl_dtype(out_spec.dtype, op)
    operand_views = [_input_pre(spec, kind, out_shape, layout, _kernel_dtype(op, spec)) for spec, kind in zip(specs, layout.kinds)]
    views = [view for view, _ in operand_views]
    pre = [transform for _, transform in operand_views]
    dts = [_kernel_dtype(op, spec) for spec in specs]

    @T.prim_func
    def kernel(
        P0: T.Tensor(views[0], dts[0]),
        P1: T.Tensor(views[1], dts[1]),
        P2: T.Tensor(views[2], dts[2]),
        O: T.Tensor((rows, inner), dto),
    ):
        with T.Kernel(plan.col_blocks, plan.row_blocks, layout.active_extent, threads=32) as (bx, by, bz):
            o = T.alloc_shared((rpb, cpb), dto)
            if layout.kinds[0] == "full":
                m0 = T.alloc_shared((rpb, cpb), dts[0])
                T.copy(P0[bz * layout.rows_per_active + by * rpb, bx * cpb], m0)
                first = (_full, m0)
            elif layout.kinds[0] == "inner":
                m1 = T.alloc_shared((cpb,), dts[0])
                T.copy(P0[bx * cpb], m1)
                first = (_inner, m1)
            elif layout.kinds[0] == "axes_inner":
                m1 = T.alloc_shared((cpb,), dts[0])
                T.copy(P0[bz, bx * cpb], m1)
                first = (_inner, m1)
            else:
                m2 = T.alloc_shared((rpb,), dts[0])
                T.copy(P0[bz * layout.rows_per_active + by * rpb], m2)
                first = (_outer, m2)
            if layout.kinds[1] == "full":
                a0 = T.alloc_shared((rpb, cpb), dts[1])
                T.copy(P1[bz * layout.rows_per_active + by * rpb, bx * cpb], a0)
                second = (_full, a0)
            elif layout.kinds[1] == "inner":
                a1 = T.alloc_shared((cpb,), dts[1])
                T.copy(P1[bx * cpb], a1)
                second = (_inner, a1)
            elif layout.kinds[1] == "axes_inner":
                a1 = T.alloc_shared((cpb,), dts[1])
                T.copy(P1[bz, bx * cpb], a1)
                second = (_inner, a1)
            else:
                a2 = T.alloc_shared((rpb,), dts[1])
                T.copy(P1[bz * layout.rows_per_active + by * rpb], a2)
                second = (_outer, a2)
            if layout.kinds[2] == "full":
                b0 = T.alloc_shared((rpb, cpb), dts[2])
                T.copy(P2[bz * layout.rows_per_active + by * rpb, bx * cpb], b0)
                third = (_full, b0)
            elif layout.kinds[2] == "inner":
                b1 = T.alloc_shared((cpb,), dts[2])
                T.copy(P2[bx * cpb], b1)
                third = (_inner, b1)
            elif layout.kinds[2] == "axes_inner":
                b1 = T.alloc_shared((cpb,), dts[2])
                T.copy(P2[bz, bx * cpb], b1)
                third = (_inner, b1)
            else:
                b2 = T.alloc_shared((rpb,), dts[2])
                T.copy(P2[bz * layout.rows_per_active + by * rpb], b2)
                third = (_outer, b2)
            for i, j in T.Parallel(rpb, cpb):
                o[i, j] = T.cast(
                    expr(
                        first[0](first[1], i, j),
                        second[0](second[1], i, j),
                        third[0](third[1], i, j),
                    ),
                    dto,
                )
            T.copy(o, O[bz * layout.rows_per_active + by * rpb, bx * cpb])

    fn = compile(kernel, device)
    return Kernel(
        fn,
        [OutputSpec(out_shape, out_spec.dtype)],
        device,
        op=op,
        pre=pre,
        out_pre=lambda t: t.reshape((rows, inner)),
    )


def _where_builder(*specs, **params):
    op = "WhereFwdOp"
    del params
    mask, a, b = specs

    def expr(m, x, y):
        return T.if_then_else(m != 0, x, y)

    return _select3(op, specs, expr, a)


def _fill_scalar_expr(x, mask, value):
    """``mask ? value : x`` as one expression tree (no statements)."""

    return T.if_then_else(mask != 0, value, x)


def _masked_fill_scalar(*specs, **params):
    op = "MaskedFillScalarFwdOp"
    x, mask = specs
    value = float(params.get("value", 0.0))
    _require_mask(op, mask)
    _require_float_operand(op, x)
    out_shape = broadcast_shape(tuple(x.shape), tuple(mask.shape))
    layout = _plan(op, (x, mask), out_shape)
    if layout.flat:
        raise refuse(op, "broadcast.flat", "a flat output with a mask is not planned yet")
    device = x.device
    budget = facts_of(device).spm_budget
    rows, inner = layout.rows, layout.inner
    plan = row_plan(op, layout.rows_per_active, inner, 4, 10, budget)
    rpb, cpb = plan.rows_per_block, plan.inner_per_block
    dto = tl_dtype(x.dtype, op)
    operand_views = [_input_pre(spec, kind, out_shape, layout, _kernel_dtype(op, spec)) for spec, kind in zip((x, mask), layout.kinds)]
    views = [view for view, _ in operand_views]
    pre = [transform for _, transform in operand_views]
    dts = [_kernel_dtype(op, spec) for spec in (x, mask)]

    @T.prim_func
    def kernel(
        X: T.Tensor(views[0], dts[0]),
        M: T.Tensor(views[1], dts[1]),
        O: T.Tensor((rows, inner), dto),
    ):
        with T.Kernel(plan.col_blocks, plan.row_blocks, layout.active_extent, threads=32) as (bx, by, bz):
            o = T.alloc_shared((rpb, cpb), dto)
            if layout.kinds[0] == "full":
                x0 = T.alloc_shared((rpb, cpb), dts[0])
                T.copy(X[bz * layout.rows_per_active + by * rpb, bx * cpb], x0)
                first = (_full, x0)
            elif layout.kinds[0] == "inner":
                x1 = T.alloc_shared((cpb,), dts[0])
                T.copy(X[bx * cpb], x1)
                first = (_inner, x1)
            elif layout.kinds[0] == "axes_inner":
                x1 = T.alloc_shared((cpb,), dts[0])
                T.copy(X[bz, bx * cpb], x1)
                first = (_inner, x1)
            else:
                x2 = T.alloc_shared((rpb,), dts[0])
                T.copy(X[bz * layout.rows_per_active + by * rpb], x2)
                first = (_outer, x2)
            if layout.kinds[1] == "full":
                m0 = T.alloc_shared((rpb, cpb), dts[1])
                T.copy(M[bz * layout.rows_per_active + by * rpb, bx * cpb], m0)
                second = (_full, m0)
            elif layout.kinds[1] == "inner":
                m1 = T.alloc_shared((cpb,), dts[1])
                T.copy(M[bx * cpb], m1)
                second = (_inner, m1)
            elif layout.kinds[1] == "axes_inner":
                m1 = T.alloc_shared((cpb,), dts[1])
                T.copy(M[bz, bx * cpb], m1)
                second = (_inner, m1)
            else:
                m2 = T.alloc_shared((rpb,), dts[1])
                T.copy(M[bz * layout.rows_per_active + by * rpb], m2)
                second = (_outer, m2)
            for i, j in T.Parallel(rpb, cpb):
                o[i, j] = T.cast(
                    _fill_scalar_expr(
                        first[0](first[1], i, j),
                        second[0](second[1], i, j),
                        value,
                    ),
                    dto,
                )
            T.copy(o, O[bz * layout.rows_per_active + by * rpb, bx * cpb])

    fn = compile(kernel, device)
    return Kernel(
        fn,
        [OutputSpec(out_shape, x.dtype)],
        device,
        op=op,
        pre=pre,
        out_pre=lambda t: t.reshape((rows, inner)),
    )


BUILDERS = {
    "WhereFwdOp": _where_builder,
    "MaskedFillScalarFwdOp": _masked_fill_scalar,
}
