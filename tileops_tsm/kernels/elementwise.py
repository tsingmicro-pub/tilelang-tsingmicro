"""Elementwise kernels: one fused expression over a tiled broadcast plan."""

import dataclasses
from collections.abc import Callable, Sequence

import torch

import tilelang.language as T

from ..common import (
    Kernel,
    OutputSpec,
    broadcast_shape,
    compile,
    flat_plan,
    numel,
    require_float,
    row_plan,
    tl_dtype,
)
from ..device import facts_of
from ..errors import refuse

__all__ = ["BUILDERS"]

Expr = Callable[..., object]


def _full(buf, i, j):
    return buf[i, j]


def _inner(buf, i, j):
    return buf[j]


def _outer(buf, i, j):
    return buf[i]


def _device(spec):
    return spec.device


def _rows_of(shape: tuple[int, ...]) -> tuple[int, int]:
    return numel(shape[:-1]) if len(shape) > 1 else 1, int(shape[-1]) if shape else 1


def _classify(shape: tuple[int, ...], out_shape: tuple[int, ...]) -> tuple[str, tuple[int, ...]]:
    """How *shape* broadcasts into *out_shape* after squeezing unit axes.

    Returns the class and the active output axes. The classes map onto the
    kernel's two staging axes:

    - ``full``: every output axis is active;
    - ``inner``: the active axes are the output suffix (an inner vector,
      expanded to the kernel's inner block when the suffix is shorter);
    - ``outer``: the active axes are a prefix (a per-row vector);
    - ``middle``: active axes are leading but not a prefix, e.g. ``[256, 1, 1]``
      into ``[16, 256, 56, 56]``. The operand is constant along the last axis,
      so the host materializes one value per output row and the kernel reads it
      as an outer broadcast;
    - ``axes``: the last axis is active together with a non-leading axis, so
      neither a row nor an inner vector represents it. The emitter supports
      this shape (K71), but the flattened row plan does not;
    - ``scalar``/``invalid``: refused.
    """
    shape = tuple(shape)
    out_shape = tuple(out_shape)
    if shape == out_shape:
        return "full", tuple(range(len(out_shape)))
    if numel(shape) == 1:
        return "scalar", ()
    if not out_shape or len(shape) > len(out_shape):
        return "invalid", ()
    offset = len(out_shape) - len(shape)
    active = []
    for axis, extent in enumerate(shape):
        if extent == 1:
            continue
        if extent != out_shape[offset + axis]:
            return "invalid", ()
        active.append(offset + axis)
    if not active:
        return "scalar", ()
    if active == list(range(len(out_shape))):
        return "full", tuple(active)
    if active == list(range(len(out_shape) - len(active), len(out_shape))):
        return "inner", tuple(active)
    if active == list(range(len(active))):
        return "outer", tuple(active)
    if active[-1] != len(out_shape) - 1:
        return "middle", tuple(active)
    return "axes", tuple(active)


@dataclasses.dataclass(frozen=True)
class _Layout:
    kinds: list[str]
    flat: bool
    rows: int
    inner: int
    suffix: tuple[int, ...]
    # 1 for a plain layout; for an axes operand, the extent of the active
    # leading axis and the rows per active coordinate (rows / extent).
    active_extent: int = 1
    rows_per_active: int = 0


def _plan(op: str, specs: Sequence, out_shape: tuple[int, ...]) -> _Layout:
    """The broadcast classes and the (rows, inner) split of the output.

    An inner operand may span more than the last axis (for example a ``[512,
    512]`` condition into ``[8, 16, 512, 512]``); the split then keeps the
    longest such suffix as one inner extent.
    """
    classes = [_classify(tuple(spec.shape), out_shape) for spec in specs]
    kinds = [kind for kind, _ in classes]
    if "invalid" in kinds:
        raise refuse(
            op,
            "broadcast.shape",
            "the operand shape is not broadcastable to the output shape",
            shapes=[tuple(spec.shape) for spec in specs],
        )
    if "scalar" in kinds:
        raise refuse(
            op,
            "broadcast.scalar_tensor",
            "a one-element tensor operand needs a runtime scalar broadcast, which the vector engine cannot read from a buffer lane",
        )
    suffix = 1
    for kind, active in classes:
        if kind == "inner":
            suffix = max(suffix, len(active))
    suffix_shape = tuple(out_shape[-suffix:])
    inner = numel(suffix_shape)
    rows = numel(out_shape[:-suffix]) if len(out_shape) > suffix else 1
    flat = inner == 1 or len(out_shape) <= 1

    active_extent = 1
    rows_per_active = rows
    axes_indices = [index for index, kind in enumerate(kinds) if kind == "axes"]
    if axes_indices:
        if len(axes_indices) > 1:
            raise refuse(
                op,
                "broadcast.axes",
                "only one operand may be active on the last axis and a non-leading axis",
                shapes=[tuple(spec.shape) for spec in specs],
            )
        index = axes_indices[0]
        active = classes[index][1]
        if active != (0, len(out_shape) - 1) or suffix != 1 or flat:
            raise refuse(
                op,
                "broadcast.axes",
                "the supported axes shape is active on axis 0 and the last axis, with a "
                "one-axis inner block; other non-contiguous operands must be materialized",
                shapes=[tuple(spec.shape) for spec in specs],
            )
        active_extent = out_shape[0]
        rows_per_active = rows // active_extent
        # Each block pins the axis-0 coordinate to a grid axis and reads only the
        # last-axis slice, which is an ordinary inner vector.
        kinds[index] = "axes_inner"

    return _Layout(kinds, flat, rows, inner, suffix_shape, active_extent, rows_per_active)


def _unary(op: str, x, expr: Callable, *, inplace: bool = False, buffers: int = 4) -> Kernel:
    require_float(x.dtype, op)
    dt = tl_dtype(x.dtype, op)
    if op in F32_ROUNDED_UNARY and dt in ("float16", "bfloat16"):
        narrow = dt

        def expr(value, _inner=expr, _dt=narrow):
            return T.cast(_inner(T.cast(value, "float32")), _dt)

    shape = tuple(x.shape)
    device = x.device
    budget = facts_of(device).spm_budget
    flat = len(shape) <= 1 or shape[-1] == 1
    if flat:
        total = numel(shape)
        plan = flat_plan(op, total, 4, buffers, budget)
        view = (total,)

        @T.prim_func
        def kernel(X: T.Tensor(view, dt), O: T.Tensor(view, dt)):
            with T.Kernel(plan.blocks, threads=32) as bx:
                a = T.alloc_shared((plan.tile,), dt)
                o = T.alloc_shared((plan.tile,), dt)
                T.copy(X[bx * plan.tile], a)
                for j in T.Parallel(plan.tile):
                    o[j] = expr(a[j])
                if inplace:
                    T.copy(o, X[bx * plan.tile])
                else:
                    T.copy(o, O[bx * plan.tile])

        fn = compile(kernel, device)
        return Kernel(
            fn,
            [] if inplace else [OutputSpec(shape, x.dtype)],
            device,
            op=op,
            pre=[lambda t: t.reshape(view)],
            out_pre=None if inplace else (lambda t: t.reshape(view)),
            inplace=0 if inplace else None,
        )

    rows, inner = _rows_of(shape)
    plan = row_plan(op, rows, inner, 4, buffers, budget)
    view = (rows, inner)
    rpb, cpb = plan.rows_per_block, plan.inner_per_block

    @T.prim_func
    def kernel(X: T.Tensor(view, dt), O: T.Tensor(view, dt)):
        with T.Kernel(plan.col_blocks, plan.row_blocks, threads=32) as (bx, by):
            a = T.alloc_shared((rpb, cpb), dt)
            o = T.alloc_shared((rpb, cpb), dt)
            T.copy(X[by * rpb, bx * cpb], a)
            for i, j in T.Parallel(rpb, cpb):
                o[i, j] = expr(a[i, j])
            if inplace:
                T.copy(o, X[by * rpb, bx * cpb])
            else:
                T.copy(o, O[by * rpb, bx * cpb])

    fn = compile(kernel, device)
    return Kernel(
        fn,
        [] if inplace else [OutputSpec(shape, x.dtype)],
        device,
        op=op,
        pre=[lambda t: t.reshape(view)],
        out_pre=None if inplace else (lambda t: t.reshape(view)),
        inplace=0 if inplace else None,
    )


def _predicate(op: str, x, expr: Callable) -> Kernel:
    """A unary comparison serving a bool result stored as an int8 0/1 mask."""

    require_float(x.dtype, op)
    dt = tl_dtype(x.dtype, op)
    shape = tuple(x.shape)
    device = x.device
    budget = facts_of(device).spm_budget
    flat = len(shape) <= 1 or shape[-1] == 1
    if flat:
        total = numel(shape)
        plan = flat_plan(op, total, 4, 4, budget)
        view = (total,)

        @T.prim_func
        def kernel(X: T.Tensor(view, dt), O: T.Tensor(view, "int8")):
            with T.Kernel(plan.blocks, threads=32) as bx:
                a = T.alloc_shared((plan.tile,), dt)
                o = T.alloc_shared((plan.tile,), "int8")
                T.copy(X[bx * plan.tile], a)
                for j in T.Parallel(plan.tile):
                    o[j] = T.cast(expr(a[j]), "int8")
                T.copy(o, O[bx * plan.tile])

        fn = compile(kernel, device)
        return Kernel(
            fn,
            [OutputSpec(shape, torch.bool)],
            device,
            op=op,
            pre=[lambda t: t.reshape(view)],
            out_pre=lambda t: t.view(torch.int8).reshape(view),
        )

    rows, inner = _rows_of(shape)
    plan = row_plan(op, rows, inner, 4, 4, budget)
    view = (rows, inner)
    rpb, cpb = plan.rows_per_block, plan.inner_per_block

    @T.prim_func
    def kernel(X: T.Tensor(view, dt), O: T.Tensor(view, "int8")):
        with T.Kernel(plan.col_blocks, plan.row_blocks, threads=32) as (bx, by):
            a = T.alloc_shared((rpb, cpb), dt)
            o = T.alloc_shared((rpb, cpb), "int8")
            T.copy(X[by * rpb, bx * cpb], a)
            for i, j in T.Parallel(rpb, cpb):
                o[i, j] = T.cast(expr(a[i, j]), "int8")
            T.copy(o, O[by * rpb, bx * cpb])

    fn = compile(kernel, device)
    return Kernel(
        fn,
        [OutputSpec(shape, torch.bool)],
        device,
        op=op,
        pre=[lambda t: t.reshape(view)],
        out_pre=lambda t: t.view(torch.int8).reshape(view),
    )


def _binary(
    op: str,
    a,
    b,
    expr: Callable,
    *,
    out_dtype: torch.dtype | None = None,
    out_format: str | None = None,
) -> Kernel:
    require_float(a.dtype, op)
    require_float(b.dtype, op)
    out_shape = broadcast_shape(tuple(a.shape), tuple(b.shape))
    out_dtype = out_dtype or a.dtype
    device = a.device
    layout = _plan(op, (a, b), out_shape)
    budget = facts_of(device).spm_budget
    dta, dtb = tl_dtype(a.dtype, op), tl_dtype(b.dtype, op)
    dto = out_format or tl_dtype(out_dtype, op)
    # A comparison is stored as an int8 0/1 mask and exposed as bool: the two
    # torch dtypes share the one-byte storage, so the boundary is a view.
    as_bool = out_dtype == torch.bool
    if as_bool != (out_format == "int8"):
        raise refuse(op, "dtype.output", f"{op}: bool output needs the int8 storage format")

    def out_view(shape):
        def transform(tensor):
            return (tensor.view(torch.int8) if as_bool else tensor).reshape(shape)

        return transform

    if op in F32_ROUNDED_BINARY and dto in ("float16", "bfloat16"):
        narrow = dto

        def expr(x, y, _inner=expr, _dt=narrow):
            return T.cast(_inner(T.cast(x, "float32"), T.cast(y, "float32")), _dt)

    if layout.flat:
        total = numel(out_shape)
        plan = flat_plan(op, total, 4, 8, budget)
        va = _flat_view(a.shape, total)
        vb = _flat_view(b.shape, total)
        if layout.kinds[0] != "full" or layout.kinds[1] != "full":
            raise refuse(
                op,
                "broadcast.flat",
                "a flat (rank-1 or unit-last-axis) output only serves same-shape operands",
                shapes=[tuple(a.shape), tuple(b.shape)],
            )

        @T.prim_func
        def kernel(A: T.Tensor(va, dta), B: T.Tensor(vb, dtb), O: T.Tensor((total,), dto)):
            with T.Kernel(plan.blocks, threads=32) as bx:
                x = T.alloc_shared((plan.tile,), dta)
                y = T.alloc_shared((plan.tile,), dtb)
                o = T.alloc_shared((plan.tile,), dto)
                T.copy(A[bx * plan.tile], x)
                T.copy(B[bx * plan.tile], y)
                for j in T.Parallel(plan.tile):
                    o[j] = expr(x[j], y[j])
                T.copy(o, O[bx * plan.tile])

        fn = compile(kernel, device)
        return Kernel(
            fn,
            [OutputSpec(out_shape, out_dtype)],
            device,
            op=op,
            pre=[lambda t: t.reshape(va), lambda t: t.reshape(vb)],
            out_pre=out_view((total,)),
        )

    rows, inner = layout.rows, layout.inner
    plan = row_plan(op, layout.rows_per_active, inner, 4, 8, budget)
    rpb, cpb = plan.rows_per_block, plan.inner_per_block
    va, va_pre = _operand_view(a, layout.kinds[0], out_shape, layout)
    vb, vb_pre = _operand_view(b, layout.kinds[1], out_shape, layout)
    o_shape = (rpb, cpb)

    @T.prim_func
    def kernel(A: T.Tensor(va, dta), B: T.Tensor(vb, dtb), O: T.Tensor((rows, inner), dto)):
        with T.Kernel(plan.col_blocks, plan.row_blocks, layout.active_extent, threads=32) as (bx, by, bz):
            o = T.alloc_shared(o_shape, dto)
            if layout.kinds[0] == "full":
                x = T.alloc_shared(o_shape, dta)
                T.copy(A[bz * layout.rows_per_active + by * rpb, bx * cpb], x)
            elif layout.kinds[0] == "inner":
                x1 = T.alloc_shared((cpb,), dta)
                T.copy(A[bx * cpb], x1)
            elif layout.kinds[0] == "axes_inner":
                x1 = T.alloc_shared((cpb,), dta)
                T.copy(A[bz, bx * cpb], x1)
            else:
                x0 = T.alloc_shared((rpb,), dta)
                T.copy(A[bz * layout.rows_per_active + by * rpb], x0)
            if layout.kinds[1] == "full":
                y = T.alloc_shared(o_shape, dtb)
                T.copy(B[bz * layout.rows_per_active + by * rpb, bx * cpb], y)
            elif layout.kinds[1] == "inner":
                y1 = T.alloc_shared((cpb,), dtb)
                T.copy(B[bx * cpb], y1)
            elif layout.kinds[1] == "axes_inner":
                y1 = T.alloc_shared((cpb,), dtb)
                T.copy(B[bz, bx * cpb], y1)
            else:
                y0 = T.alloc_shared((rpb,), dtb)
                T.copy(B[bz * layout.rows_per_active + by * rpb], y0)

            inner_kinds = ("inner", "axes_inner")
            left = (_full, x) if layout.kinds[0] == "full" else ((_inner, x1) if layout.kinds[0] in inner_kinds else (_outer, x0))
            right = (_full, y) if layout.kinds[1] == "full" else ((_inner, y1) if layout.kinds[1] in inner_kinds else (_outer, y0))
            for i, j in T.Parallel(rpb, cpb):
                o[i, j] = expr(left[0](left[1], i, j), right[0](right[1], i, j))
            T.copy(o, O[bz * layout.rows_per_active + by * rpb, bx * cpb])

    fn = compile(kernel, device)
    return Kernel(
        fn,
        [OutputSpec(out_shape, out_dtype)],
        device,
        op=op,
        pre=[va_pre, vb_pre],
        out_pre=out_view((rows, inner)),
    )


def _flat_view(shape: tuple[int, ...], total: int) -> tuple[int, ...]:
    return (total,) if numel(shape) == total else (total,)


def _row_broadcast(spec, out_shape: tuple[int, ...], rows: int):
    """Materialize one value per output row for an operand constant on the last axis."""

    target = tuple(out_shape)

    def transform(tensor):
        return tensor.expand(target)[..., 0].reshape(rows)

    return transform


def _operand_view(spec, kind: str, out_shape: tuple[int, ...], layout: "_Layout"):
    """The kernel view of *spec* and the call-time transform into that view."""

    shape = tuple(spec.shape)
    rows, inner, suffix_shape = layout.rows, layout.inner, layout.suffix
    if kind == "axes_inner":
        return (layout.active_extent, inner), lambda tensor: tensor.reshape((layout.active_extent, inner))
    if kind == "full":
        return (rows, inner), lambda tensor: tensor.reshape((rows, inner))
    if kind == "inner" and numel(shape) == inner:
        return (inner,), lambda tensor: tensor.reshape(inner)
    if kind == "inner":
        # A shorter suffix repeats along the extra leading suffix axes. Squeeze
        # the unit axes first, so expand may add the missing suffix axes.
        kept = tuple(extent for extent in shape if extent != 1)

        def repeat(tensor):
            return tensor.reshape(kept).expand(suffix_shape).reshape(inner)

        return (inner,), repeat
    if kind == "outer" and numel(shape) == rows:
        return (rows,), lambda tensor: tensor.reshape(rows)
    if kind in ("outer", "middle"):
        return (rows,), _row_broadcast(spec, out_shape, rows)
    raise AssertionError(f"unexpected broadcast kind {kind!r}")


# ---------------------------------------------------------------------------
# Expression templates


def _sigmoid(x):
    return T.sigmoid(x)


def _silu(x):
    return x * T.sigmoid(x)


def _gelu_tanh(x):
    return 0.5 * x * (1.0 + T.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


def _softplus(x, beta: float = 1.0, threshold: float = 20.0):
    del threshold  # the stable form already returns x for large x
    scaled = x * beta
    return (T.max(scaled, 0.0) + T.log(1.0 + T.exp(-T.abs(scaled)))) * (1.0 / beta)


def _elu(x, alpha: float):
    return T.max(x, 0.0) + alpha * (T.exp(T.min(x, 0.0)) - 1.0)


def _selu(x):
    return 1.0507009873554805 * _elu(x, 1.6732632423543772)


def _leaky(x, slope: float):
    return T.max(x, 0.0) + slope * T.min(x, 0.0)


def _hardsigmoid(x):
    return T.max(T.min(x * (1.0 / 6.0) + 0.5, 1.0), 0.0)


def _mish(x):
    return x * T.tanh(_softplus(x))


def _pow(x, y):
    # exp2/log2 are the engine's native pair; they round closer to torch's pow than
    # natural exp/log at f16/bf16 tolerance.
    return T.exp2(y * T.log2(x))


def _expm1(x):
    return T.exp(x) - 1.0


def _log1p(x):
    return T.log(1.0 + x)


UNARY = {
    "AbsFwdOp": lambda p, x: T.abs(x),
    "NegFwdOp": lambda p, x: 0.0 - x,
    "SqrtFwdOp": lambda p, x: T.sqrt(x),
    "RsqrtFwdOp": lambda p, x: T.rsqrt(x),
    "ReciprocalFwdOp": lambda p, x: 1.0 / x,
    "ExpFwdOp": lambda p, x: T.exp(x),
    "Expm1FwdOp": lambda p, x: _expm1(x),
    "LogFwdOp": lambda p, x: T.log(x),
    "Log1pFwdOp": lambda p, x: _log1p(x),
    "TanhFwdOp": lambda p, x: T.tanh(x),
    "SigmoidFwdOp": lambda p, x: T.sigmoid(x),
    "SinFwdOp": lambda p, x: T.sin(x),
    "CosFwdOp": lambda p, x: T.cos(x),
    "ErfFwdOp": lambda p, x: T.erf(x),
    "SignFwdOp": lambda p, x: T.cast(x > 0.0, "float32") - T.cast(x < 0.0, "float32"),
    "SiLUFwdOp": lambda p, x: _silu(x),
    "ReLUFwdOp": lambda p, x: T.max(x, 0.0),
    "LeakyReLUFwdOp": lambda p, x: _leaky(x, float(p.get("negative_slope", 0.01))),
    "ELUFwdOp": lambda p, x: _elu(x, float(p.get("alpha", 1.0))),
    "SELUFwdOp": lambda p, x: _selu(x),
    "HardsigmoidFwdOp": lambda p, x: _hardsigmoid(x),
    "HardswishFwdOp": lambda p, x: x * _hardsigmoid(x),
    "HardtanhFwdOp": lambda p, x: T.max(T.min(x, float(p.get("max_val", 1.0))), float(p.get("min_val", -1.0))),
    "MishFwdOp": lambda p, x: _mish(x),
    "SoftplusFwdOp": lambda p, x: _softplus(x, float(p.get("beta", 1.0))),
}

# The reference evaluates these in f32 and rounds once; computing them in the input
# dtype differs by more than the f16/bf16 tolerance.
F32_ROUNDED_UNARY = {"ReciprocalFwdOp"}
F32_ROUNDED_BINARY = {"DivFwdOp", "PowFwdOp"}
F32_ROUNDED_TERNARY = {"LerpTensorFwdOp"}


BINARY = {
    "AddFwdOp": lambda p, x, y: x + float(p.get("alpha", 1)) * y,
    "SubFwdOp": lambda p, x, y: x - float(p.get("alpha", 1)) * y,
    "MulFwdOp": lambda p, x, y: x * y,
    "DivFwdOp": lambda p, x, y: x / y,
    "MaximumFwdOp": lambda p, x, y: T.max(x, y),
    "MinimumFwdOp": lambda p, x, y: T.min(x, y),
    "PowFwdOp": lambda p, x, y: _pow(x, y),
    "PReLUFwdOp": lambda p, x, y: T.max(x, 0.0) + y * T.min(x, 0.0),
    "LerpScalarFwdOp": lambda p, x, y: x + float(p.get("weight", 0.5)) * (y - x),
}

INPLACE_UNARY = {
    "ELUFwdOp",
    "SELUFwdOp",
    "LeakyReLUFwdOp",
    "HardtanhFwdOp",
    "HardsigmoidFwdOp",
    "HardswishFwdOp",
    "MishFwdOp",
    "ReLUFwdOp",
}


def _gelu_expr(params: dict):
    approximate = params.get("approximate", "none")
    if approximate == "tanh":
        return lambda params, value: _gelu_tanh(value)
    raise refuse(
        "GELUFwdOp",
        "unary.erf",
        "exact GELU needs erf, which the TX81 unary set does not provide; the 'tanh' approximation is supported",
    )


def _unary_builder(op: str):
    def build(*specs, **params):
        (x,) = specs
        expr = _gelu_expr(params) if op == "GELUFwdOp" else UNARY[op]
        inplace = bool(params.get("inplace", False)) and op in INPLACE_UNARY
        return _unary(op, x, lambda value: expr(params, value), inplace=inplace)

    return build


def _binary_builder(op: str):
    expr = BINARY[op]

    def build(*specs, **params):
        a, b = specs
        if op == "DivFwdOp" and params.get("rounding_mode") is not None:
            raise refuse(
                op,
                "param.rounding",
                "rounding_mode needs floor/trunc, which the vector engine does not provide",
            )
        return _binary(op, a, b, lambda x, y: expr(params, x, y))

    return build


def build_clamp_scalar(*specs, **params):
    op = "ClampScalarFwdOp"
    (x,) = specs
    low, high = params.get("min"), params.get("max")
    if low is None and high is None:
        raise refuse(op, "param.clamp", "clamp needs at least one bound")

    def expr(value):
        result = value
        if low is not None:
            result = T.max(result, float(low))
        if high is not None:
            result = T.min(result, float(high))
        return result

    return _unary(op, x, expr)


def build_clamp_tensor(*specs, **params):
    op = "ClampTensorFwdOp"
    x, low, high = specs
    missing = [name for name, spec in (("min", low), ("max", high)) if spec is None]
    if len(missing) == 2:
        raise refuse(op, "param.clamp", "clamp needs at least one bound")
    if low is None or high is None:
        raise refuse(
            op,
            "param.clamp",
            "one-sided tensor clamp is not planned yet; pass both bounds",
        )

    def expr(a, lo, hi):
        # torch clamps as min(max(x, low), high), so an inverted bound pair yields the
        # upper bound.
        return T.min(T.max(a, lo), hi)

    return _ternary(op, x, low, high, expr)


def build_lerp_tensor(*specs, **params):
    op = "LerpTensorFwdOp"
    a, b, w = specs
    return _ternary(op, a, b, w, lambda x, y, weight: x + weight * (y - x))


def _ternary(op: str, a, b, c, expr: Callable) -> Kernel:
    """Three-operand elementwise with per-operand full/inner/outer/middle/axes staging."""
    for spec in (a, b, c):
        require_float(spec.dtype, op)
    out_shape = broadcast_shape(tuple(a.shape), tuple(b.shape), tuple(c.shape))
    layout = _plan(op, (a, b, c), out_shape)
    if layout.flat:
        raise refuse(op, "broadcast.flat", "a flat output with three operands is not planned yet")
    device = a.device
    budget = facts_of(device).spm_budget
    rows, inner = layout.rows, layout.inner
    plan = row_plan(op, layout.rows_per_active, inner, 4, 10, budget)
    rpb, cpb = plan.rows_per_block, plan.inner_per_block
    dto = tl_dtype(a.dtype, op)
    if op in F32_ROUNDED_TERNARY and dto in ("float16", "bfloat16"):
        narrow = dto

        def expr(x, y, z, _inner=expr, _dt=narrow):
            return T.cast(_inner(T.cast(x, "float32"), T.cast(y, "float32"), T.cast(z, "float32")), _dt)

    operand_views = [_operand_view(spec, kind, out_shape, layout) for spec, kind in zip((a, b, c), layout.kinds)]
    views = [view for view, _ in operand_views]
    pre = [transform for _, transform in operand_views]
    dts = [tl_dtype(spec.dtype, op) for spec in (a, b, c)]

    @T.prim_func
    def kernel(
        A: T.Tensor(views[0], dts[0]),
        B: T.Tensor(views[1], dts[1]),
        C: T.Tensor(views[2], dts[2]),
        O: T.Tensor((rows, inner), dto),
    ):
        with T.Kernel(plan.col_blocks, plan.row_blocks, layout.active_extent, threads=32) as (bx, by, bz):
            o = T.alloc_shared((rpb, cpb), dto)
            # The staging copies stay in this body: a plain Python helper's T.copy does
            # not reach the builder (TileLang emits statements from the traced body or
            # from a @T.macro, not from an ordinary function call).
            if layout.kinds[0] == "full":
                x0 = T.alloc_shared((rpb, cpb), dts[0])
                T.copy(A[bz * layout.rows_per_active + by * rpb, bx * cpb], x0)
                first = (_full, x0)
            elif layout.kinds[0] == "inner":
                x1 = T.alloc_shared((cpb,), dts[0])
                T.copy(A[bx * cpb], x1)
                first = (_inner, x1)
            elif layout.kinds[0] == "axes_inner":
                x1 = T.alloc_shared((cpb,), dts[0])
                T.copy(A[bz, bx * cpb], x1)
                first = (_inner, x1)
            else:
                x2 = T.alloc_shared((rpb,), dts[0])
                T.copy(A[bz * layout.rows_per_active + by * rpb], x2)
                first = (_outer, x2)
            if layout.kinds[1] == "full":
                y0 = T.alloc_shared((rpb, cpb), dts[1])
                T.copy(B[bz * layout.rows_per_active + by * rpb, bx * cpb], y0)
                second = (_full, y0)
            elif layout.kinds[1] == "inner":
                y1 = T.alloc_shared((cpb,), dts[1])
                T.copy(B[bx * cpb], y1)
                second = (_inner, y1)
            elif layout.kinds[1] == "axes_inner":
                y1 = T.alloc_shared((cpb,), dts[1])
                T.copy(B[bz, bx * cpb], y1)
                second = (_inner, y1)
            else:
                y2 = T.alloc_shared((rpb,), dts[1])
                T.copy(B[bz * layout.rows_per_active + by * rpb], y2)
                second = (_outer, y2)
            if layout.kinds[2] == "full":
                z0 = T.alloc_shared((rpb, cpb), dts[2])
                T.copy(C[bz * layout.rows_per_active + by * rpb, bx * cpb], z0)
                third = (_full, z0)
            elif layout.kinds[2] == "inner":
                z1 = T.alloc_shared((cpb,), dts[2])
                T.copy(C[bx * cpb], z1)
                third = (_inner, z1)
            elif layout.kinds[2] == "axes_inner":
                z1 = T.alloc_shared((cpb,), dts[2])
                T.copy(C[bz, bx * cpb], z1)
                third = (_inner, z1)
            else:
                z2 = T.alloc_shared((rpb,), dts[2])
                T.copy(C[bz * layout.rows_per_active + by * rpb], z2)
                third = (_outer, z2)
            for i, j in T.Parallel(rpb, cpb):
                o[i, j] = expr(
                    first[0](first[1], i, j),
                    second[0](second[1], i, j),
                    third[0](third[1], i, j),
                )
            T.copy(o, O[bz * layout.rows_per_active + by * rpb, bx * cpb])

    fn = compile(kernel, device)
    return Kernel(
        fn,
        [OutputSpec(out_shape, a.dtype)],
        device,
        op=op,
        pre=pre,
        out_pre=lambda t: t.reshape((rows, inner)),
    )


def _comparison_builder(op: str, expr: Callable):
    """A comparison serving a bool result stored as an int8 0/1 mask."""

    def build(*specs, **params):
        del params
        a, b = specs
        return _binary(op, a, b, expr, out_dtype=torch.bool, out_format="int8")

    return build


ROUNDING = {
    "FloorFwdOp": T.floor,
    "CeilFwdOp": T.ceil,
    "TruncFwdOp": T.trunc,
    # torch.round is round-half-to-even; nearbyint follows the f32 nearest-even
    # conversion, unlike tir.round (half away from zero).
    "RoundFwdOp": T.nearbyint,
}


def _rounding_builder(op: str, core: Callable):
    def build(*specs, **params):
        (x,) = specs
        decimals = int(params.get("decimals", 0) or 0)
        if op == "RoundFwdOp" and decimals != 0:
            raise refuse(
                op,
                "param.decimals",
                "a non-zero decimals needs a scaling and an exact power of ten; only the default 0 is served",
            )

        def expr(value):
            converted = core(value)
            # Values at or beyond 2^31 (and NaN) are already integral, and the
            # int32 conversion would saturate or be undefined on them.
            safe = T.if_then_else(T.abs(value) >= float(2**31), value, converted)
            return T.if_then_else(T.isnan(T.cast(value, "float32")), value, safe)

        # The guard adds several f32 tiles to the plain unary plan.
        return _unary(op, x, expr, buffers=10)

    return build


def _nan_to_num_builder(*specs, **params):
    op = "NanToNumFwdOp"
    (x,) = specs
    finfo = torch.finfo(x.dtype)
    nan_value = float(params.get("nan", 0.0))
    posinf = params.get("posinf")
    neginf = params.get("neginf")
    pos_value = float(posinf) if posinf is not None else finfo.max
    neg_value = float(neginf) if neginf is not None else finfo.min

    def expr(value):
        result = T.if_then_else(value == float("inf"), pos_value, value)
        result = T.if_then_else(value == float("-inf"), neg_value, result)
        return T.if_then_else(T.isnan(T.cast(value, "float32")), nan_value, result)

    # Three nested selects keep several f32 tiles live at once.
    return _unary(op, x, expr, buffers=12)


PREDICATE = {
    "IsnanFwdOp": lambda value: T.isnan(T.cast(value, "float32")),
    "IsinfFwdOp": lambda value: T.abs(value) == float("inf"),
    "IsfiniteFwdOp": lambda value: T.abs(value) < float("inf"),
}


def _predicate_builder(op: str, expr: Callable):
    def build(*specs, **params):
        del params
        (x,) = specs
        return _predicate(op, x, expr)

    return build


COMPARISON = {
    "EqFwdOp": lambda x, y: T.cast(x == y, "int8"),
    "NeFwdOp": lambda x, y: T.cast(x != y, "int8"),
    "LtFwdOp": lambda x, y: T.cast(x < y, "int8"),
    "LeFwdOp": lambda x, y: T.cast(x <= y, "int8"),
    "GtFwdOp": lambda x, y: T.cast(x > y, "int8"),
    "GeFwdOp": lambda x, y: T.cast(x >= y, "int8"),
}


BUILDERS = {}
for _name in UNARY:
    if _name.endswith("FwdOp"):
        BUILDERS[_name] = _unary_builder(_name)
for _name in BINARY:
    BUILDERS[_name] = _binary_builder(_name)
BUILDERS["GELUFwdOp"] = _unary_builder("GELUFwdOp")
BUILDERS["ClampScalarFwdOp"] = build_clamp_scalar
BUILDERS["ClampTensorFwdOp"] = build_clamp_tensor
BUILDERS["LerpTensorFwdOp"] = build_lerp_tensor
BUILDERS["NanToNumFwdOp"] = _nan_to_num_builder
for _name, _core in ROUNDING.items():
    BUILDERS[_name] = _rounding_builder(_name, _core)

# Comparisons must be registered after the arithmetic table: they reuse the same
# tiled plan and differ only in the output mask.
for _name, _expr in COMPARISON.items():
    BUILDERS[_name] = _comparison_builder(_name, _expr)
for _name, _expr in PREDICATE.items():
    BUILDERS[_name] = _predicate_builder(_name, _expr)
