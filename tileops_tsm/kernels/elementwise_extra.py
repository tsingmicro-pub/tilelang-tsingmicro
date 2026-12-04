"""Additional elementwise operators that need no new backend primitive.

- fused gated (``silu_and_mul``, ``gelu_and_mul`` with the tanh approximation);
- PReLU, with a scalar, per-channel (outer broadcast) or shared last-axis weight;
- sinusoidal position encoding, whose values depend only on constructor parameters, so
  its table is built once when the kernel is built and the kernel copies it out.
"""

from collections.abc import Callable

import torch

import tilelang.language as T

from ..common import Kernel, OutputSpec, compile, flat_plan, numel, require_float, row_plan, tl_dtype
from ..device import device_guard, facts_of
from ..errors import refuse

__all__ = ["BUILDERS"]

_GELU_SCALE = 0.7978845608028654
_GELU_CUBIC = 0.044715


def _sigmoid_expr(value):
    return T.sigmoid(value)


def _silu_expr(value):
    return value * T.sigmoid(value)


def _gelu_tanh_expr(value):
    return 0.5 * value * (1.0 + T.tanh(_GELU_SCALE * (value + _GELU_CUBIC * value * value * value)))


# ---------------------------------------------------------------------------
# Fused gated: out[m, n] = activation(x[m, :N]) * x[m, N:]


class _Gated:
    """Split the [M, 2N] input into gate and value halves, then apply one kernel."""

    def __init__(self, fn, device, rows: int, cols: int, dtype: torch.dtype):
        self.fn = fn
        self.device = device
        self.rows = rows
        self.cols = cols
        self.dtype = dtype

    def __call__(self, tensor: torch.Tensor, **writes):
        half = self.cols
        gate = tensor[:, :half].contiguous()
        value = tensor[:, half:].contiguous()
        provided = writes.get("out")
        out = provided if provided is not None else torch.empty((self.rows, half), dtype=self.dtype, device=self.device)
        with device_guard(self.device):
            self.fn(gate, value, out)
        return out


def _gated_builder(op: str, activation: Callable):
    def build(*specs, **params):
        (x,) = specs
        require_float(x.dtype, op)
        if len(tuple(x.shape)) != 2:
            raise refuse(op, "shape.rank", f"{op} expects a 2-D [M, 2N] input")
        rows, doubled = int(x.shape[0]), int(x.shape[1])
        if doubled % 2:
            raise refuse(op, "shape.gated", "the input's last extent must be even")
        cols = doubled // 2
        if op == "GELUAndMulFwdOp" and params.get("approximate", "none") != "tanh":
            raise refuse(
                op,
                "unary.erf",
                "exact GELU needs erf; only the tanh approximation is served",
            )
        device = x.device
        dt = tl_dtype(x.dtype, op)
        plan = row_plan(op, rows, cols, 4, 8, facts_of(device).spm_budget)
        rpb, cpb = plan.rows_per_block, plan.inner_per_block
        view = (rows, cols)

        @T.prim_func
        def kernel(
            G: T.Tensor(view, dt),
            V: T.Tensor(view, dt),
            O: T.Tensor(view, dt),
        ):
            with T.Kernel(plan.col_blocks, plan.row_blocks, threads=32) as (bx, by):
                g = T.alloc_shared((rpb, cpb), dt)
                v = T.alloc_shared((rpb, cpb), dt)
                o = T.alloc_shared((rpb, cpb), dt)
                T.copy(G[by * rpb, bx * cpb], g)
                T.copy(V[by * rpb, bx * cpb], v)
                for i, j in T.Parallel(rpb, cpb):
                    o[i, j] = T.cast(
                        T.cast(v[i, j], "float32") * activation(T.cast(g[i, j], "float32")),
                        dt,
                    )
                T.copy(o, O[by * rpb, bx * cpb])

        fn = compile(kernel, device)
        return _Gated(fn, device, rows, cols, x.dtype)

    return build


# ---------------------------------------------------------------------------
# PReLU


def _prelu(op: str, x, weight):
    require_float(x.dtype, op)
    require_float(weight.dtype, op)
    if weight.dtype != x.dtype:
        raise refuse(op, "dtype.weight", "weight and input dtypes differ")
    shape = tuple(x.shape)
    if not shape:
        raise refuse(op, "shape.rank", "PReLU needs at least one axis")
    weight_count = numel(weight.shape)
    if weight_count == 1:
        mode = "scalar"
    elif len(shape) > 2 and weight_count == int(shape[1]):
        mode = "channels"
    elif weight_count == int(shape[-1]):
        mode = "inner"
    else:
        raise refuse(
            op,
            "shape.weight",
            f"the weight holds {weight_count} elements, which is neither one, the last extent {shape[-1]}, nor the channel extent",
        )
    # A per-channel weight varies along axis 1, so the row axis ends there and the
    # remaining axes are the inner extent; the other modes collapse everything but
    # the last axis.
    if mode == "channels":
        rows = int(shape[0]) * int(shape[1])
        inner = numel(shape[2:])
    else:
        rows = numel(shape[:-1]) if len(shape) > 1 else 1
        inner = int(shape[-1])
    device = x.device
    dt = tl_dtype(x.dtype, op)
    plan = row_plan(op, rows, inner, 4, 10, facts_of(device).spm_budget)
    rpb, cpb = plan.rows_per_block, plan.inner_per_block
    view = (rows, inner)
    outer = mode in ("scalar", "channels")
    weight_shape = (rows,) if outer else (inner,)

    @T.prim_func
    def kernel(
        X: T.Tensor(view, dt),
        W: T.Tensor(weight_shape, dt),
        O: T.Tensor(view, dt),
    ):
        with T.Kernel(plan.col_blocks, plan.row_blocks, threads=32) as (bx, by):
            a = T.alloc_shared((rpb, cpb), dt)
            o = T.alloc_shared((rpb, cpb), dt)
            T.copy(X[by * rpb, bx * cpb], a)
            if outer:
                w = T.alloc_shared((rpb,), dt)
                T.copy(W[by * rpb], w)
                for i, j in T.Parallel(rpb, cpb):
                    o[i, j] = T.cast(
                        T.max(T.cast(a[i, j], "float32"), 0.0) + T.cast(w[i], "float32") * T.min(T.cast(a[i, j], "float32"), 0.0),
                        dt,
                    )
            else:
                w = T.alloc_shared((cpb,), dt)
                T.copy(W[bx * cpb], w)
                for i, j in T.Parallel(rpb, cpb):
                    o[i, j] = T.cast(
                        T.max(T.cast(a[i, j], "float32"), 0.0) + T.cast(w[j], "float32") * T.min(T.cast(a[i, j], "float32"), 0.0),
                        dt,
                    )
            T.copy(o, O[by * rpb, bx * cpb])

    if outer:

        def expand(weight_tensor: torch.Tensor) -> torch.Tensor:
            if mode == "scalar":
                return weight_tensor.reshape(1).expand(rows).contiguous()
            batches = rows // int(shape[1])
            return weight_tensor.reshape(1, int(shape[1])).expand(batches, int(shape[1])).reshape(-1).contiguous()

    else:

        def expand(weight_tensor: torch.Tensor) -> torch.Tensor:
            return weight_tensor.reshape(inner).contiguous()

    fn = compile(kernel, device)
    return Kernel(
        fn,
        [OutputSpec(shape, x.dtype)],
        device,
        op=op,
        pre=[lambda t: t.reshape(view), expand],
        out_pre=lambda t: t.reshape(view),
    )


# ---------------------------------------------------------------------------
# Sinusoidal position encoding: values depend only on the constructor parameters.


def _sinusoidal_table(seq_len: int, d_model: int, device: torch.device) -> torch.Tensor:
    """The reference encoding, computed once on the device when the kernel is built."""
    pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
    dim = torch.arange(0, d_model, 2, device=device, dtype=torch.float32)
    angles = pos / torch.pow(10000.0, dim / d_model)
    table = torch.zeros(seq_len, d_model, device=device, dtype=torch.float32)
    table[:, 0::2] = torch.sin(angles)
    table[:, 1::2] = torch.cos(angles)
    return table


def _sinusoidal_builder(*specs, **params):
    op = "SinusoidalFwdOp"
    del specs
    seq_len = int(params["seq_len"])
    d_model = int(params["d_model"])
    out_dtype = params.get("out_dtype") or torch.float32
    require_float(out_dtype, op)
    if d_model % 2:
        raise refuse(op, "shape.model", "d_model must be even")
    from ..device import import_device

    import_device()
    resolved = params.get("device")
    if resolved is None:
        resolved = torch.device("txda", torch.txda.current_device())
    elif not isinstance(resolved, torch.device):
        resolved = torch.device(resolved)
    if resolved.type != "txda":
        raise refuse(op, "device.target", f"the output device {resolved} is not a TX81 device")
    device = resolved
    total = seq_len * d_model
    plan = flat_plan(op, total, 4, 2, facts_of(device).spm_budget)
    dt = tl_dtype(out_dtype, op)

    table = _sinusoidal_table(seq_len, d_model, device).reshape(-1)

    @T.prim_func
    def kernel(O: T.Tensor((total,), dt), TABLE: T.Tensor((total,), "float32")):
        with T.Kernel(plan.blocks, threads=32) as bx:
            t = T.alloc_shared((plan.tile,), "float32")
            o = T.alloc_shared((plan.tile,), dt)
            T.copy(TABLE[bx * plan.tile], t)
            for j in T.Parallel(plan.tile):
                o[j] = T.cast(t[j], dt)
            T.copy(o, O[bx * plan.tile])

    fn = compile(kernel, device)
    return Kernel(
        fn,
        [OutputSpec((seq_len, d_model), out_dtype)],
        device,
        op=op,
        tables=[table],
        out_pre=lambda t: t.reshape(total),
    )


def _alibi_table(seq_len: int, num_heads: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """The reference ALiBi bias, built head by head in the output dtype."""

    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    dist = (positions.unsqueeze(1) - positions.unsqueeze(0)).abs()
    slopes = torch.pow(
        2.0,
        -8.0 * torch.arange(1, num_heads + 1, device=device, dtype=torch.float32) / num_heads,
    )
    table = torch.empty((num_heads, seq_len, seq_len), dtype=dtype, device=device)
    for head in range(num_heads):
        table[head] = (-slopes[head] * dist).to(dtype)
    return table


def _alibi_builder(*specs, **params):
    op = "AlibiFwdOp"
    del specs
    seq_len = int(params["seq_len"])
    num_heads = int(params["num_heads"])
    out_dtype = params.get("out_dtype") or torch.float32
    require_float(out_dtype, op)
    from ..device import import_device

    import_device()
    resolved = params.get("device")
    if resolved is None:
        resolved = torch.device("txda", torch.txda.current_device())
    elif not isinstance(resolved, torch.device):
        resolved = torch.device(resolved)
    if resolved.type != "txda":
        raise refuse(op, "device.target", f"the output device {resolved} is not a <PII:product_2:硬件型号编码> device")
    device = resolved
    total = num_heads * seq_len * seq_len
    plan = flat_plan(op, total, 4, 2, facts_of(device).spm_budget)
    dt = tl_dtype(out_dtype, op)
    table = _alibi_table(seq_len, num_heads, out_dtype, device).reshape(-1)

    @T.prim_func
    def kernel(O: T.Tensor((total,), dt), TABLE: T.Tensor((total,), dt)):
        with T.Kernel(plan.blocks, threads=32) as bx:
            t = T.alloc_shared((plan.tile,), dt)
            T.copy(TABLE[bx * plan.tile], t)
            T.copy(t, O[bx * plan.tile])

    fn = compile(kernel, device)
    return Kernel(
        fn,
        [OutputSpec((num_heads, seq_len, seq_len), out_dtype)],
        device,
        op=op,
        tables=[table],
        out_pre=lambda t: t.reshape(total),
    )


def _prelu_builder(*specs, **params):
    del params
    x, weight = specs
    return _prelu("PReLUFwdOp", x, weight)


BUILDERS = {
    "SiLUAndMulFwdOp": _gated_builder("SiLUAndMulFwdOp", _silu_expr),
    "GELUAndMulFwdOp": _gated_builder("GELUAndMulFwdOp", _gelu_tanh_expr),
    "PReLUFwdOp": _prelu_builder,
    "SinusoidalFwdOp": _sinusoidal_builder,
    "AlibiFwdOp": _alibi_builder,
}
