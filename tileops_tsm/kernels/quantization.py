"""INT8 quantization and dequantization for TileOPs.

The reference computes in f32 and rounds half to even (``torch.round``), then clamps to
[-127, 127].  The TX81 conversion instruction takes its rounding mode as an operand, so a
quantizing compile enables ``TSM_INT8_ROUND_NEAREST=1`` (see ``common.compile``).

Scales are ``amax / 127`` with an all-zero group mapped to 1.0, matching the workload
reference.  A 128-wide token group is processed one column block at a time; a partial tail
block is zero-padded on the host and cropped afterwards.
"""

import torch

import tilelang.language as T

from ..common import compile, numel, require_float, row_plan, tl_dtype
from ..device import device_guard, facts_of
from ..errors import refuse
from .reduction import _chain

__all__ = ["BUILDERS"]

_BLOCK = 128
_QUANT_MAX = 127.0
_INV_127 = 1.0 / _QUANT_MAX
# amax * this exceeds 1 for every amax above 1e-30; the clamp then yields the exact
# indicator the reference's torch.where(amax > 0, ..., 1) uses.
_INDICATOR_GAIN = 1e30


def _split(value):
    """Dekker split: value = high + low with each part holding 12 mantissa bits."""
    scaled = value * 4097.0
    high = scaled - (scaled - value)
    return high, value - high


def _div_exact(x, y):
    """A correctly rounded x / y for finite f32 operands.

    The CT divider keeps about 10 mantissa bits and ``a * (1/b)`` is a reciprocal, so
    neither matches the IEEE division the quantization reference uses. Two Newton steps
    refine the reciprocal, and one Dekker residual correction rounds the quotient like
    ``x / y`` (verified against torch on f16/bf16/f32 tensors).
    """
    inv0 = 1.0 / y
    inv1 = inv0 * (2.0 - y * inv0)
    inv2 = inv1 * (2.0 - y * inv1)
    q0 = x * inv2
    product = q0 * y
    qh, ql = _split(q0)
    yh, yl = _split(y)
    error = ((qh * yh - product) + qh * yl + ql * yh) + ql * yl
    residual = (x - product) - error
    return q0 + residual * inv2


def _div_by_127(value):
    """The correctly rounded ``value / 127`` the reference's scale uses.

    The divisor is the constant 127, so its Dekker split is exact (high = 127, low =
    0) and one residual correction reproduces the IEEE quotient bit for bit.
    """
    reciprocal = _INV_127
    q0 = value * reciprocal
    product = q0 * 127.0
    high, low = _split(q0)
    error = (high * 127.0 - product) + low * 127.0
    residual = (value - product) - error
    return q0 + residual * reciprocal


def _scale_expr(amax):
    """``amax / 127``, or exactly 1.0 where ``amax`` is zero."""
    indicator = T.max(T.min(amax * _INDICATOR_GAIN, 1.0), 0.0)
    return indicator * _div_by_127(amax) + (1.0 - indicator)


def _rows_of(shape) -> int:
    return numel(shape[:-1]) if len(shape) > 1 else 1


def _scale_kernel(op: str, device, rows: int):
    """SCALE = amax / 127, or 1.0 where amax is zero."""
    budget = facts_of(device).spm_budget

    if rows == 1:

        @T.prim_func
        def kernel(AMAX: T.Tensor((1,), "float32"), SCALE: T.Tensor((1,), "float32")):
            with T.Kernel(1, threads=32):
                a = T.alloc_shared((1,), "float32")
                s = T.alloc_shared((1,), "float32")
                T.copy(AMAX, a)
                for i in T.Parallel(1):
                    s[i] = _scale_expr(a[i])
                T.copy(s, SCALE)

        return compile(kernel, device)

    tile = 1
    for candidate in range(min(rows, 4096), 1, -1):
        if rows % candidate == 0:
            tile = candidate
            break
    blocks = rows // tile

    @T.prim_func
    def kernel(AMAX: T.Tensor((rows,), "float32"), SCALE: T.Tensor((rows,), "float32")):
        with T.Kernel(blocks, threads=32) as bx:
            a = T.alloc_shared((tile,), "float32")
            s = T.alloc_shared((tile,), "float32")
            T.copy(AMAX[bx * tile], a)
            for i in T.Parallel(tile):
                s[i] = _scale_expr(a[i])
            T.copy(s, SCALE[bx * tile])

    del budget
    return compile(kernel, device)


def _quant_plan(op: str, device, rows: int, cols: int):
    budget = facts_of(device).spm_budget
    return row_plan(op, rows, cols, 4, 10, budget)


def _quant_kernel(op: str, device, rows: int, cols: int, dtype: torch.dtype, blocked: bool):
    """``q = round(clamp(x / scale, -127, 127))`` in int8.

    ``blocked`` reads one scale per 128-column block from a ``[blocks, rows]`` tensor;
    otherwise one scale per row from a ``[rows]`` tensor.
    """
    dt = tl_dtype(dtype, op)
    if blocked:
        blocks = cols // _BLOCK
        rpb = 1
        for candidate in range(min(rows, 64), 0, -1):
            if rows % candidate == 0 and candidate * _BLOCK * 40 <= facts_of(device).spm_budget:
                rpb = candidate
                break
        view = (rows, cols)
        scale_view = (blocks * rows,)

        @T.prim_func
        def kernel(
            X: T.Tensor(view, "float32"),
            S: T.Tensor(scale_view, "float32"),
            Q: T.Tensor(view, "int8"),
        ):
            with T.Kernel(blocks, rows // rpb, threads=32) as (bx, by):
                a = T.alloc_shared((rpb, _BLOCK), "float32")
                s = T.alloc_shared((rpb,), "float32")
                q = T.alloc_shared((rpb, _BLOCK), "int8")
                T.copy(X[by * rpb, bx * _BLOCK], a)
                T.copy(S[bx * rows + by * rpb], s)
                for i, j in T.Parallel(rpb, _BLOCK):
                    q[i, j] = T.cast(
                        T.max(T.min(_div_exact(a[i, j], s[i]), _QUANT_MAX), -_QUANT_MAX),
                        "int8",
                    )
                T.copy(q, Q[by * rpb, bx * _BLOCK])

        del dt
        return compile(kernel, device, int8_round_nearest=True)

    plan = _quant_plan(op, device, rows, cols)
    rpb, cpb = plan.rows_per_block, plan.inner_per_block
    view = (rows, cols)

    @T.prim_func
    def kernel(
        X: T.Tensor(view, "float32"),
        S: T.Tensor((rows,), "float32"),
        Q: T.Tensor(view, "int8"),
    ):
        with T.Kernel(plan.col_blocks, plan.row_blocks, threads=32) as (bx, by):
            a = T.alloc_shared((rpb, cpb), "float32")
            s = T.alloc_shared((rpb,), "float32")
            q = T.alloc_shared((rpb, cpb), "int8")
            T.copy(X[by * rpb, bx * cpb], a)
            T.copy(S[by * rpb], s)
            for i, j in T.Parallel(rpb, cpb):
                q[i, j] = T.cast(
                    T.max(T.min(_div_exact(a[i, j], s[i]), _QUANT_MAX), -_QUANT_MAX),
                    "int8",
                )
            T.copy(q, Q[by * rpb, bx * cpb])

    del dt
    return compile(kernel, device, int8_round_nearest=True)


def _dequant_kernel(
    op: str,
    device,
    rows: int,
    cols: int,
    out_dtype: torch.dtype,
    blocked: bool,
):
    """``x = q * scale`` computed in f32, then cast to ``out_dtype``."""
    dto = tl_dtype(out_dtype, op)
    if blocked:
        blocks = cols // _BLOCK
        rpb = 1
        for candidate in range(min(rows, 64), 0, -1):
            if rows % candidate == 0 and candidate * _BLOCK * 40 <= facts_of(device).spm_budget:
                rpb = candidate
                break
        view = (rows, cols)
        scale_view = (blocks * rows,)

        @T.prim_func
        def kernel(
            Q: T.Tensor(view, "int8"),
            S: T.Tensor(scale_view, "float32"),
            O: T.Tensor(view, dto),
        ):
            with T.Kernel(blocks, rows // rpb, threads=32) as (bx, by):
                q = T.alloc_shared((rpb, _BLOCK), "int8")
                s = T.alloc_shared((rpb,), "float32")
                o = T.alloc_shared((rpb, _BLOCK), dto)
                T.copy(Q[by * rpb, bx * _BLOCK], q)
                T.copy(S[bx * rows + by * rpb], s)
                for i, j in T.Parallel(rpb, _BLOCK):
                    o[i, j] = T.cast(T.cast(q[i, j], "float32") * s[i], dto)
                T.copy(o, O[by * rpb, bx * _BLOCK])

        return compile(kernel, device)

    plan = _quant_plan(op, device, rows, cols)
    rpb, cpb = plan.rows_per_block, plan.inner_per_block
    view = (rows, cols)

    @T.prim_func
    def kernel(
        Q: T.Tensor(view, "int8"),
        S: T.Tensor((rows,), "float32"),
        O: T.Tensor(view, dto),
    ):
        with T.Kernel(plan.col_blocks, plan.row_blocks, threads=32) as (bx, by):
            q = T.alloc_shared((rpb, cpb), "int8")
            s = T.alloc_shared((rpb,), "float32")
            o = T.alloc_shared((rpb, cpb), dto)
            T.copy(Q[by * rpb, bx * cpb], q)
            T.copy(S[by * rpb], s)
            for i, j in T.Parallel(rpb, cpb):
                o[i, j] = T.cast(T.cast(q[i, j], "float32") * s[i], dto)
            T.copy(o, O[by * rpb, bx * cpb])

    return compile(kernel, device)


def _amax(op: str, shape, axes, device):
    run = _chain(op, shape, axes, "amax", "abs", "none", 1.0, torch.float32, device, False)
    return run


def _pad_columns(tensor: torch.Tensor, cols: int) -> torch.Tensor:
    pad = (-cols) % _BLOCK
    if not pad:
        return tensor
    padded = torch.zeros((tensor.shape[0], cols + pad), dtype=tensor.dtype, device=tensor.device)
    padded[:, :cols] = tensor
    return padded


def _quant_per_tensor(op: str, x, device):
    m, k = (int(x.shape[0]), int(x.shape[1]))
    amax_run = _amax(op, (m * k,), [0], device)
    scale_kernel = _scale_kernel(op, device, 1)
    quant_kernel = _quant_kernel(op, device, m, k, x.dtype, blocked=False)

    class _Callable:
        def __call__(self, tensor: torch.Tensor, **writes):
            del writes
            host = tensor.float() if tensor.dtype != torch.float32 else tensor
            with device_guard(device):
                amax = amax_run(host.reshape(-1)).reshape(1)
                scale = torch.empty((1,), dtype=torch.float32, device=device)
                scale_kernel(amax, scale)
                rows = scale.expand(m).contiguous()
                q = torch.empty((m, k), dtype=torch.int8, device=device)
                quant_kernel(host, rows, q)
            return q, scale

    return _Callable()


def _quant_per_channel(op: str, w, device):
    n, k = (int(w.shape[0]), int(w.shape[1]))
    amax_run = _amax(op, (n, k), [1], device)
    scale_kernel = _scale_kernel(op, device, n)
    quant_kernel = _quant_kernel(op, device, n, k, w.dtype, blocked=False)

    class _Callable:
        def __call__(self, tensor: torch.Tensor, **writes):
            del writes
            host = tensor.float() if tensor.dtype != torch.float32 else tensor
            with device_guard(device):
                amax = amax_run(host).reshape(n)
                scale = torch.empty((n,), dtype=torch.float32, device=device)
                scale_kernel(amax, scale)
                q = torch.empty((n, k), dtype=torch.int8, device=device)
                quant_kernel(host, scale, q)
            return q, scale

    return _Callable()


def _quant_per_block(op: str, x, device):
    m, k = (int(x.shape[0]), int(x.shape[1]))
    blocks = -(-k // _BLOCK)
    padded_k = blocks * _BLOCK
    amax_run = _amax(op, (m * blocks, _BLOCK), [1], device)
    scale_kernel = _scale_kernel(op, device, m * blocks)
    quant_kernel = _quant_kernel(op, device, m, padded_k, x.dtype, blocked=True)

    class _Callable:
        def __call__(self, tensor: torch.Tensor, **writes):
            del writes
            host = tensor.float() if tensor.dtype != torch.float32 else tensor
            padded = _pad_columns(host, k)
            with device_guard(device):
                amax = amax_run(padded.reshape(m * blocks, _BLOCK)).reshape(m * blocks)
                scale = torch.empty((m * blocks,), dtype=torch.float32, device=device)
                scale_kernel(amax, scale)
                scale = scale.reshape(m, blocks)
                transposed = scale.transpose(0, 1).contiguous()
                padded_q = torch.empty((m, padded_k), dtype=torch.int8, device=device)
                quant_kernel(padded, transposed, padded_q)
            return padded_q[:, :k].contiguous(), scale

    return _Callable()


def _dequant_builder(op: str, kind: str):
    def build(*specs, **params):
        q, scale = specs
        out_dtype = params.get("out_dtype") or torch.float32
        require_float(out_dtype, op)
        if q.dtype != torch.int8:
            raise refuse(op, "dtype.input", f"{op} takes an int8 quantized input")
        device = q.device
        m, k = (int(q.shape[0]), int(q.shape[1]))
        if kind == "tensor":
            kernel = _dequant_kernel(op, device, m, k, out_dtype, blocked=False)
            scale_view = (1,)

            class _Callable:
                def __call__(self, quantized: torch.Tensor, scales: torch.Tensor, **writes):
                    del writes
                    rows = scales.reshape(1).expand(m).contiguous()
                    out = torch.empty((m, k), dtype=out_dtype, device=device)
                    with device_guard(device):
                        kernel(quantized, rows, out)
                    return out

            del scale_view
            return _Callable()

        if kind == "channel":
            kernel = _dequant_kernel(op, device, m, k, out_dtype, blocked=False)

            class _Callable:
                def __call__(self, quantized: torch.Tensor, scales: torch.Tensor, **writes):
                    del writes
                    out = torch.empty((m, k), dtype=out_dtype, device=device)
                    with device_guard(device):
                        kernel(quantized, scales.reshape(m), out)
                    return out

            return _Callable()

        blocks = -(-k // _BLOCK)
        padded_k = blocks * _BLOCK
        kernel = _dequant_kernel(op, device, m, padded_k, out_dtype, blocked=True)

        class _Callable:
            def __call__(self, quantized: torch.Tensor, scales: torch.Tensor, **writes):
                del writes
                padded = _pad_columns(quantized, k)
                transposed = scales.reshape(m, blocks).transpose(0, 1).contiguous()
                out = torch.empty((m, padded_k), dtype=out_dtype, device=device)
                with device_guard(device):
                    kernel(padded, transposed, out)
                return out[:, :k].contiguous()

        return _Callable()

    return build


def _quant_builder(op: str, kind: str):
    def build(*specs, **params):
        del params
        (tensor,) = specs
        require_float(tensor.dtype, op)
        if len(tuple(tensor.shape)) != 2:
            raise refuse(op, "shape.rank", f"{op} expects a 2-D input")
        if kind == "tensor":
            return _quant_per_tensor(op, tensor, tensor.device)
        if kind == "channel":
            return _quant_per_channel(op, tensor, tensor.device)
        return _quant_per_block(op, tensor, tensor.device)

    return build


BUILDERS = {
    "INT8QuantPerTensorFwdOp": _quant_builder("INT8QuantPerTensorFwdOp", "tensor"),
    "INT8QuantPerChannelFwdOp": _quant_builder("INT8QuantPerChannelFwdOp", "channel"),
    "INT8QuantPerTokenGroupFwdOp": _quant_builder("INT8QuantPerTokenGroupFwdOp", "block"),
    "INT8DequantPerTensorFwdOp": _dequant_builder("INT8DequantPerTensorFwdOp", "tensor"),
    "INT8DequantPerChannelFwdOp": _dequant_builder("INT8DequantPerChannelFwdOp", "channel"),
    "INT8DequantPerBlockFwdOp": _dequant_builder("INT8DequantPerBlockFwdOp", "block"),
}
