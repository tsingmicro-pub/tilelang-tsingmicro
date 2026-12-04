"""Boolean operators built from exact 0/1 arithmetic.

A bool tensor's storage is one byte holding 0 or 1, so these operators need no comparison
instruction: they copy the mask into an f32 operand, combine it with add/multiply/min, and
convert the 0/1 result back. Numeric inputs need a truthiness comparison ("is this value
nonzero"), which the device dialect does not have, so they are refused.
"""

import dataclasses

import torch

import tilelang.language as T

from ..common import compile, flat_plan, numel
from ..device import device_guard, facts_of
from ..errors import refuse
from . import elementwise as ew
from .reduction import _chain, _normalize, _reduced_shape

__all__ = ["BUILDERS"]


def _float_spec(spec):
    """The same tensor described as f32: bool storage holds exactly 0.0 or 1.0."""
    return dataclasses.replace(spec, dtype=torch.float32)


def _require_bool(op: str, *specs) -> None:
    for spec in specs:
        if spec.dtype != torch.bool:
            raise refuse(
                op,
                "dtype.truthiness",
                f"{op} serves bool inputs; a numeric input needs a nonzero comparison, which the device dialect does not provide",
            )


class _BoolResult:
    """Run an f32 kernel on the widened operands and return a bool tensor."""

    def __init__(self, kernel, device):
        self.kernel = kernel
        self.device = device

    def __call__(self, *inputs, **writes):
        widened = [tensor.to(torch.float32) for tensor in inputs]
        result = self.kernel(*widened, **writes)
        return result.to(torch.bool)


def _binary_builder(op: str, expr):
    def build(*specs, **params):
        del params
        a, b = specs
        _require_bool(op, a, b)
        kernel = ew._binary(op, _float_spec(a), _float_spec(b), expr)
        return _BoolResult(kernel, a.device)

    return build


def _not_builder(*specs, **params):
    op = "LogicalNotFwdOp"
    del params
    (x,) = specs
    _require_bool(op, x)
    kernel = ew._unary(op, _float_spec(x), lambda value: 1.0 - value)
    return _BoolResult(kernel, x.device)


def _finalize_kernel(op: str, device, total: int, count: int, kind: str):
    """Map an f32 count of true lanes to a bool: any = min(s, 1), all = 1 - min(n - s, 1)."""
    budget = facts_of(device).spm_budget
    lane_count = float(count)

    def value(s):
        if kind == "any":
            return T.min(s, 1.0)
        return 1.0 - T.min(lane_count - s, 1.0)

    if total == 1:

        @T.prim_func
        def kernel(S: T.Tensor((1,), "float32"), O: T.Tensor((1,), "int8")):
            with T.Kernel(1, threads=32):
                s = T.alloc_shared((1,), "float32")
                o = T.alloc_shared((1,), "int8")
                T.copy(S, s)
                for i in T.Parallel(1):
                    o[i] = T.cast(value(s[i]), "int8")
                T.copy(o, O)

        return compile(kernel, device)

    plan = flat_plan(op, total, 1, 3, budget)

    @T.prim_func
    def kernel(S: T.Tensor((total,), "float32"), O: T.Tensor((total,), "int8")):
        with T.Kernel(plan.blocks, threads=32) as bx:
            s = T.alloc_shared((plan.tile,), "float32")
            o = T.alloc_shared((plan.tile,), "int8")
            T.copy(S[bx * plan.tile], s)
            for j in T.Parallel(plan.tile):
                o[j] = T.cast(value(s[j]), "int8")
            T.copy(o, O[bx * plan.tile])

    return compile(kernel, device)


def _all_any_builder(op: str, kind: str):
    def build(*specs, **params):
        (x,) = specs
        _require_bool(op, x)
        shape = tuple(x.shape)
        axes = _normalize(params.get("dim"), len(shape))
        if not axes:
            raise refuse(
                op,
                "dim.empty",
                "an empty reduction list keeps every element, which needs a truthiness comparison per element",
            )
        keepdim = bool(params.get("keepdim", False))
        device = x.device
        out_shape = _reduced_shape(shape, axes, keepdim)
        count = numel([shape[axis] for axis in axes])
        total = numel(out_shape) if out_shape else 1
        run = _chain(op, shape, axes, "sum", "none", "none", 1.0, torch.float32, device, keepdim)
        final = _finalize_kernel(op, device, total, count, kind)

        class _Callable:
            def __call__(self, tensor: torch.Tensor, **writes):
                del writes
                host = tensor.float() if tensor.dtype != torch.float32 else tensor
                with device_guard(device):
                    sums = run(host).reshape(total).contiguous()
                    out = torch.empty((total,), dtype=torch.int8, device=device)
                    final(sums, out)
                return out.view(torch.bool).reshape(out_shape)

        return _Callable()

    return build


BUILDERS = {
    "LogicalNotFwdOp": _not_builder,
    "LogicalAndFwdOp": _binary_builder("LogicalAndFwdOp", lambda x, y: x * y),
    "LogicalOrFwdOp": _binary_builder("LogicalOrFwdOp", lambda x, y: x + y - x * y),
    "AllFwdOp": _all_any_builder("AllFwdOp", "all"),
    "AnyFwdOp": _all_any_builder("AnyFwdOp", "any"),
}
