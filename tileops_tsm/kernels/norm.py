"""Normalization kernels: f32 statistics over SPM row tiles."""

from collections.abc import Sequence

import torch

import tilelang.language as T

from ..common import Kernel, OutputSpec, compile, numel, require_float, row_plan, tl_dtype
from ..device import device_guard, facts_of
from ..errors import refuse

__all__ = ["BUILDERS"]


def _spm(device: torch.device) -> int:
    return facts_of(device).spm_budget


def _rows(shape: Sequence[int]) -> int:
    return numel(shape[:-1]) if len(shape) > 1 else 1


def _weight_view(op: str, weight, inner: int) -> tuple[int, ...] | None:
    if weight is None:
        return None
    if numel(weight.shape) != inner:
        raise refuse(
            op,
            "shape.weight",
            f"the weight holds {numel(weight.shape)} elements, not the {inner} normalized ones",
        )
    if weight.dtype != torch.float32 and weight.dtype not in (torch.float16, torch.bfloat16):
        raise refuse(op, "dtype.weight", f"weight dtype {weight.dtype} is not a vector dtype")
    return (inner,)


def _weight_fill(op: str, weight, dtype: torch.dtype):
    """A stand-in passed when an optional weight/bias is absent."""
    del op
    if weight is not None:
        return None
    return torch.zeros((1,), dtype=dtype)


_MAX_REDUCE_EXTENT = 65535


def _stream_norm_plan(op: str, device, rows: int, inner: int, buffers: int):
    """Column chunk and row block for a statistic that needs the whole row.

    The engine reduce reads a channel extent as an unsigned 16-bit field, and a row's
    statistic cannot be split across column blocks, so a row wider than that is summed
    chunk by chunk and the normalization is a second pass.
    """
    from ..device import facts_of

    budget = facts_of(device).spm_budget
    for cpb in (value for value in range(min(inner, _MAX_REDUCE_EXTENT), 1, -1) if inner % value == 0):
        if inner // cpb > 1024:
            continue
        for rpb in range(min(64, rows), 0, -1):
            if rows % rpb == 0 and rpb * cpb * buffers * 4 <= budget:
                return rpb, cpb, rows // rpb, inner // cpb
    raise refuse(op, "shape.spm", f"a {inner}-wide row cannot be normalized within the SPM budget")


def _stream_rms(op: str, x, weight, eps: float):
    shape = tuple(x.shape)
    rows, inner = _rows(shape), int(shape[-1])
    device = x.device
    dt = tl_dtype(x.dtype, op)
    has_weight = weight is not None
    rpb, cpb, row_blocks, col_blocks = _stream_norm_plan(op, device, rows, inner, 6)
    inv_n = 1.0 / inner
    w_shape = (inner,) if has_weight else (1,)

    @T.prim_func
    def stage_sum(X: T.Tensor((rows, inner), dt), S: T.Tensor((rows,), "float32")):
        with T.Kernel(row_blocks, threads=32) as by:
            a = T.alloc_shared((rpb, cpb), dt)
            f = T.alloc_shared((rpb, cpb), "float32")
            acc = T.alloc_shared((rpb,), "float32")
            c = T.alloc_shared((rpb,), "float32")
            T.fill(acc, 0.0)
            for kk in T.serial(col_blocks):
                T.copy(X[by * rpb, kk * cpb], a)
                for i, j in T.Parallel(rpb, cpb):
                    f[i, j] = T.cast(a[i, j], "float32") * T.cast(a[i, j], "float32")
                T.reduce_sum(f, c, dim=1, clear=True)
                for i in T.Parallel(rpb):
                    acc[i] = acc[i] + c[i]
            T.copy(acc, S[by * rpb])

    @T.prim_func
    def stage_inv(S: T.Tensor((rows,), "float32"), INV: T.Tensor((rows,), "float32")):
        with T.Kernel(row_blocks, threads=32) as by:
            s = T.alloc_shared((rpb,), "float32")
            inv = T.alloc_shared((rpb,), "float32")
            T.copy(S[by * rpb], s)
            for i in T.Parallel(rpb):
                inv[i] = T.rsqrt(s[i] * inv_n + eps)
            T.copy(inv, INV[by * rpb])

    @T.prim_func
    def stage_apply(
        X: T.Tensor((rows, inner), dt),
        INV: T.Tensor((rows,), "float32"),
        W: T.Tensor(w_shape, dt),
        O: T.Tensor((rows, inner), dt),
    ):
        with T.Kernel(col_blocks, row_blocks, threads=32) as (bx, by):
            a = T.alloc_shared((rpb, cpb), dt)
            inv = T.alloc_shared((rpb,), "float32")
            o = T.alloc_shared((rpb, cpb), dt)
            T.copy(X[by * rpb, bx * cpb], a)
            T.copy(INV[by * rpb], inv)
            if has_weight:
                w = T.alloc_shared((cpb,), dt)
                T.copy(W[bx * cpb], w)
                for i, j in T.Parallel(rpb, cpb):
                    o[i, j] = T.cast(T.cast(a[i, j], "float32") * inv[i] * T.cast(w[j], "float32"), dt)
            else:
                for i, j in T.Parallel(rpb, cpb):
                    o[i, j] = T.cast(T.cast(a[i, j], "float32") * inv[i], dt)
            T.copy(o, O[by * rpb, bx * cpb])

    with device_guard(device):
        compiled = [compile(stage_sum, device), compile(stage_inv, device), compile(stage_apply, device)]

    class _Callable:
        def __call__(self, tensor, weight_tensor=None, **writes):
            del writes
            total = torch.empty((rows,), dtype=torch.float32, device=device)
            inv = torch.empty((rows,), dtype=torch.float32, device=device)
            out = torch.empty(shape, dtype=x.dtype, device=device)
            dummy = torch.zeros((1,), dtype=x.dtype, device=device) if weight_tensor is None else None
            with device_guard(device):
                compiled[0](tensor, total)
                compiled[1](total, inv)
                compiled[2](
                    tensor,
                    inv,
                    weight_tensor.reshape(inner) if weight_tensor is not None else dummy,
                    out,
                )
            return out

    return _Callable()


def _rms(op: str, x, weight, eps: float):
    require_float(x.dtype, op)
    shape = tuple(x.shape)
    rows, inner = _rows(shape), int(shape[-1])
    device = x.device
    dt = tl_dtype(x.dtype, op)
    w_view = _weight_view(op, weight, inner)
    if weight is not None and weight.dtype != x.dtype:
        raise refuse(op, "dtype.weight", "weight and input dtypes differ")
    if inner > _MAX_REDUCE_EXTENT:
        return _stream_rms(op, x, weight, eps)
    plan = row_plan(op, rows, inner, 4, 5, _spm(device))
    rpb, cpb = plan.rows_per_block, plan.inner_per_block
    view = (rows, inner)
    w_shape = w_view or (1,)

    @T.prim_func
    def kernel(
        X: T.Tensor(view, dt),
        W: T.Tensor(w_shape, dt),
        O: T.Tensor(view, dt),
    ):
        with T.Kernel(plan.col_blocks, plan.row_blocks, threads=32) as (bx, by):
            a = T.alloc_shared((rpb, cpb), dt)
            f = T.alloc_shared((rpb, cpb), "float32")
            r = T.alloc_shared((rpb,), "float32")
            o = T.alloc_shared((rpb, cpb), dt)
            T.copy(X[by * rpb, bx * cpb], a)
            if w_view is not None:
                w = T.alloc_shared((cpb,), dt)
                T.copy(W[bx * cpb], w)
            for i, j in T.Parallel(rpb, cpb):
                f[i, j] = T.cast(a[i, j], "float32") * T.cast(a[i, j], "float32")
            T.reduce_sum(f, r, dim=1, clear=True)
            if w_view is not None:
                for i, j in T.Parallel(rpb, cpb):
                    o[i, j] = T.cast(
                        T.cast(a[i, j], "float32") * T.rsqrt(r[i] * (1.0 / inner) + eps) * T.cast(w[j], "float32"),
                        dt,
                    )
            else:
                for i, j in T.Parallel(rpb, cpb):
                    o[i, j] = T.cast(
                        T.cast(a[i, j], "float32") * T.rsqrt(r[i] * (1.0 / inner) + eps),
                        dt,
                    )
            T.copy(o, O[by * rpb, bx * cpb])

    fn = compile(kernel, device)
    pre = [
        lambda t: t.reshape(view),
        (lambda t: t.reshape((inner,))) if w_view is not None else (lambda t: t),
    ]
    return Kernel(
        fn,
        [OutputSpec(view, x.dtype)],
        device,
        op=op,
        pre=pre,
        fill_none=[None, _weight_fill(op, weight, x.dtype)],
        post=lambda t: t[:rows].reshape(shape),
    )


def _layer(op: str, x, weight, bias, eps: float) -> Kernel:
    require_float(x.dtype, op)
    shape = tuple(x.shape)
    rows, inner = _rows(shape), int(shape[-1])
    device = x.device
    dt = tl_dtype(x.dtype, op)
    w_view = _weight_view(op, weight, inner)
    b_view = _weight_view(op, bias, inner)
    for name, tensor in (("weight", weight), ("bias", bias)):
        if tensor is not None and tensor.dtype != x.dtype:
            raise refuse(op, f"dtype.{name}", f"{name} and input dtypes differ")
    plan = row_plan(op, rows, inner, 4, 6, _spm(device))
    rpb, cpb = plan.rows_per_block, plan.inner_per_block
    view = (rows, inner)
    w_shape = w_view or (1,)
    b_shape = b_view or (1,)

    @T.prim_func
    def kernel(
        X: T.Tensor(view, dt),
        W: T.Tensor(w_shape, dt),
        B: T.Tensor(b_shape, dt),
        O: T.Tensor(view, dt),
    ):
        with T.Kernel(plan.col_blocks, plan.row_blocks, threads=32) as (bx, by):
            a = T.alloc_shared((rpb, cpb), dt)
            f = T.alloc_shared((rpb, cpb), "float32")
            g = T.alloc_shared((rpb, cpb), "float32")
            mean = T.alloc_shared((rpb,), "float32")
            var = T.alloc_shared((rpb,), "float32")
            o = T.alloc_shared((rpb, cpb), dt)
            T.copy(X[by * rpb, bx * cpb], a)
            if w_view is not None:
                w = T.alloc_shared((cpb,), dt)
                T.copy(W[bx * cpb], w)
            if b_view is not None:
                bias_buf = T.alloc_shared((cpb,), dt)
                T.copy(B[bx * cpb], bias_buf)
            for i, j in T.Parallel(rpb, cpb):
                f[i, j] = T.cast(a[i, j], "float32")
            T.reduce_sum(f, mean, dim=1, clear=True)
            for i, j in T.Parallel(rpb, cpb):
                g[i, j] = (T.cast(a[i, j], "float32") - mean[i] * (1.0 / inner)) * (T.cast(a[i, j], "float32") - mean[i] * (1.0 / inner))
            T.reduce_sum(g, var, dim=1, clear=True)
            if w_view is not None and b_view is not None:
                for i, j in T.Parallel(rpb, cpb):
                    o[i, j] = T.cast(
                        (T.cast(a[i, j], "float32") - mean[i] * (1.0 / inner))
                        * T.rsqrt(var[i] * (1.0 / inner) + eps)
                        * T.cast(w[j], "float32")
                        + T.cast(bias_buf[j], "float32"),
                        dt,
                    )
            elif w_view is not None:
                for i, j in T.Parallel(rpb, cpb):
                    o[i, j] = T.cast(
                        (T.cast(a[i, j], "float32") - mean[i] * (1.0 / inner))
                        * T.rsqrt(var[i] * (1.0 / inner) + eps)
                        * T.cast(w[j], "float32"),
                        dt,
                    )
            elif b_view is not None:
                for i, j in T.Parallel(rpb, cpb):
                    o[i, j] = T.cast(
                        (T.cast(a[i, j], "float32") - mean[i] * (1.0 / inner)) * T.rsqrt(var[i] * (1.0 / inner) + eps)
                        + T.cast(bias_buf[j], "float32"),
                        dt,
                    )
            else:
                for i, j in T.Parallel(rpb, cpb):
                    o[i, j] = T.cast(
                        (T.cast(a[i, j], "float32") - mean[i] * (1.0 / inner)) * T.rsqrt(var[i] * (1.0 / inner) + eps),
                        dt,
                    )
            T.copy(o, O[by * rpb, bx * cpb])

    fn = compile(kernel, device)
    pre = [
        lambda t: t.reshape(view),
        (lambda t: t.reshape((inner,))) if w_view is not None else (lambda t: t),
        (lambda t: t.reshape((inner,))) if b_view is not None else (lambda t: t),
    ]
    return Kernel(
        fn,
        [OutputSpec(view, x.dtype)],
        device,
        op=op,
        pre=pre,
        fill_none=[None, _weight_fill(op, weight, x.dtype), _weight_fill(op, bias, x.dtype)],
        post=lambda t: t[:rows].reshape(shape),
    )


def _rms_builder(*specs, **params):
    op = "RMSNormFwdOp"
    x, weight = specs
    eps = params.get("eps")
    if eps is None:
        eps = torch.finfo(torch.float32).eps
    return _rms(op, x, weight, float(eps))


def _layer_builder(op: str):
    def build(*specs, **params):
        x, weight, bias = specs
        eps = params.get("eps")
        if eps is None:
            eps = 1e-5
        return _layer(op, x, weight, bias, float(eps))

    return build


BUILDERS = {
    "RMSNormFwdOp": _rms_builder,
    "LayerNormFwdOp": _layer_builder("LayerNormFwdOp"),
}


# ---------------------------------------------------------------------------
# Channel-normalized ops: group/instance norm share one statistics pass and one
# affine pass.


def _stats_plan(op: str, device, rows: int, inner: int):
    budget = facts_of(device).spm_budget
    for cpb in [inner, *[v for v in range(min(inner, 16384), 1, -1) if inner % v == 0]]:
        if cpb < 2 or cpb > 65535 or inner // cpb > 512:
            continue
        for rpb in range(min(64, rows), 0, -1):
            if rows % rpb == 0 and rpb * cpb * 16 <= budget:
                return rpb, cpb, rows // rpb, inner // cpb
    raise refuse(op, "shape.spm", f"a {inner}-wide statistics row exceeds the SPM budget")


def _stats_kernel(op: str, device, rows: int, inner: int):
    """Per-row mean and population variance, computed in f32."""
    rpb, cpb, blocks, chunks = _stats_plan(op, device, rows, inner)
    view = (rows, inner)
    inv = 1.0 / inner

    @T.prim_func
    def kernel(
        X: T.Tensor(view, "float32"),
        M: T.Tensor((rows,), "float32"),
        V: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(blocks, threads=32) as b:
            a = T.alloc_shared((rpb, cpb), "float32")
            f = T.alloc_shared((rpb, cpb), "float32")
            s = T.alloc_shared((rpb,), "float32")
            q = T.alloc_shared((rpb,), "float32")
            c = T.alloc_shared((rpb,), "float32")
            m = T.alloc_shared((rpb,), "float32")
            v = T.alloc_shared((rpb,), "float32")
            T.fill(s, 0.0)
            T.fill(q, 0.0)
            for k in T.serial(chunks):
                T.copy(X[b * rpb, k * cpb], a)
                T.reduce_sum(a, c, dim=1, clear=True)
                for i in T.Parallel(rpb):
                    s[i] = s[i] + c[i]
                for i, j in T.Parallel(rpb, cpb):
                    f[i, j] = a[i, j] * a[i, j]
                T.reduce_sum(f, c, dim=1, clear=True)
                for i in T.Parallel(rpb):
                    q[i] = q[i] + c[i]
            for i in T.Parallel(rpb):
                m[i] = s[i] * inv
            for i in T.Parallel(rpb):
                v[i] = T.max(q[i] * inv - m[i] * m[i], 0.0)
            T.copy(m, M[b * rpb])
            T.copy(v, V[b * rpb])

    fn = compile(kernel, device)
    return Kernel(
        fn,
        [OutputSpec((rows,), torch.float32), OutputSpec((rows,), torch.float32)],
        device,
        op=op,
        pre=[lambda t: t.reshape(view)],
    )


def _apply_plan(op: str, device, channels: int, inner: int):
    budget = facts_of(device).spm_budget
    for cpb in [inner, *[v for v in range(min(inner, 16384), 1, -1) if inner % v == 0]]:
        if cpb < 1 or inner // cpb > 512:
            continue
        for rpb in range(min(64, channels), 0, -1):
            if channels % rpb == 0 and rpb * cpb * 16 <= budget:
                return rpb, cpb, channels // rpb, inner // cpb
    raise refuse(op, "shape.spm", f"a {inner}-wide affine tile exceeds the SPM budget")


def _apply_kernel(
    op: str,
    device,
    batch: int,
    channels: int,
    inner: int,
    out_dtype: torch.dtype,
    eps: float,
    has_weight: bool,
    has_bias: bool,
):
    """out = (x - mean) * rsqrt(var + eps) * weight + bias, per channel row."""
    rpb, cpb, channel_blocks, col_blocks = _apply_plan(op, device, channels, inner)
    dto = tl_dtype(out_dtype, op)
    view = (batch * channels, inner)
    weight_shape = (channels,) if has_weight else (1,)
    bias_shape = (channels,) if has_bias else (1,)

    @T.prim_func
    def kernel(
        X: T.Tensor(view, "float32"),
        M: T.Tensor((batch * channels,), "float32"),
        V: T.Tensor((batch * channels,), "float32"),
        W: T.Tensor(weight_shape, "float32"),
        B: T.Tensor(bias_shape, "float32"),
        O: T.Tensor(view, dto),
    ):
        with T.Kernel(col_blocks, channel_blocks, threads=32) as (bx, cy):
            a = T.alloc_shared((rpb, cpb), "float32")
            ms = T.alloc_shared((rpb,), "float32")
            vs = T.alloc_shared((rpb,), "float32")
            o = T.alloc_shared((rpb, cpb), dto)
            if has_weight:
                w = T.alloc_shared((rpb,), "float32")
                T.copy(W[cy * rpb], w)
            if has_bias:
                bias = T.alloc_shared((rpb,), "float32")
                T.copy(B[cy * rpb], bias)
            # The batch axis is unrolled so every global index is a program id plus an
            # unrolled loop constant, which the emitter can resolve.
            for bz in T.serial(batch):
                T.copy(X[bz * channels + cy * rpb, bx * cpb], a)
                T.copy(M[bz * channels + cy * rpb], ms)
                T.copy(V[bz * channels + cy * rpb], vs)
                if has_weight and has_bias:
                    for i, j in T.Parallel(rpb, cpb):
                        o[i, j] = T.cast((a[i, j] - ms[i]) * T.rsqrt(vs[i] + eps) * w[i] + bias[i], dto)
                elif has_weight:
                    for i, j in T.Parallel(rpb, cpb):
                        o[i, j] = T.cast((a[i, j] - ms[i]) * T.rsqrt(vs[i] + eps) * w[i], dto)
                elif has_bias:
                    for i, j in T.Parallel(rpb, cpb):
                        o[i, j] = T.cast((a[i, j] - ms[i]) * T.rsqrt(vs[i] + eps) + bias[i], dto)
                else:
                    for i, j in T.Parallel(rpb, cpb):
                        o[i, j] = T.cast((a[i, j] - ms[i]) * T.rsqrt(vs[i] + eps), dto)
                T.copy(o, O[bz * channels + cy * rpb, bx * cpb])

    return compile(kernel, device)


def _expand_groups(values: torch.Tensor, batch: int, groups: int, per_group: int) -> torch.Tensor:
    """Repeat a (batch*groups,) tensor once per channel of each group."""
    return values.reshape(batch, groups, 1).expand(batch, groups, per_group).reshape(-1).contiguous()


def _channel_norm(op: str, x, weight, bias, batch: int, channels: int, groups: int, inner: int, eps: float):
    require_float(x.dtype, op)
    for name, tensor in (("weight", weight), ("bias", bias)):
        if tensor is not None:
            require_float(tensor.dtype, op)
            if tensor.dtype != x.dtype:
                raise refuse(op, f"dtype.{name}", f"{name} and input dtypes differ")
    device = x.device
    out_dtype = x.dtype
    has_weight = weight is not None
    has_bias = bias is not None
    stats = _stats_kernel(op, device, batch * groups, inner * (channels // groups))
    apply = _apply_kernel(op, device, batch, channels, inner, out_dtype, eps, has_weight, has_bias)
    group_width = channels // groups
    out_shape = (batch, channels) + tuple(x.shape[2:])

    def _run(tensor, weight_arg, bias_arg):
        host = tensor.float() if tensor.dtype != torch.float32 else tensor
        stats_host = host.reshape(batch * groups, group_width * inner)
        with device_guard(device):
            mean, var = stats(stats_host)
            mean = _expand_groups(mean, batch, groups, group_width)
            var = _expand_groups(var, batch, groups, group_width)
            out = torch.empty((batch * channels, inner), dtype=out_dtype, device=device)
            empty = torch.empty((1,), dtype=torch.float32, device=device)
            weight_tensor = weight_arg.reshape(channels).float() if weight_arg is not None else empty
            bias_tensor = bias_arg.reshape(channels).float() if bias_arg is not None else empty
            apply(
                host.reshape(batch * channels, inner),
                mean,
                var,
                weight_tensor,
                bias_tensor,
                out,
            )
        return out.reshape(out_shape)

    return _run


def _group_norm_builder(*specs, **params):
    op = "GroupNormFwdOp"
    x, weight, bias = specs
    shape = tuple(x.shape)
    if len(shape) < 2:
        raise refuse(op, "shape.rank", "group norm needs [batch, channels, ...]")
    batch, channels = int(shape[0]), int(shape[1])
    inner = numel(shape[2:]) if len(shape) > 2 else 1
    groups = int(params["num_groups"])
    if channels % groups:
        raise refuse(op, "shape.groups", f"{channels} channels do not split into {groups} groups")
    eps = float(params.get("eps", 1e-5))
    run = _channel_norm(op, x, weight, bias, batch, channels, groups, inner, eps)

    class _GroupNorm:
        def __call__(self, tensor, weight=None, bias=None, **writes):
            del writes
            return run(tensor, weight, bias)

    return _GroupNorm()


def _instance_norm_builder(*specs, **params):
    op = "InstanceNormFwdOp"
    x, running_mean, running_var, weight, bias = specs
    if not bool(params.get("use_input_stats", True)):
        raise refuse(
            op,
            "param.running_stats",
            "instance norm with running statistics is not planned yet",
        )
    if running_mean is not None or running_var is not None:
        raise refuse(
            op,
            "mutation.not_supported",
            "instance norm mutates the running statistics when they are supplied",
        )
    shape = tuple(x.shape)
    if len(shape) < 2:
        raise refuse(op, "shape.rank", "instance norm needs [batch, channels, ...]")
    batch, channels = int(shape[0]), int(shape[1])
    inner = numel(shape[2:]) if len(shape) > 2 else 1
    eps = float(params.get("eps", 1e-5))
    # Instance norm normalizes each (batch, channel) row: group norm with G = C.
    run = _channel_norm(op, x, weight, bias, batch, channels, channels, inner, eps)

    class _InstanceNorm:
        def __call__(self, tensor, running_mean=None, running_var=None, weight=None, bias=None, **writes):
            del running_mean, running_var, writes
            return run(tensor, weight, bias)

    return _InstanceNorm()


BUILDERS["GroupNormFwdOp"] = _group_norm_builder
BUILDERS["InstanceNormFwdOp"] = _instance_norm_builder


# ---------------------------------------------------------------------------
# Fused residual and adaptive normalization.


def _fused_rms(op: str, x, residual, weight, eps: float):
    require_float(x.dtype, op)
    for name, tensor in (("residual", residual), ("weight", weight)):
        require_float(tensor.dtype, op)
        if tensor.dtype != x.dtype:
            raise refuse(op, f"dtype.{name}", f"{name} and input dtypes differ")
    shape = tuple(x.shape)
    rows, inner = _rows(shape), int(shape[-1])
    device = x.device
    dt = tl_dtype(x.dtype, op)
    plan = row_plan(op, rows, inner, 4, 7, _spm(device))
    rpb, cpb = plan.rows_per_block, plan.inner_per_block
    view = (rows, inner)

    @T.prim_func
    def kernel(
        X: T.Tensor(view, dt),
        R: T.Tensor(view, dt),
        W: T.Tensor((inner,), dt),
        O: T.Tensor(view, dt),
        RO: T.Tensor(view, dt),
    ):
        with T.Kernel(plan.col_blocks, plan.row_blocks, threads=32) as (bx, by):
            a = T.alloc_shared((rpb, cpb), dt)
            r = T.alloc_shared((rpb, cpb), dt)
            s = T.alloc_shared((rpb, cpb), "float32")
            f = T.alloc_shared((rpb, cpb), "float32")
            q = T.alloc_shared((rpb,), "float32")
            w = T.alloc_shared((cpb,), dt)
            o = T.alloc_shared((rpb, cpb), dt)
            ro = T.alloc_shared((rpb, cpb), dt)
            T.copy(X[by * rpb, bx * cpb], a)
            T.copy(R[by * rpb, bx * cpb], r)
            T.copy(W[bx * cpb], w)
            for i, j in T.Parallel(rpb, cpb):
                s[i, j] = T.cast(a[i, j], "float32") + T.cast(r[i, j], "float32")
            # The reference rounds the sum before normalizing it.
            for i, j in T.Parallel(rpb, cpb):
                ro[i, j] = T.cast(s[i, j], dt)
            for i, j in T.Parallel(rpb, cpb):
                f[i, j] = T.cast(ro[i, j], "float32") * T.cast(ro[i, j], "float32")
            T.reduce_sum(f, q, dim=1, clear=True)
            for i, j in T.Parallel(rpb, cpb):
                o[i, j] = T.cast(
                    T.cast(ro[i, j], "float32") * T.rsqrt(q[i] * (1.0 / inner) + eps) * T.cast(w[j], "float32"),
                    dt,
                )
            T.copy(ro, RO[by * rpb, bx * cpb])
            T.copy(o, O[by * rpb, bx * cpb])

    fn = compile(kernel, device)
    return Kernel(
        fn,
        [OutputSpec(shape, x.dtype), OutputSpec(shape, x.dtype)],
        device,
        op=op,
        pre=[lambda t: t.reshape(view), lambda t: t.reshape(view), lambda t: t.reshape(inner)],
        out_pre=lambda t: t.reshape(view),
    )


def _fused_layer(op: str, x, residual, weight, bias, eps: float):
    require_float(x.dtype, op)
    for name, tensor in (("residual", residual), ("weight", weight), ("bias", bias)):
        require_float(tensor.dtype, op)
        if tensor.dtype != x.dtype:
            raise refuse(op, f"dtype.{name}", f"{name} and input dtypes differ")
    shape = tuple(x.shape)
    rows, inner = _rows(shape), int(shape[-1])
    device = x.device
    dt = tl_dtype(x.dtype, op)
    plan = row_plan(op, rows, inner, 4, 8, _spm(device))
    rpb, cpb = plan.rows_per_block, plan.inner_per_block
    view = (rows, inner)
    inv = 1.0 / inner

    @T.prim_func
    def kernel(
        X: T.Tensor(view, dt),
        R: T.Tensor(view, dt),
        W: T.Tensor((inner,), dt),
        B: T.Tensor((inner,), dt),
        O: T.Tensor(view, dt),
        RO: T.Tensor(view, dt),
    ):
        with T.Kernel(plan.col_blocks, plan.row_blocks, threads=32) as (bx, by):
            a = T.alloc_shared((rpb, cpb), dt)
            r = T.alloc_shared((rpb, cpb), dt)
            s = T.alloc_shared((rpb, cpb), "float32")
            f = T.alloc_shared((rpb, cpb), "float32")
            g = T.alloc_shared((rpb, cpb), "float32")
            mean = T.alloc_shared((rpb,), "float32")
            var = T.alloc_shared((rpb,), "float32")
            w = T.alloc_shared((cpb,), dt)
            b = T.alloc_shared((cpb,), dt)
            o = T.alloc_shared((rpb, cpb), dt)
            ro = T.alloc_shared((rpb, cpb), dt)
            T.copy(X[by * rpb, bx * cpb], a)
            T.copy(R[by * rpb, bx * cpb], r)
            T.copy(W[bx * cpb], w)
            T.copy(B[bx * cpb], b)
            for i, j in T.Parallel(rpb, cpb):
                s[i, j] = T.cast(a[i, j], "float32") + T.cast(r[i, j], "float32")
            # The reference rounds the sum to the input dtype before normalizing, so the
            # normalization reads the rounded residual, not the f32 sum.
            for i, j in T.Parallel(rpb, cpb):
                ro[i, j] = T.cast(s[i, j], dt)
            for i, j in T.Parallel(rpb, cpb):
                f[i, j] = T.cast(ro[i, j], "float32")
            T.reduce_sum(f, mean, dim=1, clear=True)
            for i, j in T.Parallel(rpb, cpb):
                g[i, j] = (f[i, j] - mean[i] * inv) * (f[i, j] - mean[i] * inv)
            T.reduce_sum(g, var, dim=1, clear=True)
            for i, j in T.Parallel(rpb, cpb):
                o[i, j] = T.cast(
                    (f[i, j] - mean[i] * inv) * T.rsqrt(var[i] * inv + eps) * T.cast(w[j], "float32") + T.cast(b[j], "float32"),
                    dt,
                )
            T.copy(ro, RO[by * rpb, bx * cpb])
            T.copy(o, O[by * rpb, bx * cpb])

    fn = compile(kernel, device)
    return Kernel(
        fn,
        [OutputSpec(shape, x.dtype), OutputSpec(shape, x.dtype)],
        device,
        op=op,
        pre=[
            lambda t: t.reshape(view),
            lambda t: t.reshape(view),
            lambda t: t.reshape(inner),
            lambda t: t.reshape(inner),
        ],
        out_pre=lambda t: t.reshape(view),
    )


def _ada(op: str, x, scale, shift, gate, eps: float):
    require_float(x.dtype, op)
    for name, tensor in (("scale", scale), ("shift", shift), ("gate", gate)):
        if tensor is None:
            continue
        require_float(tensor.dtype, op)
        if tensor.dtype != x.dtype:
            raise refuse(op, f"dtype.{name}", f"{name} and input dtypes differ")
    shape = tuple(x.shape)
    rows, inner = _rows(shape), int(shape[-1])
    device = x.device
    dt = tl_dtype(x.dtype, op)
    has_gate = gate is not None
    plan = row_plan(op, rows, inner, 4, 8 if has_gate else 7, _spm(device))
    rpb, cpb = plan.rows_per_block, plan.inner_per_block
    view = (rows, inner)
    inv = 1.0 / inner

    if has_gate:

        @T.prim_func
        def kernel(
            X: T.Tensor(view, dt),
            SC: T.Tensor(view, dt),
            SH: T.Tensor(view, dt),
            G: T.Tensor(view, dt),
            O: T.Tensor(view, dt),
        ):
            with T.Kernel(plan.col_blocks, plan.row_blocks, threads=32) as (bx, by):
                a = T.alloc_shared((rpb, cpb), dt)
                sc = T.alloc_shared((rpb, cpb), dt)
                sh = T.alloc_shared((rpb, cpb), dt)
                gate_buf = T.alloc_shared((rpb, cpb), dt)
                f = T.alloc_shared((rpb, cpb), "float32")
                g = T.alloc_shared((rpb, cpb), "float32")
                mean = T.alloc_shared((rpb,), "float32")
                var = T.alloc_shared((rpb,), "float32")
                o = T.alloc_shared((rpb, cpb), dt)
                T.copy(X[by * rpb, bx * cpb], a)
                T.copy(SC[by * rpb, bx * cpb], sc)
                T.copy(SH[by * rpb, bx * cpb], sh)
                T.copy(G[by * rpb, bx * cpb], gate_buf)
                for i, j in T.Parallel(rpb, cpb):
                    f[i, j] = T.cast(a[i, j], "float32")
                T.reduce_sum(f, mean, dim=1, clear=True)
                for i, j in T.Parallel(rpb, cpb):
                    g[i, j] = (T.cast(a[i, j], "float32") - mean[i] * inv) * (T.cast(a[i, j], "float32") - mean[i] * inv)
                T.reduce_sum(g, var, dim=1, clear=True)
                for i, j in T.Parallel(rpb, cpb):
                    o[i, j] = T.cast(
                        T.cast(gate_buf[i, j], "float32")
                        * (
                            T.cast(sc[i, j], "float32") * ((T.cast(a[i, j], "float32") - mean[i] * inv) * T.rsqrt(var[i] * inv + eps))
                            + T.cast(sh[i, j], "float32")
                        ),
                        dt,
                    )
                T.copy(o, O[by * rpb, bx * cpb])

        pre = [lambda t: t.reshape(view)] * 4
    else:

        @T.prim_func
        def kernel(
            X: T.Tensor(view, dt),
            SC: T.Tensor(view, dt),
            SH: T.Tensor(view, dt),
            O: T.Tensor(view, dt),
        ):
            with T.Kernel(plan.col_blocks, plan.row_blocks, threads=32) as (bx, by):
                a = T.alloc_shared((rpb, cpb), dt)
                sc = T.alloc_shared((rpb, cpb), dt)
                sh = T.alloc_shared((rpb, cpb), dt)
                f = T.alloc_shared((rpb, cpb), "float32")
                g = T.alloc_shared((rpb, cpb), "float32")
                mean = T.alloc_shared((rpb,), "float32")
                var = T.alloc_shared((rpb,), "float32")
                o = T.alloc_shared((rpb, cpb), dt)
                T.copy(X[by * rpb, bx * cpb], a)
                T.copy(SC[by * rpb, bx * cpb], sc)
                T.copy(SH[by * rpb, bx * cpb], sh)
                for i, j in T.Parallel(rpb, cpb):
                    f[i, j] = T.cast(a[i, j], "float32")
                T.reduce_sum(f, mean, dim=1, clear=True)
                for i, j in T.Parallel(rpb, cpb):
                    g[i, j] = (T.cast(a[i, j], "float32") - mean[i] * inv) * (T.cast(a[i, j], "float32") - mean[i] * inv)
                T.reduce_sum(g, var, dim=1, clear=True)
                for i, j in T.Parallel(rpb, cpb):
                    o[i, j] = T.cast(
                        T.cast(sc[i, j], "float32") * ((T.cast(a[i, j], "float32") - mean[i] * inv) * T.rsqrt(var[i] * inv + eps))
                        + T.cast(sh[i, j], "float32"),
                        dt,
                    )
                T.copy(o, O[by * rpb, bx * cpb])

        pre = [lambda t: t.reshape(view)] * 3

    fn = compile(kernel, device)
    return Kernel(
        fn,
        [OutputSpec(shape, x.dtype)],
        device,
        op=op,
        pre=pre,
        out_pre=lambda t: t.reshape(view),
    )


def _fused_rms_builder(*specs, **params):
    op = "FusedAddRMSNormFwdOp"
    x, residual, weight = specs
    eps = params.get("eps")
    eps = 1e-6 if eps is None else float(eps)
    return _fused_rms(op, x, residual, weight, eps)


def _fused_layer_builder(*specs, **params):
    op = "FusedAddLayerNormFwdOp"
    x, residual, weight, bias = specs
    eps = params.get("eps")
    eps = 1e-6 if eps is None else float(eps)
    return _fused_layer(op, x, residual, weight, bias, eps)


def _ada_builder(zero: bool):
    op = "AdaLayerNormZeroFwdOp" if zero else "AdaLayerNormFwdOp"

    def build(*specs, **params):
        if zero:
            x, scale, shift, gate = specs
        else:
            x, scale, shift = specs
            gate = None
        eps = params.get("eps")
        eps = 1e-5 if eps is None else float(eps)
        return _ada(op, x, scale, shift, gate, eps)

    return build


BUILDERS["FusedAddRMSNormFwdOp"] = _fused_rms_builder
BUILDERS["FusedAddLayerNormFwdOp"] = _fused_layer_builder
BUILDERS["AdaLayerNormFwdOp"] = _ada_builder(False)
BUILDERS["AdaLayerNormZeroFwdOp"] = _ada_builder(True)
