"""Batch normalization forward (training and inference).

Training computes the per-channel mean and biased variance over ``(N, *spatial)`` in f32,
returns them as ``save_mean``/``save_invstd``, and updates the running statistics in place
with the unbiased variance, matching ``torch.nn.functional.batch_norm``. Inference reads the
running statistics. The affine scale and shift are folded once per channel before the
elementwise pass.
"""

import torch

import tilelang.language as T

from ..common import RowPlan, compile, numel, require_float, row_plan, tl_dtype
from ..device import device_guard, facts_of
from ..errors import refuse
from .reduction import _chain

__all__ = ["BUILDERS"]


def _itemsize(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def _channel_tile(op: str, channels: int) -> tuple[int, int]:
    """A 1-D tile over channels and its block count."""
    if channels == 1:
        return 1, 1
    for tile in range(min(channels, 4096), 1, -1):
        if channels % tile == 0:
            return tile, channels // tile
    return 1, channels


def _train_stats_kernel(
    op: str,
    device,
    channels: int,
    count: int,
    momentum: float,
    eps: float,
    has_running: bool,
):
    tile, blocks = _channel_tile(op, channels)
    inv_count = 1.0 / count
    unbiased = count / (count - 1) if count > 1 else 1.0

    @T.prim_func
    def kernel(
        SUM: T.Tensor((channels,), "float32"),
        SUMSQ: T.Tensor((channels,), "float32"),
        MEAN: T.Tensor((channels,), "float32"),
        INVSTD: T.Tensor((channels,), "float32"),
        RM: T.Tensor((channels,), "float32"),
        RV: T.Tensor((channels,), "float32"),
    ):
        with T.Kernel(blocks, threads=32) as bx:
            s = T.alloc_shared((tile,), "float32")
            q = T.alloc_shared((tile,), "float32")
            mean = T.alloc_shared((tile,), "float32")
            var = T.alloc_shared((tile,), "float32")
            inv = T.alloc_shared((tile,), "float32")
            T.copy(SUM[bx * tile], s)
            T.copy(SUMSQ[bx * tile], q)
            for i in T.Parallel(tile):
                mean[i] = s[i] * inv_count
            for i in T.Parallel(tile):
                var[i] = T.max(q[i] * inv_count - mean[i] * mean[i], 0.0)
            for i in T.Parallel(tile):
                inv[i] = T.rsqrt(var[i] + eps)
            T.copy(mean, MEAN[bx * tile])
            T.copy(inv, INVSTD[bx * tile])
            if has_running:
                rm = T.alloc_shared((tile,), "float32")
                rv = T.alloc_shared((tile,), "float32")
                T.copy(RM[bx * tile], rm)
                T.copy(RV[bx * tile], rv)
                for i in T.Parallel(tile):
                    rm[i] = (1.0 - momentum) * rm[i] + momentum * mean[i]
                for i in T.Parallel(tile):
                    rv[i] = (1.0 - momentum) * rv[i] + momentum * (var[i] * unbiased)
                T.copy(rm, RM[bx * tile])
                T.copy(rv, RV[bx * tile])

    return compile(kernel, device)


def _eval_stats_kernel(op: str, device, channels: int, eps: float):
    tile, blocks = _channel_tile(op, channels)

    @T.prim_func
    def kernel(
        RM: T.Tensor((channels,), "float32"),
        RV: T.Tensor((channels,), "float32"),
        MEAN: T.Tensor((channels,), "float32"),
        INVSTD: T.Tensor((channels,), "float32"),
    ):
        with T.Kernel(blocks, threads=32) as bx:
            rm = T.alloc_shared((tile,), "float32")
            rv = T.alloc_shared((tile,), "float32")
            mean = T.alloc_shared((tile,), "float32")
            inv = T.alloc_shared((tile,), "float32")
            T.copy(RM[bx * tile], rm)
            T.copy(RV[bx * tile], rv)
            for i in T.Parallel(tile):
                mean[i] = rm[i]
            for i in T.Parallel(tile):
                inv[i] = T.rsqrt(rv[i] + eps)
            T.copy(mean, MEAN[bx * tile])
            T.copy(inv, INVSTD[bx * tile])

    return compile(kernel, device)


def _apply_plan(op: str, device, rows: int, inner: int):
    if inner == 1:
        budget = facts_of(device).spm_budget
        for rpb in range(min(rows, 64), 0, -1):
            if rows % rpb == 0 and rpb * 16 <= budget:
                return RowPlan(
                    rows=rows,
                    inner=1,
                    rows_per_block=rpb,
                    inner_per_block=1,
                    row_blocks=rows // rpb,
                    col_blocks=1,
                )
        raise refuse(op, "shape.spm", "a single-element row does not fit the SPM budget")
    return row_plan(op, rows, inner, 4, 4, facts_of(device).spm_budget)


def _apply_kernel(op: str, device, rows: int, inner: int, dtype: torch.dtype, rpb, cpb, row_blocks, col_blocks):
    dt = tl_dtype(dtype, op)

    @T.prim_func
    def kernel(
        X: T.Tensor((rows, inner), dt),
        MEAN: T.Tensor((rows,), "float32"),
        INVSTD: T.Tensor((rows,), "float32"),
        W: T.Tensor((rows,), "float32"),
        B: T.Tensor((rows,), "float32"),
        O: T.Tensor((rows, inner), dt),
    ):
        with T.Kernel(col_blocks, row_blocks, threads=32) as (bx, by):
            a = T.alloc_shared((rpb, cpb), dt)
            mean = T.alloc_shared((rpb,), "float32")
            inv = T.alloc_shared((rpb,), "float32")
            w = T.alloc_shared((rpb,), "float32")
            b = T.alloc_shared((rpb,), "float32")
            o = T.alloc_shared((rpb, cpb), dt)
            T.copy(X[by * rpb, bx * cpb], a)
            T.copy(MEAN[by * rpb], mean)
            T.copy(INVSTD[by * rpb], inv)
            T.copy(W[by * rpb], w)
            T.copy(B[by * rpb], b)
            for i, j in T.Parallel(rpb, cpb):
                o[i, j] = T.cast(
                    (T.cast(a[i, j], "float32") - mean[i]) * inv[i] * w[i] + b[i],
                    dt,
                )
            T.copy(o, O[by * rpb, bx * cpb])

    return compile(kernel, device)


class _BatchNorm:
    def __init__(
        self,
        *,
        device,
        batch: int,
        channels: int,
        spatial: int,
        dtype: torch.dtype,
        training: bool,
        momentum: float,
        eps: float,
        has_running: bool,
        sum_run,
        sq_run,
        stats,
        apply_fn,
        rpb: int,
        cpb: int,
    ) -> None:
        self.device = device
        self.batch = batch
        self.channels = channels
        self.spatial = spatial
        self.dtype = dtype
        self.training = training
        self.has_running = has_running
        self.sum_run = sum_run
        self.sq_run = sq_run
        self.stats = stats
        self.apply_fn = apply_fn
        self.rpb = rpb
        self.cpb = cpb
        self.momentum = momentum
        self.eps = eps

    def __call__(self, tensor, running_mean=None, running_var=None, weight=None, bias=None, **writes):
        del writes
        if self.training and self.has_running:
            for name, stat in (("running_mean", running_mean), ("running_var", running_var)):
                if stat is not None and not stat.is_contiguous():
                    raise refuse(
                        "BatchNormFwdOp",
                        "mutation.not_supported",
                        f"training updates {name} in place, so it must be contiguous",
                    )
        host = tensor.float().reshape(self.batch, self.channels, self.spatial)
        rows = self.batch * self.channels
        channels = self.channels
        device = self.device
        empty = torch.empty
        dummy_rm = torch.zeros((channels,), dtype=torch.float32, device=device)
        dummy_rv = torch.zeros((channels,), dtype=torch.float32, device=device)
        ones = torch.ones((channels,), dtype=torch.float32, device=device)
        zeros = torch.zeros((channels,), dtype=torch.float32, device=device)
        mean = torch.empty((channels,), dtype=torch.float32, device=device)
        invstd = torch.empty((channels,), dtype=torch.float32, device=device)
        rm = running_mean if running_mean is not None else dummy_rm
        rv = running_var if running_var is not None else dummy_rv
        with device_guard(device):
            if self.training:
                total = self.sum_run(host).reshape(channels)
                sumsq = self.sq_run(host).reshape(channels)
                self.stats(total, sumsq, mean, invstd, rm, rv)
            else:
                self.stats(rm, rv, mean, invstd)

            def per_row(values):
                return values.unsqueeze(0).expand(self.batch, channels).reshape(-1).contiguous()

            row_w = per_row(weight if weight is not None else ones)
            row_b = per_row(bias if bias is not None else zeros)
            out = empty(tuple(tensor.shape), dtype=tensor.dtype, device=device)
            self.apply_fn(
                tensor.reshape(rows, self.spatial),
                per_row(mean),
                per_row(invstd),
                row_w,
                row_b,
                out.reshape(rows, self.spatial),
            )
        if self.training:
            return out, mean, invstd
        return out, None, None


def _builder(*specs, **params):
    op = "BatchNormFwdOp"
    x, running_mean, running_var, weight, bias = specs
    require_float(x.dtype, op)
    shape = tuple(x.shape)
    if len(shape) < 2:
        raise refuse(op, "shape.rank", "batch norm needs [batch, channels, ...]")
    batch, channels = int(shape[0]), int(shape[1])
    spatial = numel(shape[2:])
    if numel(shape) == 0:
        raise refuse(op, "shape.empty", "an empty input has no batch statistics")
    training = bool(params.get("training", False))
    momentum = float(params.get("momentum", 0.1))
    eps = float(params.get("eps", 1e-5))
    has_running = running_mean is not None
    if training and batch * spatial <= 1:
        raise refuse(op, "shape.batch", "training needs more than one element per channel")
    if not training and not has_running:
        raise refuse(op, "param.running_stats", "inference needs the running statistics")
    device = x.device
    count = batch * spatial
    sum_run = sq_run = stats = None
    if training:
        # A unit spatial extent has nothing to reduce beyond the batch axis.
        axes = [0, 2] if spatial > 1 else [0]
        sum_run = _chain(op, (batch, channels, spatial), axes, "sum", "none", "none", 1.0, torch.float32, device, False)
        sq_run = _chain(op, (batch, channels, spatial), axes, "sum", "square", "none", 1.0, torch.float32, device, False)
        stats = _train_stats_kernel(op, device, channels, count, momentum, eps, has_running)
    else:
        stats = _eval_stats_kernel(op, device, channels, eps)
    plan = _apply_plan(op, device, batch * channels, spatial)
    apply_fn = _apply_kernel(
        op,
        device,
        batch * channels,
        spatial,
        x.dtype,
        plan.rows_per_block,
        plan.inner_per_block,
        plan.row_blocks,
        plan.col_blocks,
    )
    return _BatchNorm(
        device=device,
        batch=batch,
        channels=channels,
        spatial=spatial,
        dtype=x.dtype,
        training=training,
        momentum=momentum,
        eps=eps,
        has_running=has_running,
        sum_run=sum_run,
        sq_run=sq_run,
        stats=stats,
        apply_fn=apply_fn,
        rpb=plan.rows_per_block,
        cpb=plan.inner_per_block,
    )


def _bwd_plan(op: str, device, rows: int, inner: int, per_element: int):
    """A whole-row (or chunked) tile that fits the SPM budget for the live tiles."""
    budget = facts_of(device).spm_budget
    candidates = [inner] + [value for value in range(min(inner, 65535), 1, -1) if inner % value == 0]
    for cpb in candidates:
        if cpb < 2 or cpb > 65535 or inner // cpb > 512:
            continue
        for rpb in range(min(64, rows), 0, -1):
            if rows % rpb == 0 and rpb * cpb * per_element <= budget:
                return rpb, cpb, rows // rpb, inner // cpb
    raise refuse(op, "shape.spm", f"a {inner}-wide row cannot be reduced within the SPM budget")


def _bwd_stats_kernel(op: str, device, rows: int, length: int, dtype: torch.dtype):
    """Per-(batch, channel) sums of doutput and doutput * x_hat, in f32."""

    rpb, cpb, blocks, chunks = _bwd_plan(op, device, rows, length, 24)
    dt = tl_dtype(dtype, op)
    view = (rows, length)

    @T.prim_func
    def kernel(
        X: T.Tensor(view, dt),
        G: T.Tensor(view, dt),
        MEAN: T.Tensor((rows,), "float32"),
        RSTD: T.Tensor((rows,), "float32"),
        S1: T.Tensor((rows,), "float32"),
        S2: T.Tensor((rows,), "float32"),
    ):
        with T.Kernel(blocks, threads=32) as b:
            x16 = T.alloc_shared((rpb, cpb), dt)
            g16 = T.alloc_shared((rpb, cpb), dt)
            xf = T.alloc_shared((rpb, cpb), "float32")
            gf = T.alloc_shared((rpb, cpb), "float32")
            h = T.alloc_shared((rpb, cpb), "float32")
            mean = T.alloc_shared((rpb,), "float32")
            rstd = T.alloc_shared((rpb,), "float32")
            acc1 = T.alloc_shared((rpb,), "float32")
            acc2 = T.alloc_shared((rpb,), "float32")
            c1 = T.alloc_shared((rpb,), "float32")
            c2 = T.alloc_shared((rpb,), "float32")
            T.copy(MEAN[b * rpb], mean)
            T.copy(RSTD[b * rpb], rstd)
            T.fill(acc1, 0.0)
            T.fill(acc2, 0.0)
            for k in T.serial(chunks):
                T.copy(X[b * rpb, k * cpb], x16)
                T.copy(G[b * rpb, k * cpb], g16)
                for i, j in T.Parallel(rpb, cpb):
                    xf[i, j] = T.cast(x16[i, j], "float32")
                for i, j in T.Parallel(rpb, cpb):
                    gf[i, j] = T.cast(g16[i, j], "float32")
                for i, j in T.Parallel(rpb, cpb):
                    h[i, j] = gf[i, j] * (xf[i, j] - mean[i]) * rstd[i]
                T.reduce(gf, c1, "sum", dim=1, clear=True)
                T.reduce(h, c2, "sum", dim=1, clear=True)
                for i in T.Parallel(rpb):
                    acc1[i] = acc1[i] + c1[i]
                for i in T.Parallel(rpb):
                    acc2[i] = acc2[i] + c2[i]
            T.copy(acc1, S1[b * rpb])
            T.copy(acc2, S2[b * rpb])

    return compile(kernel, device)


def _bwd_grad_kernel(op: str, device, rows: int, length: int, count: int, dtype: torch.dtype):
    """dinput = scale * (count * doutput - dbias - x_hat * dweight) in f32, narrowed once."""

    rpb, cpb, blocks, chunks = _bwd_plan(op, device, rows, length, 20)
    dt = tl_dtype(dtype, op)
    view = (rows, length)
    length_value = float(count)

    @T.prim_func
    def kernel(
        X: T.Tensor(view, dt),
        G: T.Tensor(view, dt),
        MEAN: T.Tensor((rows,), "float32"),
        RSTD: T.Tensor((rows,), "float32"),
        SCALE: T.Tensor((rows,), "float32"),
        BIAS: T.Tensor((rows,), "float32"),
        GW: T.Tensor((rows,), "float32"),
        O: T.Tensor(view, dt),
    ):
        with T.Kernel(blocks, threads=32) as b:
            x16 = T.alloc_shared((rpb, cpb), dt)
            g16 = T.alloc_shared((rpb, cpb), dt)
            xf = T.alloc_shared((rpb, cpb), "float32")
            gf = T.alloc_shared((rpb, cpb), "float32")
            o = T.alloc_shared((rpb, cpb), dt)
            mean = T.alloc_shared((rpb,), "float32")
            rstd = T.alloc_shared((rpb,), "float32")
            scale = T.alloc_shared((rpb,), "float32")
            bias = T.alloc_shared((rpb,), "float32")
            gw = T.alloc_shared((rpb,), "float32")
            T.copy(MEAN[b * rpb], mean)
            T.copy(RSTD[b * rpb], rstd)
            T.copy(SCALE[b * rpb], scale)
            T.copy(BIAS[b * rpb], bias)
            T.copy(GW[b * rpb], gw)
            for k in T.serial(chunks):
                T.copy(X[b * rpb, k * cpb], x16)
                T.copy(G[b * rpb, k * cpb], g16)
                for i, j in T.Parallel(rpb, cpb):
                    xf[i, j] = T.cast(x16[i, j], "float32")
                for i, j in T.Parallel(rpb, cpb):
                    gf[i, j] = T.cast(g16[i, j], "float32")
                for i, j in T.Parallel(rpb, cpb):
                    o[i, j] = T.cast(
                        scale[i] * (length_value * gf[i, j] - bias[i] - (xf[i, j] - mean[i]) * rstd[i] * gw[i]),
                        dt,
                    )
                T.copy(o, O[b * rpb, k * cpb])

    return compile(kernel, device)


def _backward_builder(*specs, **params):
    op = "BatchNormBwdOp"
    del params
    grad_out, x, mean, rstd, weight = specs
    require_float(x.dtype, op)
    if grad_out.dtype != x.dtype:
        raise refuse(op, "dtype.mixed", "doutput and input must share one dtype")
    shape = tuple(x.shape)
    if len(shape) < 2:
        raise refuse(op, "shape.rank", "batch norm needs [batch, channels, ...]")
    batch, channels = int(shape[0]), int(shape[1])
    length = numel(shape[2:])
    rows = batch * channels
    device = x.device
    # The reduce engine needs at least a two-wide row; a unit spatial extent
    # pads one lane with zeros and drops it from the output.
    padded = max(length, 2)
    count = batch * length
    stats = _bwd_stats_kernel(op, device, rows, padded, x.dtype)
    grad = _bwd_grad_kernel(op, device, rows, padded, count, x.dtype)

    def padded_view(tensor: torch.Tensor) -> torch.Tensor:
        view = tensor.reshape(rows, length)
        if padded == length:
            return view
        pad = torch.zeros((rows, padded - length), dtype=tensor.dtype, device=device)
        return torch.cat([view, pad], dim=1)

    class _Callable:
        def __call__(self, doutput, tensor, save_mean, save_invstd, weight_tensor=None, **writes):
            s1 = torch.empty((rows,), dtype=torch.float32, device=device)
            s2 = torch.empty((rows,), dtype=torch.float32, device=device)
            mean_row = save_mean.to(torch.float32).repeat(batch)
            rstd_row = save_invstd.to(torch.float32).repeat(batch)
            with device_guard(device):
                stats(
                    padded_view(tensor),
                    padded_view(doutput),
                    mean_row,
                    rstd_row,
                    s1,
                    s2,
                )
            per_channel_bias = s1.view(batch, channels).sum(dim=0)
            per_channel_weight = s2.view(batch, channels).sum(dim=0)
            base_scale = save_invstd.to(torch.float32) if weight_tensor is None else weight_tensor.to(torch.float32) * save_invstd
            scale_row = (base_scale / count).view(channels, 1).repeat(batch, 1).reshape(-1)
            bias_row = per_channel_bias.view(1, channels).repeat(batch, 1).reshape(-1)
            gw_row = per_channel_weight.view(1, channels).repeat(batch, 1).reshape(-1)
            produced = torch.empty((rows, padded), dtype=tensor.dtype, device=device)
            with device_guard(device):
                grad(
                    padded_view(tensor),
                    padded_view(doutput),
                    mean_row,
                    rstd_row,
                    scale_row,
                    bias_row,
                    gw_row,
                    produced,
                )
            out = writes.get("out")
            if out is None:
                out = torch.empty(shape, dtype=tensor.dtype, device=device)
            out.copy_(produced[:, :length].reshape(shape))
            return out, per_channel_weight, per_channel_bias

    return _Callable()


BUILDERS = {"BatchNormFwdOp": _builder, "BatchNormBwdOp": _backward_builder}
