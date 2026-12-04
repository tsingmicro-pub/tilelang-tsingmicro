"""Mamba SSD helpers that fit the current tile surface.

- ``SSDChunkCumsum`` runs the bias / softplus / clamp pipeline per element (one
  elementwise kernel) and the chunk-local inclusive scan of ``dt * A`` with the
  engine's ``cumsum`` on a host-permuted ``[B, H, C, Q]`` layout.
- ``SSDStatePassing`` is the inter-chunk recurrence ``s = exp(dA) * s + u``. The
  states are permuted to ``[B*H, NC, N]`` on the host so one block per
  ``(batch, head)`` row can walk the chunks in an unrolled serial loop: each
  step stages one column of the decay and one ``[N]`` row of the update.
"""

import torch

import tilelang.language as T

from ..common import compile, require_float, row_plan, tl_dtype
from ..device import device_guard, facts_of
from ..errors import refuse

__all__ = ["BUILDERS"]


# ---------------------------------------------------------------------------
# SSDChunkCumsum


def _dt_pipeline_kernel(
    op: str,
    device,
    rows: int,
    heads: int,
    has_bias: bool,
    softplus: bool,
    dt_min: float,
    dt_max: float,
    out_dtype: torch.dtype,
):
    """``dt_out`` (narrowed) and ``dA = dt_pipeline * A`` (f32) per element."""

    plan = row_plan(op, rows, heads, 4, 8, facts_of(device).spm_budget)
    rpb, cpb = plan.rows_per_block, plan.inner_per_block
    dto = tl_dtype(out_dtype, op)

    @T.prim_func
    def kernel(
        DT: T.Tensor((rows, heads), "float32"),
        A: T.Tensor((heads,), "float32"),
        BIAS: T.Tensor((heads,), "float32"),
        DTO: T.Tensor((rows, heads), dto),
        DAC: T.Tensor((rows, heads), "float32"),
    ):
        with T.Kernel(plan.col_blocks, plan.row_blocks, threads=32) as (bx, by):
            x = T.alloc_shared((rpb, cpb), "float32")
            b = T.alloc_shared((cpb,), "float32")
            a = T.alloc_shared((cpb,), "float32")
            y = T.alloc_shared((rpb, cpb), "float32")
            o = T.alloc_shared((rpb, cpb), dto)
            d = T.alloc_shared((rpb, cpb), "float32")
            T.copy(DT[by * rpb, bx * cpb], x)
            T.copy(BIAS[bx * cpb], b)
            T.copy(A[bx * cpb], a)
            if has_bias and softplus:
                for i, j in T.Parallel(rpb, cpb):
                    y[i, j] = T.max(x[i, j] + b[j], 0.0) + T.log(1.0 + T.exp(-T.abs(x[i, j] + b[j])))
            elif has_bias:
                for i, j in T.Parallel(rpb, cpb):
                    y[i, j] = x[i, j] + b[j]
            elif softplus:
                for i, j in T.Parallel(rpb, cpb):
                    y[i, j] = T.max(x[i, j], 0.0) + T.log(1.0 + T.exp(-T.abs(x[i, j])))
            else:
                for i, j in T.Parallel(rpb, cpb):
                    y[i, j] = x[i, j]
            for i, j in T.Parallel(rpb, cpb):
                o[i, j] = T.cast(T.min(T.max(y[i, j], dt_min), dt_max), dto)
            for i, j in T.Parallel(rpb, cpb):
                d[i, j] = T.min(T.max(y[i, j], dt_min), dt_max) * a[j]
            T.copy(o, DTO[by * rpb, bx * cpb])
            T.copy(d, DAC[by * rpb, bx * cpb])

    return compile(kernel, device)


def _cumsum_kernel(op: str, device, rows: int, inner: int):
    """Inclusive prefix sum along the innermost axis, f32 in and out."""

    plan = row_plan(op, rows, inner, 4, 4, facts_of(device).spm_budget)
    if plan.col_blocks != 1 or plan.inner_per_block != inner:
        raise refuse(op, "shape.spm", f"a {inner}-wide scan does not fit one SPM tile")
    rpb = plan.rows_per_block
    blocks = rows // rpb

    @T.prim_func
    def kernel(X: T.Tensor((rows, inner), "float32"), O: T.Tensor((rows, inner), "float32")):
        with T.Kernel(blocks, threads=32) as bx:
            a = T.alloc_shared((rpb, inner), "float32")
            T.copy(X[bx * rpb, 0], a)
            T.cumsum(a, dim=1)
            T.copy(a, O[bx * rpb, 0])

    return compile(kernel, device)


def _ssd_chunk_cumsum_builder(*specs, **params):
    op = "SSDChunkCumsumFwdOp"
    dt, a = specs[0], specs[1]
    bias = specs[2] if len(specs) > 2 else None
    if dt.dtype != torch.float32 or a.dtype != torch.float32:
        raise refuse(op, "dtype.input", "the chunk cumsum takes float32 dt and A")
    if bias is not None and bias.dtype != torch.float32:
        raise refuse(op, "dtype.input", "the chunk cumsum takes a float32 bias")
    shape = tuple(int(v) for v in dt.shape)
    if len(shape) != 3:
        raise refuse(op, "shape.rank", "dt must be [batch, seq, heads]")
    batch, seq, heads = shape
    chunk = int(params["chunk_size"])
    if chunk <= 0 or seq % chunk:
        raise refuse(op, "shape.chunk", "the sequence length must be a multiple of the chunk")
    chunks = seq // chunk
    out_dtype = params.get("out_dtype") or torch.float32
    require_float(out_dtype, op)
    device = dt.device
    softplus = bool(params.get("dt_softplus", False))
    dt_min = float(params.get("dt_min", 0.0))
    dt_max = float(params.get("dt_max", float("inf")))
    rows = batch * seq

    pipeline = _dt_pipeline_kernel(op, device, rows, heads, bias is not None, softplus, dt_min, dt_max, out_dtype)
    scan_rows = batch * heads * chunks
    scan = _cumsum_kernel(op, device, scan_rows, chunk)
    zero_bias = torch.zeros((heads,), dtype=torch.float32, device=device)

    class _Callable:
        def __call__(self, dt_tensor, a_tensor, bias_tensor=None, **writes):
            del writes
            dto = torch.empty((rows, heads), dtype=out_dtype, device=device)
            dac = torch.empty((rows, heads), dtype=torch.float32, device=device)
            with device_guard(device):
                pipeline(
                    dt_tensor.reshape(rows, heads),
                    a_tensor,
                    zero_bias if bias_tensor is None else bias_tensor,
                    dto,
                    dac,
                )
            # [B, S, H] -> [B, C, Q, H] -> [B, H, C, Q], then the row scan.
            dac_view = dac.reshape(batch, chunks, chunk, heads).permute(0, 3, 1, 2).contiguous().reshape(scan_rows, chunk)
            scanned = torch.empty_like(dac_view)
            with device_guard(device):
                scan(dac_view, scanned)
            cumsum = scanned.reshape(batch, heads, chunks, chunk)
            dt_out = dto.reshape(batch, chunks, chunk, heads).permute(0, 3, 1, 2).contiguous()
            return dt_out, cumsum

    return _Callable()


# ---------------------------------------------------------------------------
# SSDStatePassing


def _state_passing_kernel(op: str, device, rows: int, chunks: int, states: int, dtype: torch.dtype):
    """``prev[c]`` is the state before chunk ``c``; the unrolled loop walks the chunks.

    Every buffer is laid out chunk-major (``[chunks, rows, ...]``) so each step's
    slab is contiguous: a per-row column read of a row-major ``[rows, chunks]``
    decay would be a strided gather across the chunk axis.
    """

    dt = tl_dtype(dtype, op)
    plan = row_plan(op, rows, states, 4, 6, facts_of(device).spm_budget)
    if plan.col_blocks != 1 or plan.inner_per_block != states:
        raise refuse(op, "shape.spm", f"a {states}-wide state does not fit one SPM tile")
    rpb = plan.rows_per_block
    blocks = rows // rpb

    @T.prim_func
    def kernel(
        ST: T.Tensor((chunks * rows, states), dt),
        DAC: T.Tensor((chunks * rows,), "float32"),
        INIT: T.Tensor((rows, states), "float32"),
        PREV: T.Tensor((chunks * rows, states), "float32"),
        FINAL: T.Tensor((rows, states), "float32"),
    ):
        with T.Kernel(blocks, threads=32) as bx:
            s = T.alloc_shared((rpb, states), "float32")
            st16 = T.alloc_shared((rpb, states), dt)
            st = T.alloc_shared((rpb, states), "float32")
            col = T.alloc_shared((rpb,), "float32")
            scale = T.alloc_shared((rpb,), "float32")
            prev = T.alloc_shared((rpb, states), "float32")
            T.copy(INIT[bx * rpb, 0], s)
            for step in T.serial(chunks):
                # prev = s before the chunk's update.
                for i, j in T.Parallel(rpb, states):
                    prev[i, j] = s[i, j]
                T.copy(prev, PREV[step * rows + bx * rpb, 0])
                # The decay is one scalar per row and chunk, laid out chunk-major.
                T.copy(DAC[step * rows + bx * rpb], col)
                for i in T.Parallel(rpb):
                    scale[i] = T.exp(col[i])
                T.copy(ST[step * rows + bx * rpb, 0], st16)
                for i, j in T.Parallel(rpb, states):
                    st[i, j] = T.cast(st16[i, j], "float32")
                for i, j in T.Parallel(rpb, states):
                    s[i, j] = scale[i] * s[i, j] + st[i, j]
            T.copy(s, FINAL[bx * rpb, 0])

    return compile(kernel, device)


def _ssd_state_passing_builder(*specs, **params):
    op = "SSDStatePassingFwdOp"
    del params
    states, decay = specs[0], specs[1]
    require_float(states.dtype, op)
    if len(specs) > 2 and specs[2] is not None and specs[2].dtype != torch.float32:
        raise refuse(op, "dtype.initial", "the initial state must be float32")
    if tuple(decay.shape) != (states.shape[0], states.shape[2], states.shape[1]):
        raise refuse(op, "shape.decay", "the decay must be [batch, heads, chunks] for [batch, chunks, heads, state]")
    batch, chunks, heads, width = (int(v) for v in states.shape)
    if chunks <= 0:
        raise refuse(op, "shape.chunks", "the state passing needs at least one chunk")
    device = states.device
    rows = batch * heads
    kernel = _state_passing_kernel(op, device, rows, chunks, width, states.dtype)
    zero_init = torch.zeros((rows, width), dtype=torch.float32, device=device)

    class _Callable:
        def __call__(self, states_tensor, decay_tensor, initial_tensor=None, **writes):
            del writes
            # [B, C, H, N] -> [C, B*H, N] and the decay to [C, B*H].
            staged = states_tensor.permute(1, 0, 2, 3).contiguous().reshape(chunks * rows, width)
            decay_rows = decay_tensor.permute(2, 0, 1).contiguous().reshape(chunks * rows)
            init = zero_init if initial_tensor is None else initial_tensor.reshape(rows, width).to(torch.float32)
            prev = torch.empty((chunks * rows, width), dtype=torch.float32, device=device)
            final = torch.empty((rows, width), dtype=torch.float32, device=device)
            with device_guard(device):
                kernel(staged, decay_rows, init, prev, final)
            return (
                prev.reshape(chunks, batch, heads, width).permute(1, 0, 2, 3).contiguous(),
                final.reshape(batch, heads, width),
            )

    return _Callable()


BUILDERS = {
    "SSDChunkCumsumFwdOp": _ssd_chunk_cumsum_builder,
    "SSDStatePassingFwdOp": _ssd_state_passing_builder,
}
