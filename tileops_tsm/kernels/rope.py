"""Rotary position embedding: standard, scaled variants, and packed positions.

The cos/sin tables depend only on the constructor parameters (and, for LongRoPE,
on the rescale-factor tensor), so they are built on the device as the reference
does and passed to the kernel. The rotation is computed in f32 and rounded once,
matching ``workloads/rope.py``.

The pair access is an affine elementwise index (``x[..., j + half]``,
``x[..., 2*j]``), which the emitter materializes with a gather-scatter SPM copy.
"""

import math

import torch

import tilelang.language as T

from ..common import compile, require_float, row_plan, tl_dtype
from ..device import device_guard, facts_of
from ..errors import refuse

__all__ = ["BUILDERS"]


def _frequency_tables(seq_len: int, head_dim: int, base: float, dtype: torch.dtype, device: torch.device):
    """The reference's cos/sin, rounded to the input dtype at build time."""
    half = head_dim // 2
    freqs = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, freqs)
    return torch.cos(angles).to(dtype), torch.sin(angles).to(dtype)


# ---------------------------------------------------------------------------
# Scaled frequency tables, following workloads/rope.py exactly.


def _llama31_tables(
    seq_len: int,
    head_dim: int,
    *,
    base: float = 10000.0,
    scaling_factor: float = 8.0,
    low_freq_factor: float = 1.0,
    high_freq_factor: float = 4.0,
    original_max_position: int = 8192,
    dtype: torch.dtype,
    device: torch.device,
    **_,
):
    half = head_dim // 2
    freqs = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    low_freq_wavelen = original_max_position / low_freq_factor
    high_freq_wavelen = original_max_position / high_freq_factor
    scaled = []
    for freq in freqs:
        wavelen = 2 * math.pi / freq.item()
        if wavelen < high_freq_wavelen:
            scaled.append(freq)
        elif wavelen > low_freq_wavelen:
            scaled.append(freq / scaling_factor)
        else:
            smooth = (original_max_position / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
            scaled.append((1 - smooth) * freq / scaling_factor + smooth * freq)
    freqs = torch.stack(scaled)
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, freqs)
    return torch.cos(angles).to(dtype), torch.sin(angles).to(dtype)


def _yarn_correction_dim(num_rotations: float, dim: int, base: float, max_position: int) -> float:
    return dim * math.log(max_position / (num_rotations * 2 * math.pi)) / (2 * math.log(base))


def _yarn_correction_range(beta_fast: float, beta_slow: float, dim: int, base: float, max_position: int) -> tuple[int, int]:
    low = math.floor(_yarn_correction_dim(beta_fast, dim, base, max_position))
    high = math.ceil(_yarn_correction_dim(beta_slow, dim, base, max_position))
    return max(low, 0), min(high, dim - 1)


def _yarn_tables(
    seq_len: int,
    head_dim: int,
    *,
    base: float = 10000.0,
    scaling_factor: float = 16.0,
    original_max_position: int = 4096,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    attn_factor: float = 1.0,
    dtype: torch.dtype,
    device: torch.device,
    **_,
):
    half = head_dim // 2
    indices = torch.arange(0, half, device=device, dtype=torch.float32)
    freq_extra = 1.0 / (base ** (indices / half))
    freq_inter = 1.0 / ((scaling_factor * base) ** (indices / half))
    low, high = _yarn_correction_range(beta_fast, beta_slow, half, base, original_max_position)
    if low == high:
        high = high + 1
    mask = 1.0 - torch.clamp((indices - low) / (high - low), 0.0, 1.0)
    inv_freq = freq_inter * (1.0 - mask) + freq_extra * mask
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    return (torch.cos(angles) * attn_factor).to(dtype), (torch.sin(angles) * attn_factor).to(dtype)


def _longrope_tables(
    seq_len: int,
    head_dim: int,
    *,
    base: float = 10000.0,
    rescale_factors=None,
    max_position: int = 4096,
    original_max_position: int = 4096,
    dtype: torch.dtype,
    device: torch.device,
    **_,
):
    half = head_dim // 2
    indices = torch.arange(0, half, device=device, dtype=torch.float32)
    divisor = base ** (indices / half)
    if rescale_factors is not None:
        divisor = rescale_factors.to(device=device, dtype=torch.float32) * divisor
    freqs = 1.0 / divisor
    scale = max_position / original_max_position
    if scale > 1.0:
        factor = math.sqrt(1.0 + math.log(scale) / math.log(original_max_position))
    else:
        factor = 1.0
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, freqs)
    return (torch.cos(angles) * factor).to(dtype), (torch.sin(angles) * factor).to(dtype)


# ---------------------------------------------------------------------------
# Kernels


def _layout_of(op: str, shape: tuple[int, ...], input_layout: str):
    """(seq_len, rows, batch, heads) for the 1-D or 2-D layout."""
    if input_layout == "1d":
        if len(shape) != 2:
            raise refuse(op, "shape.rank", "the 1d layout needs [seq, head_dim]")
        return int(shape[0]), int(shape[0]), 1, 1
    if input_layout == "2d":
        if len(shape) != 4:
            raise refuse(op, "shape.rank", "the 2d layout needs [batch, seq, heads, head_dim]")
        batch, seq_len, heads = int(shape[0]), int(shape[1]), int(shape[2])
        return seq_len, batch * heads * seq_len, batch, heads
    raise refuse(op, "param.input_layout", f"unsupported input_layout {input_layout!r}")


def _rope_kernel(op: str, device, rows: int, head_dim: int, dtype: torch.dtype, layout: str):
    half = head_dim // 2
    dt = tl_dtype(dtype, op)
    # a, cos, sin, o plus the two materialized pair halves and the store temp.
    plan = row_plan(op, rows, head_dim, 4, 9, facts_of(device).spm_budget)
    rpb = plan.rows_per_block
    blocks = rows // rpb

    @T.prim_func
    def kernel(
        X: T.Tensor((rows, head_dim), dt),
        COS: T.Tensor((rows, half), dt),
        SIN: T.Tensor((rows, half), dt),
        O: T.Tensor((rows, head_dim), dt),
    ):
        with T.Kernel(blocks, threads=32) as by:
            a = T.alloc_shared((rpb, head_dim), dt)
            cos = T.alloc_shared((rpb, half), dt)
            sin = T.alloc_shared((rpb, half), dt)
            o = T.alloc_shared((rpb, head_dim), dt)
            T.copy(X[by * rpb, 0], a)
            T.copy(COS[by * rpb, 0], cos)
            T.copy(SIN[by * rpb, 0], sin)
            if layout == "neox":
                for i, j in T.Parallel(rpb, half):
                    o[i, j] = T.cast(
                        T.cast(a[i, j], "float32") * T.cast(cos[i, j], "float32")
                        - T.cast(a[i, j + half], "float32") * T.cast(sin[i, j], "float32"),
                        dt,
                    )
                for i, j in T.Parallel(rpb, half):
                    o[i, j + half] = T.cast(
                        T.cast(a[i, j + half], "float32") * T.cast(cos[i, j], "float32")
                        + T.cast(a[i, j], "float32") * T.cast(sin[i, j], "float32"),
                        dt,
                    )
            else:
                for i, j in T.Parallel(rpb, half):
                    o[i, 2 * j] = T.cast(
                        T.cast(a[i, 2 * j], "float32") * T.cast(cos[i, j], "float32")
                        - T.cast(a[i, 2 * j + 1], "float32") * T.cast(sin[i, j], "float32"),
                        dt,
                    )
                for i, j in T.Parallel(rpb, half):
                    o[i, 2 * j + 1] = T.cast(
                        T.cast(a[i, 2 * j + 1], "float32") * T.cast(cos[i, j], "float32")
                        + T.cast(a[i, 2 * j], "float32") * T.cast(sin[i, j], "float32"),
                        dt,
                    )
            T.copy(o, O[by * rpb, 0])

    return compile(kernel, device), rpb


def _rotation_callable(x, shape, input_layout, kernel, tables, op):
    """Run the compiled rotation over a 1-D or 2-D layout, with per-call tables."""

    device = x.device
    seq_len, rows, batch, heads = _layout_of(op, shape, input_layout)
    head_dim = int(shape[-1])

    class _Callable:
        def __call__(self, tensor: torch.Tensor, **writes):
            del writes
            cos, sin = tables()
            out = torch.empty(shape, dtype=tensor.dtype, device=device)
            with device_guard(device):
                if input_layout == "1d":
                    kernel(
                        tensor.reshape(rows, head_dim),
                        cos,
                        sin,
                        out.reshape(rows, head_dim),
                    )
                else:
                    moved = tensor.permute(0, 2, 1, 3).contiguous().reshape(rows, head_dim)
                    produced = torch.empty((rows, head_dim), dtype=tensor.dtype, device=device)
                    kernel(moved, cos, sin, produced)
                    out.copy_(produced.reshape(batch, heads, seq_len, head_dim).permute(0, 2, 1, 3).contiguous())
            return out

    return _Callable()


def _table_rows(cos, sin, seq_len, rows, batch, heads):
    if rows == seq_len:
        return cos, sin
    return cos.repeat(batch * heads, 1), sin.repeat(batch * heads, 1)


def _builder(*specs, **params):
    op = "RoPEFwdOp"
    (x,) = specs
    require_float(x.dtype, op)
    shape = tuple(x.shape)
    head_dim = int(shape[-1])
    if head_dim % 2:
        raise refuse(op, "shape.head_dim", "the head dimension must be even")
    layout = params.get("rope_layout", "neox")
    if layout not in ("neox", "interleaved"):
        raise refuse(op, "param.rope_layout", f"unsupported rope_layout {layout!r}")
    input_layout = params.get("input_layout", "1d")
    base = float(params.get("base", 10000.0))
    device = x.device
    seq_len, rows, batch, heads = _layout_of(op, shape, input_layout)
    kernel, _ = _rope_kernel(op, device, rows, head_dim, x.dtype, layout)
    cos, sin = _frequency_tables(seq_len, head_dim, base, x.dtype, device)
    table_cos, table_sin = _table_rows(cos, sin, seq_len, rows, batch, heads)
    return _rotation_callable(x, shape, input_layout, kernel, lambda: (table_cos, table_sin), op)


def _variant_builder(op: str, table_fn):
    """A scaled variant: same rotation, a different frequency table."""

    def build(*specs, **params):
        (x,) = specs
        require_float(x.dtype, op)
        shape = tuple(x.shape)
        head_dim = int(shape[-1])
        if head_dim % 2:
            raise refuse(op, "shape.head_dim", "the head dimension must be even")
        input_layout = params.get("input_layout", "1d")
        device = x.device
        seq_len, rows, batch, heads = _layout_of(op, shape, input_layout)
        kernel, _ = _rope_kernel(op, device, rows, head_dim, x.dtype, "neox")
        cos, sin = table_fn(
            seq_len,
            head_dim,
            dtype=x.dtype,
            device=device,
            **{k: v for k, v in params.items() if k != "input_layout"},
        )
        table_cos, table_sin = _table_rows(cos, sin, seq_len, rows, batch, heads)
        return _rotation_callable(x, shape, input_layout, kernel, lambda: (table_cos, table_sin), op)

    return build


def _position_ids_builder(*specs, **params):
    op = "RoPENeoxPositionIdsFwdOp"
    x, positions = specs
    require_float(x.dtype, op)
    shape = tuple(x.shape)
    if len(shape) != 3:
        raise refuse(op, "shape.rank", "the packed layout needs [tokens, heads, head_dim]")
    tokens, heads, head_dim = int(shape[0]), int(shape[1]), int(shape[2])
    max_position = int(params["max_position"])
    base = float(params.get("base", 10000.0))
    rotary_dim = params.get("rotary_dim")
    rotary = int(rotary_dim) if rotary_dim is not None else head_dim
    if rotary % 2 or rotary > head_dim or rotary <= 0:
        raise refuse(op, "shape.rotary_dim", "rotary_dim must be even and within the head")
    half = rotary // 2
    device = x.device
    dt = tl_dtype(x.dtype, op)
    cache_cos, cache_sin = _frequency_tables(max_position, rotary, base, x.dtype, device)
    rows = tokens * heads
    plan = row_plan(op, rows, head_dim, 4, 9, facts_of(device).spm_budget)
    rpb = plan.rows_per_block

    @T.prim_func
    def kernel(
        X: T.Tensor((rows, head_dim), dt),
        COS: T.Tensor((rows, half), dt),
        SIN: T.Tensor((rows, half), dt),
        O: T.Tensor((rows, head_dim), dt),
    ):
        with T.Kernel(rows // rpb, threads=32) as by:
            a = T.alloc_shared((rpb, head_dim), dt)
            cos = T.alloc_shared((rpb, half), dt)
            sin = T.alloc_shared((rpb, half), dt)
            o = T.alloc_shared((rpb, head_dim), dt)
            T.copy(X[by * rpb, 0], a)
            T.copy(COS[by * rpb, 0], cos)
            T.copy(SIN[by * rpb, 0], sin)
            # The tail beyond rotary_dim is a plain copy.
            T.copy(a, o)
            for i, j in T.Parallel(rpb, half):
                o[i, j] = T.cast(
                    T.cast(a[i, j], "float32") * T.cast(cos[i, j], "float32")
                    - T.cast(a[i, j + half], "float32") * T.cast(sin[i, j], "float32"),
                    dt,
                )
            for i, j in T.Parallel(rpb, half):
                o[i, j + half] = T.cast(
                    T.cast(a[i, j + half], "float32") * T.cast(cos[i, j], "float32")
                    + T.cast(a[i, j], "float32") * T.cast(sin[i, j], "float32"),
                    dt,
                )
            T.copy(o, O[by * rpb, 0])

    from ..common import compile as _compile
    from ..device import device_guard as _guard

    fn = _compile(kernel, device)

    class _Callable:
        def __call__(self, tensor: torch.Tensor, position_ids: torch.Tensor, **writes):
            del writes
            index = position_ids.detach().to("cpu", torch.long)
            cos_rows = cache_cos.index_select(0, index)
            sin_rows = cache_sin.index_select(0, index)
            cos_full = cos_rows.repeat_interleave(heads, dim=0)
            sin_full = sin_rows.repeat_interleave(heads, dim=0)
            out = torch.empty(shape, dtype=tensor.dtype, device=device)
            with _guard(device):
                fn(
                    tensor.reshape(rows, head_dim),
                    cos_full,
                    sin_full,
                    out.reshape(rows, head_dim),
                )
            return out

    return _Callable()


BUILDERS = {
    "RoPEFwdOp": _builder,
    "RoPELlama31FwdOp": _variant_builder("RoPELlama31FwdOp", _llama31_tables),
    "YaRNFwdOp": _variant_builder("YaRNFwdOp", _yarn_tables),
    "LongRoPEFwdOp": _variant_builder("LongRoPEFwdOp", _longrope_tables),
    "RoPENeoxPositionIdsFwdOp": _position_ids_builder,
}
