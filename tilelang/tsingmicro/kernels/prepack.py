# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Pre-pack a static weight into the engine's channel-blocked layout.

The NE reads an operand in the blocked layout `(channel/64, rows, 64)`. Doing
that transform inside a kernel costs a full SPM scratch copy per step, so a
static weight is instead laid out once, outside the kernel. The kernel then
copies contiguous runs (see `tsm_mlir_tx81_blocked_prepack.md`).

The returned tensor keeps the weight's logical shape `[K, N]`; only its memory
order is blocked. Pass it to a kernel whose B parameter is declared pre-packed
and compile that kernel with ``TSM_PREPACKED_PARAMS=<b index>``: the
``pass_configs={"tl.tx81_prepacked_b": 1}`` form is not available yet because
the key is not registered in the pass-config table.
"""

from __future__ import annotations

BLOCK = 64


def _torch_repack(weight):
    rows, channel = int(weight.shape[0]), int(weight.shape[1])
    return weight.reshape(rows, channel // BLOCK, BLOCK).permute(1, 0, 2).contiguous().view(rows, channel)


def _kernel_repack(weight):
    """Run the TileLang prepack kernel, or return None when it does not apply."""

    try:
        import torch
    except ImportError:
        return None
    if getattr(getattr(weight, "device", None), "type", None) != "txda":
        return None
    rows, channel = int(weight.shape[0]), int(weight.shape[1])
    tile_rows = 256 if rows % 256 == 0 else (64 if rows % 64 == 0 else 0)
    dtype = str(weight.dtype).replace("torch.", "")
    if tile_rows == 0 or dtype not in ("float16", "bfloat16", "float32"):
        return None
    flat = torch.empty(rows * channel, dtype=weight.dtype, device=weight.device)
    view = flat.view(-1, BLOCK)
    try:
        compiled = _compiled_kernel(weight, view, tile_rows, dtype)
        compiled(weight, view)
    except Exception:
        return None
    return flat.view(rows, channel)


_COMPILED: dict[tuple, object] = {}


def _compiled_kernel(weight, view, tile_rows: int, dtype: str):
    """Compile once per shape/dtype; the wrapper is not cheap per call."""

    key = (tuple(weight.shape), str(weight.dtype), tile_rows)
    compiled = _COMPILED.get(key)
    if compiled is None:
        from .prepack_kernel import prepack_kernel

        compiled = prepack_kernel.compile(weight, view, rows=tile_rows, dtype=dtype)
        _COMPILED[key] = compiled
    return compiled


def prepack_blocked(weight):
    """Return *weight* reordered into the blocked layout, same shape.

    Uses the TileLang prepack kernel on a TX81 device and falls back to the
    torch permute when the kernel does not apply (CPU tensor, unsupported
    dtype or shape, or a compile failure).
    """

    shape = getattr(weight, "shape", None)
    if shape is None or len(shape) != 2:
        raise ValueError(f"prepack_blocked requires a 2-D weight, got {shape}")
    channel = int(shape[1])
    if channel <= BLOCK or channel % BLOCK != 0:
        raise ValueError(f"prepack_blocked requires channel > {BLOCK} and a multiple of {BLOCK}, got {channel}")
    if not bool(weight.is_contiguous()):
        raise ValueError("prepack_blocked requires a contiguous weight")
    repacked = _kernel_repack(weight)
    if repacked is not None:
        return repacked
    return _torch_repack(weight)
