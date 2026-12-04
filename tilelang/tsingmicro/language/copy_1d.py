# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""TX81-only copy with a run-time element count.

A partial tail tile needs to move exactly its live elements, but ``T.copy``
carries static region extents. ``copy_1d`` takes the count as a normal
expression, so a kernel can pass ``T.min(tile, remaining)``; the emitter lowers
it to one DMA descriptor whose count is an SSA value.
"""

from __future__ import annotations

from tvm import ir, tirx
from tvm.tirx import Buffer, BufferLoad, PrimExpr
from tvm_ffi import get_global_func

COPY_1D_OP = "tl.tileop.copy1d"


def _tile_op(op_key: str):
    """Register a TX81-only tile op lazily, like the atomic extension."""

    try:
        return ir.Op.get(op_key)
    except AttributeError:
        get_global_func("ir.RegisterOp")(op_key, f"TileLang tile op {op_key}")
        # Tile ops are opaque calls (CallEffectKind::kOpaque == 3).
        ir.register_op_attr(op_key, "TCallEffectKind", 3)
        return ir.Op.get(op_key)


def _start(value: Buffer | BufferLoad) -> BufferLoad:
    """The start load of a copy operand."""

    if isinstance(value, BufferLoad):
        return value
    if isinstance(value, Buffer):
        return tirx.BufferLoad(value, [tirx.IntImm("int32", 0) for _ in value.shape])
    raise TypeError(f"copy_1d expects a Buffer or a BufferLoad, got {type(value).__name__}")


def copy_1d(src: Buffer | BufferLoad, dst: Buffer | BufferLoad, count: PrimExpr) -> PrimExpr:
    """Copy ``count`` contiguous elements from the src start to the dst start.

    Both sides are interpreted as flat row-major element ranges; one side must
    be shared memory. The caller is responsible for keeping
    ``start + count`` inside both buffers.
    """

    return tirx.call_intrin("handle", _tile_op(COPY_1D_OP), _start(src), _start(dst), count)
