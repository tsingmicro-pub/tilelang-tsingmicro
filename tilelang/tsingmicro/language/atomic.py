# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""TX81-only tile-region atomics.

``atomic_mul`` has no cross-backend TileOperator node; the TX81 emitter lowers
the call directly to its RDMA / CT vector-op / WDMA read-modify-write
sequence. The tile op is therefore registered lazily here instead of in a
shared backend implementation.
"""

from __future__ import annotations

from tvm import ir, tirx
from tvm.tirx import Buffer, PrimExpr
from tvm_ffi import get_global_func

from tilelang.language.utils import _normalize_annotations, get_extent
from tilelang.utils.language import legalize_pairwise_extents, to_buffer_region

ATOMIC_MUL_OP = "tl.tileop.atomicmul"


def _tile_op(op_key: str):
    try:
        return ir.Op.get(op_key)
    except AttributeError:
        get_global_func("ir.RegisterOp")(op_key, f"TileLang tile op {op_key}")
        # Tile ops are opaque calls (CallEffectKind::kOpaque == 3).
        ir.register_op_attr(op_key, "TCallEffectKind", 3)
        return ir.Op.get(op_key)


def atomic_mul(dst: Buffer, value: PrimExpr, annotations: dict | None = None) -> PrimExpr:
    """Atomically multiply ``value`` into a global tile-region destination."""

    src_extent = get_extent(value)
    dst_extent = get_extent(dst)
    if dst_extent is None and src_extent is None:
        raise NotImplementedError("atomic_mul supports tile-region operands only")
    if isinstance(dst, Buffer) and isinstance(value, Buffer):
        ir.assert_structural_equal(dst.shape, value.shape)
    assert src_extent or dst_extent, "Can't deduce atomicmul extents from args"
    if src_extent:
        value = to_buffer_region(value, access_type="r", extents=src_extent)
    src_extent = list(src_extent) if src_extent else [1] * len(dst_extent)
    dst_extent = list(dst_extent) if dst_extent else [1] * len(src_extent)
    src_extent, dst_extent = legalize_pairwise_extents(src_extent, dst_extent)
    dst = to_buffer_region(dst, access_type="w", extents=dst_extent)
    ann = _normalize_annotations(annotations)
    return tirx.call_intrin("handle", _tile_op(ATOMIC_MUL_OP), value, dst, annotations=ann)
