# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Multi-axis reductions for the TX81 dialect.

The TX81 emitter expands a multi-axis reduction into a chain of single-axis
``xta.reduce`` operations, so the frontend only has to carry the axis set. The
single-axis forms delegate to the default language implementation.
"""

from __future__ import annotations

from tvm import tirx

from tilelang.language import reduce as _base_reduce
from tilelang.language import reduce_max as _base_reduce_max
from tilelang.language import reduce_min as _base_reduce_min
from tilelang.language import reduce_sum as _base_reduce_sum
from tilelang.language.common import evaluate
from tilelang.language.utils import _normalize_annotations
from tilelang.utils.language import retrieve_shape, to_tile_region

REDUCE_OP_KEY = "tl.tileop.reduce"


def _legalize_axes(buffer, dim) -> list[int]:
    rank = len(retrieve_shape(buffer))
    items = list(dim) if isinstance(dim, (list, tuple)) else [dim]
    axes = []
    for item in items:
        axis = int(item)
        if axis < 0:
            axis += rank
        if axis < 0 or axis >= rank:
            raise ValueError(f"reduce axis {axis} is out of range for rank {rank}")
        axes.append(axis)
    if len(set(axes)) != len(axes):
        raise ValueError(f"reduce axes must be unique, got {axes}")
    return sorted(axes)


def _multi_axis_reduce(buffer, out, reduce_type, dim, clear, annotations):
    axes = _legalize_axes(buffer, dim)
    if len(axes) == 1:
        return _base_reduce(buffer, out, reduce_type, axes[0], clear, annotations=annotations)
    if not clear:
        raise ValueError("TX81 multi-axis reduce supports clear=True only")
    buf_shape = retrieve_shape(buffer)
    out_shape = retrieve_shape(out)
    reduced = set(axes)
    expected = [
        [size for index, size in enumerate(buf_shape) if index not in reduced],
        [1 if index in reduced else size for index, size in enumerate(buf_shape)],
    ]
    if list(out_shape) not in expected:
        raise ValueError(
            f"Invalid reduce output shape, buffer shape is {buf_shape}, dim is {dim}, "
            f"output shape is {out_shape}, expected shapes are {expected}"
        )
    ann = _normalize_annotations(annotations)
    ann["reduce_axis_mask"] = sum(1 << axis for axis in axes)
    return evaluate(
        tirx.call_intrin(
            "handle",
            tirx.op.Op.get(REDUCE_OP_KEY),
            to_tile_region(buffer, access_type="r"),
            to_tile_region(out, access_type="w"),
            reduce_type,
            axes[0],
            True,
            annotations=ann,
        )
    )


def reduce(buffer, out, reduce_type, dim, clear, batch: int = 1, annotations: dict | None = None):
    """Reduce one or more axes; multi-axis forms are expanded by the emitter."""

    if isinstance(dim, (list, tuple)):
        if batch != 1:
            raise ValueError("TX81 multi-axis reduce supports batch=1 only")
        return _multi_axis_reduce(buffer, out, reduce_type, dim, clear, annotations)
    return _base_reduce(buffer, out, reduce_type, dim, clear, batch=batch, annotations=annotations)


def reduce_sum(buffer, out, dim=-1, clear: bool = True, batch: int = 1, annotations: dict | None = None):
    if isinstance(dim, (list, tuple)):
        return _multi_axis_reduce(buffer, out, "sum", dim, clear, annotations)
    return _base_reduce_sum(buffer, out, dim=dim, clear=clear, batch=batch, annotations=annotations)


def reduce_max(buffer, out, dim=-1, clear: bool = True, batch: int = 1, annotations: dict | None = None):
    if isinstance(dim, (list, tuple)):
        return _multi_axis_reduce(buffer, out, "max", dim, clear, annotations)
    return _base_reduce_max(buffer, out, dim=dim, clear=clear, batch=batch, annotations=annotations)


def reduce_min(buffer, out, dim=-1, clear: bool = True, batch: int = 1, annotations: dict | None = None):
    if isinstance(dim, (list, tuple)):
        return _multi_axis_reduce(buffer, out, "min", dim, clear, annotations)
    return _base_reduce_min(buffer, out, dim=dim, clear=clear, batch=batch, annotations=annotations)
