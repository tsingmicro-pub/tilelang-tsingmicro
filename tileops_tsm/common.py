"""Shared kernel infrastructure: dtypes, static plans, compilation and the call wrapper."""

from __future__ import annotations

import dataclasses
import threading
from collections.abc import Callable, Iterable, Sequence

import torch

from .device import allocate, device_guard
from .errors import refuse

__all__ = [
    "Kernel",
    "OutputSpec",
    "RowPlan",
    "TARGET",
    "broadcast_shape",
    "compile",
    "flat_plan",
    "numel",
    "require_divisible",
    "require_float",
    "row_plan",
    "tl_dtype",
    "torch_dtype",
]

TARGET = "tx81"

_TL_DTYPE = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}
_TORCH_DTYPE = {value: key for key, value in _TL_DTYPE.items()}
_FLOAT_DTYPES = frozenset(_TL_DTYPE)


def tl_dtype(dtype: torch.dtype, op: str) -> str:
    """The TileLang spelling of *dtype*, or a refusal."""
    name = _TL_DTYPE.get(dtype)
    if name is None:
        raise refuse(
            op,
            "dtype.unsupported",
            "TX81 vector arithmetic serves float16, bfloat16 and float32; "
            f"got {dtype}; integer elementwise runs through f32 and cannot be exact",
        )
    return name


def torch_dtype(name: str) -> torch.dtype:
    return _TORCH_DTYPE[name]


def require_float(dtype: torch.dtype, op: str) -> torch.dtype:
    if dtype not in _FLOAT_DTYPES:
        raise refuse(
            op,
            "dtype.unsupported",
            "TX81 vector arithmetic serves float16, bfloat16 and float32; "
            f"got {dtype}; integer elementwise runs through f32 and cannot be exact",
        )
    return dtype


def numel(shape: Sequence[int]) -> int:
    total = 1
    for extent in shape:
        total *= int(extent)
    return total


def broadcast_shape(*shapes: Sequence[int]) -> tuple[int, ...]:
    """The broadcast of *shapes*, right-aligned as torch computes it."""
    import itertools

    reversed_shapes = [reversed(tuple(shape)) for shape in shapes]
    result: list[int] = []
    for dims in itertools.zip_longest(*reversed_shapes, fillvalue=1):
        extent = 1
        for dim in dims:
            if dim != 1:
                if extent != 1 and dim != extent:
                    raise ValueError(f"shapes are not broadcastable: {shapes}")
                extent = dim
        result.append(extent)
    return tuple(reversed(result))


def require_divisible(extent: int, factor: int, op: str, what: str) -> None:
    if extent % factor:
        raise refuse(
            op,
            "shape.divisibility",
            f"{what} = {extent} is not a multiple of {factor}; TX81 kernels have no boundary predicate, so shapes must tile exactly",
        )


def divisors(extent: int, cap: int) -> list[int]:
    """Divisors of *extent* no larger than *cap*, descending, ``cap`` itself excluded."""
    return [value for value in range(min(cap, extent), 1, -1) if extent % value == 0]


@dataclasses.dataclass(frozen=True)
class RowPlan:
    """A 2-D ``[rows, inner]`` problem split into uniform blocks."""

    rows: int
    inner: int
    rows_per_block: int
    inner_per_block: int
    row_blocks: int
    col_blocks: int

    @property
    def grid(self) -> tuple[int, int]:
        return self.col_blocks, self.row_blocks

    def row_offset(self, block: int) -> int:
        return block * self.rows_per_block

    def col_offset(self, block: int) -> int:
        return block * self.inner_per_block


def row_plan(
    op: str,
    rows: int,
    inner: int,
    element_bytes: int,
    buffers: int,
    budget: int,
    max_rows: int = 64,
) -> RowPlan:
    """Pick uniform block extents for a static ``[rows, inner]`` problem.

    Whole rows are preferred; a row that does not fit is split into a divisor of ``inner``.
    ``rows`` is at least 2 (single rows are materialized by the caller) and the chosen block
    extents divide their axis exactly.
    """
    if inner < 2:
        raise refuse(op, "shape.unit_inner", "a one-column row plan needs the flat plan instead")
    for inner_per_block in [inner, *divisors(inner, inner // 2 if inner > 2 else 2)]:
        if inner_per_block < 2:
            continue
        per_row = inner_per_block * element_bytes * buffers
        if per_row <= 0 or budget // per_row < 1:
            continue
        limit = min(max_rows, budget // per_row, rows)
        for rows_per_block in [limit, *divisors(rows, limit)]:
            if rows_per_block < 1:
                continue
            if rows % rows_per_block == 0 and inner % inner_per_block == 0:
                return RowPlan(
                    rows=rows,
                    inner=inner,
                    rows_per_block=rows_per_block,
                    inner_per_block=inner_per_block,
                    row_blocks=rows // rows_per_block,
                    col_blocks=inner // inner_per_block,
                )
    raise refuse(
        op,
        "shape.spm",
        f"a {rows}x{inner} tile does not fit the per-block SPM budget with {buffers} buffers of {element_bytes} bytes per element",
    )


@dataclasses.dataclass(frozen=True)
class FlatPlan:
    total: int
    tile: int
    blocks: int

    @property
    def grid(self) -> tuple[int]:
        return (self.blocks,)


def flat_plan(
    op: str,
    total: int,
    element_bytes: int,
    buffers: int,
    budget: int,
    max_tile: int = 65536,
) -> FlatPlan:
    """Pick a 1-D tile of *total* elements with no tail."""
    for tile in [min(max_tile, total), *divisors(total, min(max_tile, total) - 1)]:
        if tile < 2 or total % tile:
            continue
        if tile * element_bytes * buffers <= budget:
            return FlatPlan(total=total, tile=tile, blocks=total // tile)
    raise refuse(
        op,
        "shape.spm",
        f"a flat {total}-element problem does not tile into the SPM budget with {buffers} buffers of {element_bytes} bytes per element",
    )


@dataclasses.dataclass(frozen=True)
class OutputSpec:
    """One output the kernel allocates unless the caller passed ``out=``."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    init: str = "empty"


_COMPILE_LOCK = threading.Lock()


def compile(func, device: torch.device, *, int8_round_nearest: bool = False):
    """Compile one static PrimFunc for TX81 under *device*.

    ``int8_round_nearest`` enables the backend's round-to-nearest-even f32 -> int8
    conversion while this kernel is compiled (the conversion instruction takes its
    rounding mode as an operand). The switch is process-wide in the TSM backend, so
    compiles are serialized while it is set; the disk cache key includes it.
    """
    import os

    import tilelang

    if os.environ.get("TILEOPS_TSM_DUMP_TIR") == "1":
        print(func.script(), flush=True)
    with _COMPILE_LOCK:
        previous = os.environ.get("TSM_INT8_ROUND_NEAREST")
        if int8_round_nearest:
            os.environ["TSM_INT8_ROUND_NEAREST"] = "1"
        try:
            with device_guard(device):
                return tilelang.compile(func, target=TARGET, execution_backend="txda")
        finally:
            if int8_round_nearest:
                if previous is None:
                    os.environ.pop("TSM_INT8_ROUND_NEAREST", None)
                else:
                    os.environ["TSM_INT8_ROUND_NEAREST"] = previous


class Kernel:
    """A compiled TX81 program, its static outputs, and the call-time buffer plumbing.

    ``pre`` maps each call input to the view the program declares (a reshape is a view);
    ``post`` maps the allocated output back to the op's declared shape.  ``tables`` are
    build-time constants appended to every launch.  ``inplace`` names the input the program
    writes and returns, for an op whose output aliases it.
    """

    __slots__ = (
        "fn",
        "outputs",
        "device",
        "pre",
        "out_pre",
        "post",
        "tables",
        "inplace",
        "op",
        "fill_none",
    )

    def __init__(
        self,
        fn: Callable,
        outputs: Sequence[OutputSpec],
        device: torch.device,
        *,
        op: str,
        pre: Sequence[Callable[[torch.Tensor], torch.Tensor]] | None = None,
        out_pre: Callable[[torch.Tensor], torch.Tensor] | None = None,
        post: Callable[[torch.Tensor], torch.Tensor] | None = None,
        tables: Sequence[torch.Tensor] = (),
        fill_none: Sequence[torch.Tensor | None] | None = None,
        inplace: int | None = None,
    ) -> None:
        self.fn = fn
        self.outputs = tuple(outputs)
        self.device = device
        self.pre = tuple(pre) if pre is not None else None
        self.out_pre = out_pre
        self.post = post
        self.tables = tuple(tables)
        self.fill_none = tuple(fill_none) if fill_none is not None else None
        self.inplace = inplace
        self.op = op

    def __call__(self, *inputs: torch.Tensor, **writes: torch.Tensor):
        if self.inplace is not None:
            target = inputs[self.inplace]
            if target is None or not target.is_contiguous():
                raise RuntimeError(
                    f"{self.op}: an in-place output needs a contiguous tensor; got a {None if target is None else 'non-contiguous'} one"
                )
            with device_guard(self.device):
                self.fn(*self._views(inputs), *self.tables)
            return target
        provided = writes.get("out")
        allocated = []
        copy_back = provided is not None and tuple(provided.shape) != tuple(self.outputs[0].shape)
        for position, spec in enumerate(self.outputs):
            if position == 0 and provided is not None and not copy_back:
                tensor = provided
            else:
                tensor = allocate(spec.shape, spec.dtype, self.device, spec.init)
            allocated.append(tensor)
        passed = [self.out_pre(t) if self.out_pre is not None else t for t in allocated]
        with device_guard(self.device):
            self.fn(*self._views(inputs), *passed, *self.tables)
        result = [self.post(t) if self.post is not None else t for t in allocated]
        if copy_back:
            provided.copy_(result[0].reshape(provided.shape))
            result[0] = provided
        return result[0] if len(result) == 1 else tuple(result)

    def _views(self, inputs: Iterable[torch.Tensor]) -> list[torch.Tensor]:
        values = list(inputs)
        for position, tensor in enumerate(values):
            if tensor is None:
                if self.fill_none is None or self.fill_none[position] is None:
                    raise RuntimeError(f"{self.op}: parameter {position} is absent and has no stand-in")
                values[position] = self.fill_none[position]
        if self.pre is None:
            return values
        return [transform(tensor) for transform, tensor in zip(self.pre, values, strict=True)]
