"""Reduction kernels: f32 accumulation, one compact store per block, chunked for wide axes."""

import dataclasses

import torch

import tilelang.language as T

from ..common import Kernel, OutputSpec, compile, numel, require_float, tl_dtype
from ..device import device_guard, facts_of
from ..errors import refuse

__all__ = ["BUILDERS"]

_NEG_INF = -3.4028234663852886e38
_POS_INF = 3.4028234663852886e38
_MAX_CHUNKS = 512
# The engine reduce reads its channel extent as an unsigned 16-bit field.
_MAX_REDUCE_EXTENT = 65535


def _rows(shape) -> int:
    return numel(shape[:-1]) if len(shape) > 1 else 1


def _normalize(dim, rank: int) -> list[int]:
    if dim is None:
        return list(range(rank))
    items = [dim] if isinstance(dim, int) else list(dim)
    axes = []
    for item in items:
        axis = int(item)
        if axis < 0:
            axis += rank
        if axis < 0 or axis >= rank:
            raise ValueError(f"dim {dim} is out of range for rank {rank}")
        axes.append(axis)
    return sorted(set(axes))


def _reduced_shape(shape, axes, keepdim: bool):
    if keepdim:
        return tuple(1 if index in axes else extent for index, extent in enumerate(shape))
    return tuple(extent for index, extent in enumerate(shape) if index not in axes)


@dataclasses.dataclass(frozen=True)
class Plan:
    rpb: int
    cpb: int
    row_blocks: int
    chunks: int


def _plan(op: str, device, work_rows: int, inner: int) -> Plan:
    """Largest whole-row tile that fits, else the largest chunk that keeps the loop short."""
    budget = facts_of(device).spm_budget
    candidates = [inner] + [value for value in range(min(inner, _MAX_REDUCE_EXTENT), 1, -1) if inner % value == 0]
    for cpb in candidates:
        if cpb < 2 or cpb > _MAX_REDUCE_EXTENT or inner // cpb > _MAX_CHUNKS:
            continue
        for rpb in range(min(64, work_rows), 0, -1):
            if work_rows % rpb == 0 and rpb * cpb * 16 <= budget:
                return Plan(rpb=rpb, cpb=cpb, row_blocks=work_rows // rpb, chunks=inner // cpb)
    raise refuse(op, "shape.spm", f"a {inner}-wide row cannot be reduced within the SPM budget")


def _reduce_op(kind: str):
    if kind in ("sum", "mean"):
        return "sum", 0.0
    if kind == "prod":
        return "mul", 1.0
    if kind == "amax":
        return "max", _NEG_INF
    if kind == "amin":
        return "min", _POS_INF
    raise ValueError(f"unknown reduction kind {kind}")


def _combine_expr(kind: str):
    if kind in ("sum", "mean"):
        return lambda acc, value: acc + value
    if kind == "prod":
        return lambda acc, value: acc * value
    if kind == "amax":
        return lambda acc, value: T.max(acc, value)
    return lambda acc, value: T.min(acc, value)


def _reduce_kernel(
    op: str,
    device,
    plan: Plan,
    rows: int,
    work_rows: int,
    kind: str,
    pre: str,
    scale: float,
    post: str,
    out_dtype: torch.dtype,
):
    rpb, cpb, blocks, chunks = plan.rpb, plan.cpb, plan.row_blocks, plan.chunks
    inner = cpb * chunks
    view = (work_rows, inner)
    dto = tl_dtype(out_dtype, op)
    red, init = _reduce_op(kind)
    combine = _combine_expr(kind)

    @T.prim_func
    def kernel(X: T.Tensor(view, "float32"), O: T.Tensor((work_rows,), dto)):
        with T.Kernel(blocks, threads=32) as b:
            a = T.alloc_shared((rpb, cpb), "float32")
            f = T.alloc_shared((rpb, cpb), "float32")
            acc = T.alloc_shared((rpb,), "float32")
            c = T.alloc_shared((rpb,), "float32")
            so = T.alloc_shared((rpb,), dto)
            T.fill(acc, init)
            for k in T.serial(chunks):
                T.copy(X[b * rpb, k * cpb], a)
                if pre == "abs":
                    for i, j in T.Parallel(rpb, cpb):
                        f[i, j] = T.abs(a[i, j])
                elif pre == "square":
                    for i, j in T.Parallel(rpb, cpb):
                        f[i, j] = a[i, j] * a[i, j]
                elif pre == "truth":
                    for i, j in T.Parallel(rpb, cpb):
                        f[i, j] = T.if_then_else(a[i, j] != 0.0, 1.0, 0.0)
                if pre == "none":
                    T.reduce(a, c, red, dim=1, clear=True)
                else:
                    T.reduce(f, c, red, dim=1, clear=True)
                for i in T.Parallel(rpb):
                    acc[i] = combine(acc[i], c[i])
            if post == "sqrt":
                for i in T.Parallel(rpb):
                    so[i] = T.cast(T.sqrt(acc[i] * scale), dto)
            else:
                for i in T.Parallel(rpb):
                    so[i] = T.cast(acc[i] * scale, dto)
            T.copy(so, O[b * rpb])

    fn = compile(kernel, device)
    return Kernel(
        fn,
        [OutputSpec((work_rows,), out_dtype)],
        device,
        op=op,
        pre=[lambda t: t.reshape(view)],
        post=lambda t: t[:rows],
    )


def _count_builder(*specs, **params):
    """Count nonzero entries: a 0/1 mask reduced per row, summed exactly on the host.

    One f32 row sum is exact up to 2^24, so a wider reduced span is padded to a
    chunk of at most that size and the per-chunk counts are added in int64.
    """

    op = "CountNonzeroFwdOp"
    (x,) = specs
    shape = tuple(x.shape)
    rank = len(shape)
    axes = _normalize(params.get("dim"), rank) if rank else []
    if not axes:
        raise refuse(op, "dim.empty", "an empty dim list has no count semantics here")
    device = x.device
    out_shape = _reduced_shape(shape, axes, False)
    non_axes = [index for index in range(rank) if index not in axes]
    rows = numel([shape[index] for index in non_axes]) if non_axes else 1
    inner = numel([shape[index] for index in axes])
    max_chunk = 1 << 24
    if inner < 2:
        # The reduce engine needs a two-wide row; the pad lane counts zero.
        pieces, chunk = 1, 2
    elif inner <= max_chunk:
        pieces, chunk = 1, inner
    else:
        pieces = (inner + max_chunk - 1) // max_chunk
        chunk = (inner + pieces - 1) // pieces
    padded = pieces * chunk
    plan = _plan(op, device, rows * pieces, padded)
    kernel = _reduce_kernel(
        op,
        device,
        plan,
        rows * pieces,
        rows * pieces,
        "sum",
        "truth",
        1.0,
        "none",
        torch.float32,
    )

    class _Callable:
        def __call__(self, tensor: torch.Tensor, **writes):
            if tensor.dtype in (torch.complex64, torch.complex128):
                # The device dialect has no complex operands: reduce the truth mask.
                source = (tensor != 0).to(torch.float32)
            else:
                # Casting keeps zero/nonzero for every integer and bool value.
                source = tensor.to(torch.float32)
            moved = source.permute(non_axes + axes).contiguous() if axes else source
            moved = moved.reshape(rows, inner)
            if padded != inner:
                pad = torch.zeros((rows, padded - inner), dtype=torch.float32, device=device)
                moved = torch.cat([moved, pad], dim=1)
            counts = kernel(moved.reshape(rows * pieces, chunk)).reshape(rows, pieces)
            result = counts.sum(dim=1).to(torch.int64).reshape(out_shape)
            provided = writes.get("out")
            if provided is not None:
                provided.copy_(result)
                return provided
            return result

    return _Callable()


def _chain(
    op: str,
    shape,
    axes: list[int],
    kind: str,
    pre: str,
    post: str,
    scale: float,
    out_dtype: torch.dtype,
    device,
    keepdim: bool,
):
    """Reduce the axes one at a time, each moved last on the host."""
    steps = []
    current = tuple(shape)
    ordered = sorted(axes, reverse=True)
    for position, axis in enumerate(ordered):
        moved = current[:axis] + current[axis + 1 :] + (current[axis],)
        rows, inner = _rows(moved), int(moved[-1])
        work_rows = rows
        plan = _plan(op, device, work_rows, inner)
        final = position == len(ordered) - 1
        kernel = _reduce_kernel(
            op,
            device,
            plan,
            rows,
            work_rows,
            kind,
            pre if position == 0 else "none",
            scale if final else 1.0,
            post if final else "none",
            out_dtype if final else torch.float32,
        )
        steps.append((kernel, axis, len(current), moved[:-1]))
        current = tuple(extent for index, extent in enumerate(current) if index != axis)

    def run(tensor: torch.Tensor, **writes):
        current_tensor = tensor
        for kernel, axis, rank, out_shape in steps:
            moved = current_tensor.movedim(axis, -1).contiguous() if axis != rank - 1 else current_tensor
            current_tensor = kernel(moved, **writes).reshape(out_shape)
        if keepdim:
            current_tensor = current_tensor.reshape(_reduced_shape(shape, axes, True))
        return current_tensor

    return run


def _flat_tile(op: str, total: int) -> int:
    for tile in range(min(256, total), 1, -1):
        if total % tile == 0:
            return tile
    if total == 1:
        return 1
    raise refuse(op, "shape.tail", f"{total} elements do not tile into a flat combine kernel")


def _flat_combine(op, device, shape, out_dtype, kind, count, correction, want_mean):
    """var = (sumsq - count*mean^2) / (count - correction); std is its square root."""
    dtype = tl_dtype(out_dtype, op)
    total = numel(shape)
    tile = _flat_tile(op, total)
    blocks = total // tile
    inv_count = 1.0 / count if count else 0.0
    denominator = count - correction
    if denominator <= 0:
        raise refuse(
            op,
            "shape.correction",
            f"correction {correction} leaves no degrees of freedom for {count} elements",
        )
    inv_denominator = 1.0 / denominator

    if total == 1:

        @T.prim_func
        def kernel(
            SUM: T.Tensor((1,), "float32"),
            SUMSQ: T.Tensor((1,), "float32"),
            O: T.Tensor((1,), dtype),
            M: T.Tensor((1,), dtype),
        ):
            with T.Kernel(1, threads=32):
                s = T.alloc_shared((1,), "float32")
                q = T.alloc_shared((1,), "float32")
                o = T.alloc_shared((1,), dtype)
                m = T.alloc_shared((1,), dtype)
                T.copy(SUM, s)
                T.copy(SUMSQ, q)
                value = T.max(
                    (q[0] - count * (s[0] * inv_count) * (s[0] * inv_count)) * inv_denominator,
                    0.0,
                )
                if kind == "std":
                    o[0] = T.cast(T.sqrt(value), dtype)
                else:
                    o[0] = T.cast(value, dtype)
                m[0] = T.cast(s[0] * inv_count, dtype)
                T.copy(o, O)
                T.copy(m, M)

        return compile(kernel, device)

    @T.prim_func
    def kernel(
        SUM: T.Tensor((total,), "float32"),
        SUMSQ: T.Tensor((total,), "float32"),
        O: T.Tensor((total,), dtype),
        M: T.Tensor((total,), dtype),
    ):
        with T.Kernel(blocks, threads=32) as b:
            s = T.alloc_shared((tile,), "float32")
            q = T.alloc_shared((tile,), "float32")
            o = T.alloc_shared((tile,), dtype)
            m = T.alloc_shared((tile,), dtype)
            T.copy(SUM[b * tile], s)
            T.copy(SUMSQ[b * tile], q)
            if kind == "std":
                for j in T.Parallel(tile):
                    o[j] = T.cast(
                        T.sqrt(
                            T.max(
                                (q[j] - count * (s[j] * inv_count) * (s[j] * inv_count)) * inv_denominator,
                                0.0,
                            )
                        ),
                        dtype,
                    )
            else:
                for j in T.Parallel(tile):
                    o[j] = T.cast(
                        T.max(
                            (q[j] - count * (s[j] * inv_count) * (s[j] * inv_count)) * inv_denominator,
                            0.0,
                        ),
                        dtype,
                    )
            if want_mean:
                for j in T.Parallel(tile):
                    m[j] = T.cast(s[j] * inv_count, dtype)
                T.copy(m, M[b * tile])
            T.copy(o, O[b * tile])

    return compile(kernel, device)


def _var_builder(op: str, kind: str):
    def build(*specs, **params):
        (x,) = specs
        require_float(x.dtype, op)
        shape = tuple(x.shape)
        axes = _normalize(params.get("dim"), len(shape))
        if not axes:
            raise refuse(op, "dim.empty", "a reduction needs at least one axis")
        correction = params.get("correction")
        correction = 1.0 if correction is None else float(correction)
        keepdim = bool(params.get("keepdim", False))
        out_dtype = x.dtype
        device = x.device
        count = numel([shape[axis] for axis in axes])
        reduced = _reduced_shape(shape, axes, keepdim=False)
        total_run = _chain(op, shape, axes, "sum", "none", "none", 1.0, torch.float32, device, False)
        sq_run = _chain(op, shape, axes, "sum", "square", "none", 1.0, torch.float32, device, False)
        combine = _flat_combine(op, device, reduced, out_dtype, kind, count, correction, kind == "var_mean")

        class _Callable:
            def __call__(self, tensor: torch.Tensor, **writes):
                del writes
                host = tensor.float() if tensor.dtype != torch.float32 else tensor
                with device_guard(device):
                    total = total_run(host).reshape(-1)
                    sumsq = sq_run(host).reshape(-1)
                    out = torch.empty((numel(reduced),), dtype=out_dtype, device=device)
                    mean = torch.empty((numel(reduced),), dtype=out_dtype, device=device)
                    combine(total, sumsq, out, mean)
                if kind == "var_mean":
                    if keepdim:
                        return (
                            out.reshape(_reduced_shape(shape, axes, True)),
                            mean.reshape(_reduced_shape(shape, axes, True)),
                        )
                    return out.reshape(reduced), mean.reshape(reduced)
                if keepdim:
                    out = out.reshape(_reduced_shape(shape, axes, True))
                return out.reshape(reduced)

        return _Callable()

    return build


def _mean_builder(op: str):
    def build(*specs, **params):
        (x,) = specs
        require_float(x.dtype, op)
        shape = tuple(x.shape)
        axes = _normalize(params.get("dim"), len(shape))
        if not axes:
            raise refuse(op, "dim.empty", "a reduction needs at least one axis")
        keepdim = bool(params.get("keepdim", False))
        out_dtype = params.get("dtype") or x.dtype
        require_float(out_dtype, op)
        device = x.device
        count = numel([shape[axis] for axis in axes])
        run = _chain(op, shape, axes, "sum", "none", "none", 1.0 / count, out_dtype, device, keepdim)

        class _Callable:
            def __call__(self, tensor: torch.Tensor, **writes):
                host = tensor.float() if tensor.dtype != torch.float32 else tensor
                with device_guard(device):
                    return run(host, **writes)

        return _Callable()

    return build


def _reduce_builder(op: str, kind: str):
    def build(*specs, **params):
        (x,) = specs
        require_float(x.dtype, op)
        shape = tuple(x.shape)
        axes = _normalize(params.get("dim"), len(shape))
        if not axes:
            raise refuse(op, "dim.empty", "a reduction needs at least one axis")
        keepdim = bool(params.get("keepdim", False))
        out_dtype = x.dtype if kind in ("amax", "amin") else (params.get("dtype") or x.dtype)
        require_float(out_dtype, op)
        device = x.device
        run = _chain(op, shape, axes, kind, "none", "none", 1.0, out_dtype, device, keepdim)

        class _Callable:
            def __call__(self, tensor: torch.Tensor, **writes):
                host = tensor.float() if tensor.dtype != torch.float32 else tensor
                with device_guard(device):
                    return run(host, **writes)

        return _Callable()

    return build


def _norm_builder(op: str = "VectorNormFwdOp"):
    def build(*specs, **params):
        (x,) = specs
        require_float(x.dtype, op)
        shape = tuple(x.shape)
        axes = _normalize(params.get("dim"), len(shape))
        if not axes:
            raise refuse(op, "dim.empty", "a reduction needs at least one axis")
        order = params.get("ord", 2)
        out_dtype = params.get("dtype") or x.dtype
        require_float(out_dtype, op)
        keepdim = bool(params.get("keepdim", False))
        device = x.device
        if order == 1:
            run = _chain(op, shape, axes, "sum", "abs", "none", 1.0, out_dtype, device, keepdim)
        elif order == 2:
            run = _chain(op, shape, axes, "sum", "square", "sqrt", 1.0, out_dtype, device, keepdim)
        elif order == float("inf"):
            run = _chain(op, shape, axes, "amax", "abs", "none", 1.0, out_dtype, device, keepdim)
        else:
            raise refuse(op, "param.ord", f"ord {order} is not 1, 2 or inf")

        class _Callable:
            def __call__(self, tensor: torch.Tensor, **writes):
                host = tensor.float() if tensor.dtype != torch.float32 else tensor
                with device_guard(device):
                    return run(host, **writes)

        return _Callable()

    return build


def _cumsum_kernel(op, device, plan: Plan, rows: int, work_rows: int, out_dtype: torch.dtype):
    rpb, inner, blocks, chunks = plan.rpb, plan.cpb, plan.row_blocks, plan.chunks
    if chunks != 1:
        raise refuse(op, "shape.spm", "a cumulative scan needs the whole axis in one SPM tile")
    view = (work_rows, inner)
    dto = tl_dtype(out_dtype, op)

    @T.prim_func
    def kernel(X: T.Tensor(view, "float32"), O: T.Tensor(view, dto)):
        with T.Kernel(blocks, threads=32) as b:
            a = T.alloc_shared((rpb, inner), "float32")
            o = T.alloc_shared((rpb, inner), dto)
            T.copy(X[b * rpb, 0], a)
            T.cumsum(a, dim=1)
            for i, j in T.Parallel(rpb, inner):
                o[i, j] = T.cast(a[i, j], dto)
            T.copy(o, O[b * rpb, 0])

    fn = compile(kernel, device)
    return Kernel(
        fn,
        [OutputSpec((work_rows, inner), out_dtype)],
        device,
        op=op,
        pre=[lambda t: t.reshape(view)],
        post=lambda t: t[:rows],
    )


def _cumsum_builder(op: str = "CumsumFwdOp"):
    def build(*specs, **params):
        (x,) = specs
        require_float(x.dtype, op)
        shape = tuple(x.shape)
        rank = len(shape)
        if rank == 0:
            raise refuse(op, "shape.scalar", "cumsum needs at least one axis")
        axis = int(params["dim"])
        if axis < 0:
            axis += rank
        if axis < 0 or axis >= rank:
            raise ValueError(f"dim {params['dim']} is out of range for rank {rank}")
        out_dtype = params.get("dtype") or x.dtype
        require_float(out_dtype, op)
        device = x.device
        moved_shape = shape[:axis] + shape[axis + 1 :] + (shape[axis],)
        rows, inner = _rows(moved_shape), int(moved_shape[-1])
        work_rows = rows
        plan = _plan(op, device, work_rows, inner)
        kernel = _cumsum_kernel(op, device, plan, rows, work_rows, out_dtype)

        class _Callable:
            def __call__(self, tensor: torch.Tensor, **writes):
                host = tensor.float() if tensor.dtype != torch.float32 else tensor
                moved = host.movedim(axis, -1).contiguous() if axis != rank - 1 else host
                with device_guard(device):
                    out = kernel(moved, **writes).reshape(moved_shape)
                return out.movedim(-1, axis).contiguous() if axis != rank - 1 else out

        return _Callable()

    return build


BUILDERS = {
    "CountNonzeroFwdOp": _count_builder,
    "SumFwdOp": _reduce_builder("SumFwdOp", "sum"),
    "MeanFwdOp": _mean_builder("MeanFwdOp"),
    "AmaxFwdOp": _reduce_builder("AmaxFwdOp", "amax"),
    "AminFwdOp": _reduce_builder("AminFwdOp", "amin"),
    "ProdFwdOp": _reduce_builder("ProdFwdOp", "prod"),
    "VarFwdOp": _var_builder("VarFwdOp", "var"),
    "StdFwdOp": _var_builder("StdFwdOp", "std"),
    "VarMeanFwdOp": _var_builder("VarMeanFwdOp", "var_mean"),
    "VectorNormFwdOp": _norm_builder(),
    "CumsumFwdOp": _cumsum_builder(),
}
