"""Softmax-family kernels: one pass per row when it fits SPM, three streaming passes otherwise.

Every kernel reads f32 (the caller widens the input, as the reference does) and writes the
op's output dtype.  A row of one is run as two identical rows and sliced back, because a
unit-extent ``T.Parallel`` is not representable.
"""

import dataclasses

import torch

import tilelang.language as T

from ..common import Kernel, OutputSpec, compile, numel, require_float, tl_dtype
from ..device import allocate, device_guard, facts_of
from ..errors import refuse

__all__ = ["BUILDERS"]

_NEG_INF = -3.4028234663852886e38
_MAX_CHUNKS = 512
# The engine reduce reads its channel extent as an unsigned 16-bit field.
_MAX_REDUCE_EXTENT = 65535


def _rows(shape) -> int:
    return numel(shape[:-1]) if len(shape) > 1 else 1


def _axis(dim, rank: int) -> int:
    if dim is None:
        return 0 if rank in (0, 1, 3) else 1
    axis = int(dim)
    if axis < 0:
        axis += rank
    if axis < 0 or axis >= rank:
        raise ValueError(f"dim {dim} is out of range for rank {rank}")
    return axis


def _axes(dim, rank: int) -> list[int]:
    items = [dim] if isinstance(dim, int) else list(dim)
    return sorted({_axis(item, rank) for item in items})


def _reduced_shape(shape, axes: list[int], keepdim: bool) -> tuple[int, ...]:
    if keepdim:
        return tuple(1 if index in axes else extent for index, extent in enumerate(shape))
    return tuple(extent for index, extent in enumerate(shape) if index not in axes)


@dataclasses.dataclass(frozen=True)
class Plan:
    rpb: int
    cpb: int
    row_blocks: int
    chunks: int


def _single_plan(device, work_rows: int, inner: int) -> Plan | None:
    if inner > _MAX_REDUCE_EXTENT:
        return None
    budget = facts_of(device).spm_budget
    per_row = inner * 16
    for rpb in range(min(64, work_rows), 0, -1):
        if work_rows % rpb == 0 and rpb * per_row <= budget:
            return Plan(rpb=rpb, cpb=inner, row_blocks=work_rows // rpb, chunks=1)
    return None


def _stream_plan(op: str, device, work_rows: int, inner: int) -> Plan:
    budget = facts_of(device).spm_budget
    for cpb in (value for value in range(min(inner, 16384), 1, -1) if inner % value == 0):
        if inner // cpb > _MAX_CHUNKS:
            continue
        for rpb in range(min(64, work_rows), 0, -1):
            if work_rows % rpb == 0 and rpb * cpb * 16 <= budget:
                return Plan(rpb=rpb, cpb=cpb, row_blocks=work_rows // rpb, chunks=inner // cpb)
    raise refuse(
        op,
        "shape.spm",
        f"a {inner}-wide row cannot be streamed within the SPM budget",
    )


def _single(op, device, out_dtype: torch.dtype, plan: Plan, kind: str, rows: int, work_rows: int):
    rpb, inner, blocks = plan.rpb, plan.cpb, plan.row_blocks
    view = (work_rows, inner)
    dto = tl_dtype(out_dtype, op)

    if kind == "logsumexp":

        @T.prim_func
        def kernel(X: T.Tensor(view, "float32"), O: T.Tensor((work_rows,), dto)):
            with T.Kernel(blocks, threads=32) as b:
                a = T.alloc_shared((rpb, inner), "float32")
                e = T.alloc_shared((rpb, inner), "float32")
                m = T.alloc_shared((rpb,), "float32")
                s = T.alloc_shared((rpb,), "float32")
                so = T.alloc_shared((rpb,), dto)
                T.copy(X[b * rpb, 0], a)
                T.reduce_max(a, m, dim=1, clear=True)
                for i, j in T.Parallel(rpb, inner):
                    e[i, j] = T.exp(a[i, j] - m[i])
                T.reduce_sum(e, s, dim=1, clear=True)
                for i in T.Parallel(rpb):
                    so[i] = T.cast(m[i] + T.log(s[i]), dto)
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

    @T.prim_func
    def kernel(X: T.Tensor(view, "float32"), O: T.Tensor(view, dto)):
        with T.Kernel(blocks, threads=32) as b:
            a = T.alloc_shared((rpb, inner), "float32")
            e = T.alloc_shared((rpb, inner), "float32")
            m = T.alloc_shared((rpb,), "float32")
            s = T.alloc_shared((rpb,), "float32")
            o = T.alloc_shared((rpb, inner), dto)
            T.copy(X[b * rpb, 0], a)
            T.reduce_max(a, m, dim=1, clear=True)
            for i, j in T.Parallel(rpb, inner):
                e[i, j] = T.exp(a[i, j] - m[i])
            T.reduce_sum(e, s, dim=1, clear=True)
            if kind == "softmax":
                for i, j in T.Parallel(rpb, inner):
                    o[i, j] = T.cast(e[i, j] * (1.0 / s[i]), dto)
            else:
                for i, j in T.Parallel(rpb, inner):
                    o[i, j] = T.cast(a[i, j] - m[i] - T.log(s[i]), dto)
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


def _stream(op, device, out_dtype: torch.dtype, plan: Plan, kind: str, rows: int, work_rows: int):
    rpb, cpb, blocks, chunks = plan.rpb, plan.cpb, plan.row_blocks, plan.chunks
    inner = cpb * chunks
    view = (work_rows, inner)
    dto = tl_dtype(out_dtype, op)

    @T.prim_func
    def stage_max(X: T.Tensor(view, "float32"), M: T.Tensor((work_rows,), "float32")):
        with T.Kernel(blocks, threads=32) as b:
            a = T.alloc_shared((rpb, cpb), "float32")
            m = T.alloc_shared((rpb,), "float32")
            c = T.alloc_shared((rpb,), "float32")
            T.fill(m, _NEG_INF)
            for k in T.serial(chunks):
                T.copy(X[b * rpb, k * cpb], a)
                T.reduce_max(a, c, dim=1, clear=True)
                for i in T.Parallel(rpb):
                    m[i] = T.max(m[i], c[i])
            T.copy(m, M[b * rpb])

    @T.prim_func
    def stage_sum(
        X: T.Tensor(view, "float32"),
        M: T.Tensor((work_rows,), "float32"),
        S: T.Tensor((work_rows,), "float32"),
    ):
        with T.Kernel(blocks, threads=32) as b:
            a = T.alloc_shared((rpb, cpb), "float32")
            e = T.alloc_shared((rpb, cpb), "float32")
            ms = T.alloc_shared((rpb,), "float32")
            s = T.alloc_shared((rpb,), "float32")
            c = T.alloc_shared((rpb,), "float32")
            T.copy(M[b * rpb], ms)
            T.fill(s, 0.0)
            for k in T.serial(chunks):
                T.copy(X[b * rpb, k * cpb], a)
                for i, j in T.Parallel(rpb, cpb):
                    e[i, j] = T.exp(a[i, j] - ms[i])
                T.reduce_sum(e, c, dim=1, clear=True)
                for i in T.Parallel(rpb):
                    s[i] = s[i] + c[i]
            T.copy(s, S[b * rpb])

    stages = []
    with device_guard(device):
        stages.append(compile(stage_max, device))
        stages.append(compile(stage_sum, device))

    if kind == "logsumexp":

        @T.prim_func
        def stage_final(
            M: T.Tensor((work_rows,), "float32"),
            S: T.Tensor((work_rows,), "float32"),
            O: T.Tensor((work_rows,), dto),
        ):
            with T.Kernel(blocks, threads=32) as b:
                ms = T.alloc_shared((rpb,), "float32")
                ss = T.alloc_shared((rpb,), "float32")
                o = T.alloc_shared((rpb,), dto)
                T.copy(M[b * rpb], ms)
                T.copy(S[b * rpb], ss)
                for i in T.Parallel(rpb):
                    o[i] = T.cast(ms[i] + T.log(ss[i]), dto)
                T.copy(o, O[b * rpb])

        with device_guard(device):
            stages.append(compile(stage_final, device))
        return _Pipeline(stages, device, rows, work_rows, view, out_dtype, kind)

    @T.prim_func
    def stage_apply(
        X: T.Tensor(view, "float32"),
        M: T.Tensor((work_rows,), "float32"),
        S: T.Tensor((work_rows,), "float32"),
        O: T.Tensor(view, dto),
    ):
        with T.Kernel(chunks, blocks, threads=32) as (bx, by):
            a = T.alloc_shared((rpb, cpb), "float32")
            ms = T.alloc_shared((rpb,), "float32")
            ss = T.alloc_shared((rpb,), "float32")
            o = T.alloc_shared((rpb, cpb), dto)
            T.copy(X[by * rpb, bx * cpb], a)
            T.copy(M[by * rpb], ms)
            T.copy(S[by * rpb], ss)
            if kind == "softmax":
                for i, j in T.Parallel(rpb, cpb):
                    o[i, j] = T.cast(T.exp(a[i, j] - ms[i]) * (1.0 / ss[i]), dto)
            else:
                for i, j in T.Parallel(rpb, cpb):
                    o[i, j] = T.cast(a[i, j] - ms[i] - T.log(ss[i]), dto)
            T.copy(o, O[by * rpb, bx * cpb])

    with device_guard(device):
        stages.append(compile(stage_apply, device))
    return _Pipeline(stages, device, rows, work_rows, view, out_dtype, kind)


class _Pipeline:
    """Streaming passes over column chunks; the padded row is sliced away at the end."""

    def __init__(self, stages, device, rows, work_rows, view, out_dtype, kind):
        self.stages = stages
        self.device = device
        self.rows = rows
        self.work_rows = work_rows
        self.view = view
        self.out_dtype = out_dtype
        self.kind = kind

    def __call__(self, x: torch.Tensor, **writes):
        m = allocate((self.work_rows,), torch.float32, self.device, "empty")
        s = allocate((self.work_rows,), torch.float32, self.device, "empty")
        xv = x.reshape(self.view)
        with device_guard(self.device):
            self.stages[0](xv, m)
            self.stages[1](xv, m, s)
            if self.kind == "logsumexp":
                out = torch.empty((self.work_rows,), dtype=self.out_dtype, device=self.device)
                self.stages[2](m, s, out)
                return out[: self.rows]
        provided = writes.get("out")
        out = provided if provided is not None else torch.empty(self.view, dtype=self.out_dtype, device=self.device)
        with device_guard(self.device):
            self.stages[2](xv, m, s, out.reshape(self.view))
        return out[: self.rows]


class _Step:
    """One axis reduction: move the axis last, run the kernel, move it back."""

    def __init__(self, kernel, axis: int, rank: int, restore: bool, moved_shape, out_shape):
        self.kernel = kernel
        self.axis = axis
        self.rank = rank
        self.restore = restore
        self.moved_shape = moved_shape
        self.out_shape = out_shape

    def __call__(self, tensor: torch.Tensor, **writes):
        moved = tensor.movedim(self.axis, -1).contiguous() if self.axis != self.rank - 1 else tensor
        out = self.kernel(moved, **writes)
        out = out.reshape(self.out_shape)
        if self.restore and self.axis != self.rank - 1:
            out = out.movedim(-1, self.axis).contiguous()
        return out


def _chain(op: str, shape, axes: list[int], out_dtype: torch.dtype, kind: str, device, keepdim: bool):
    steps: list[_Step] = []
    compute_dtype = torch.float32 if kind == "logsumexp" else out_dtype
    current = tuple(shape)
    for axis in sorted(axes, reverse=True):
        moved = current[:axis] + current[axis + 1 :] + (current[axis],)
        rows, inner = _rows(moved), int(moved[-1])
        work_rows = rows
        plan = _single_plan(device, work_rows, inner)
        if plan is not None:
            kernel = _single(op, device, compute_dtype, plan, kind, rows, work_rows)
        else:
            plan = _stream_plan(op, device, work_rows, inner)
            kernel = _stream(op, device, compute_dtype, plan, kind, rows, work_rows)
        steps.append(
            _Step(
                kernel,
                axis,
                len(current),
                restore=kind != "logsumexp",
                moved_shape=moved,
                out_shape=moved[:-1] if kind == "logsumexp" else moved,
            )
        )
        if kind == "logsumexp":
            current = _reduced_shape(current, [axis], keepdim=False)

    def run(tensor: torch.Tensor, **writes):
        current_tensor = tensor
        for step in steps:
            current_tensor = step(current_tensor, **writes)
        if kind == "logsumexp":
            if keepdim:
                current_tensor = current_tensor.reshape(_reduced_shape(shape, axes, True))
            if current_tensor.dtype != out_dtype:
                current_tensor = current_tensor.to(out_dtype)
        else:
            current_tensor = current_tensor.reshape(shape)
        return current_tensor

    return run


def _builder(kind: str, op: str):
    def build(*specs, **params):
        (x,) = specs
        require_float(x.dtype, op)
        shape = tuple(x.shape)
        rank = len(shape)
        if rank == 0:
            raise refuse(op, "shape.scalar", "a rank-0 tensor has no axis to normalize")
        axes = _axes(params.get("dim"), rank)
        if kind != "logsumexp" and len(axes) != 1:
            raise refuse(op, "dim.multi", "softmax normalizes over one axis")
        out_dtype = x.dtype if kind == "logsumexp" else (params.get("dtype") or x.dtype)
        require_float(out_dtype, op)
        keepdim = bool(params.get("keepdim", False))
        device = x.device
        run = _chain(op, shape, axes, out_dtype, kind, device, keepdim)

        class _Callable:
            def __call__(self, tensor: torch.Tensor, **writes):
                host = tensor.float() if tensor.dtype != torch.float32 else tensor
                with device_guard(device):
                    return run(host, **writes)

        return _Callable()

    return build


BUILDERS = {
    "SoftmaxFwdOp": _builder("softmax", "SoftmaxFwdOp"),
    "LogSoftmaxFwdOp": _builder("log_softmax", "LogSoftmaxFwdOp"),
    "LogSumExpFwdOp": _builder("logsumexp", "LogSumExpFwdOp"),
}
