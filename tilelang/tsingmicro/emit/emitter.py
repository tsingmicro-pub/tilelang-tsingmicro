# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Emit the ``xta`` MLIR dialect from a TileLang TIRX ``PrimFunc``.

This is the T1 emitter. It supports the operation subset that the TX81
instruction layer already consumes:

- kernel buffer and scalar parameters;
- ``T.alloc_shared``, ``T.alloc_global``, and ``T.alloc_local`` buffers;
- ``T.copy`` and ``T.fill`` on whole buffers;
- ``T.sync_threads``;
- ``T.Kernel`` block indices.

Loops, branches, partial buffer regions, and dynamic shapes are rejected with
an explicit error. They are added in later milestones.
"""

from __future__ import annotations

import os
from typing import Any

from tvm import tirx

from . import TileBuilder

__all__ = ["EmitError", "XtaEmitter", "emit_prim_func"]

_DTYPE_NAMES = {
    "float16": "f16",
    "bfloat16": "bf16",
    "float32": "f32",
    "int8": "i8",
    "int32": "i32",
}

_MEMORY_SPACES = {
    "global": "global",
    "shared": "shared",
    "shared.dyn": "shared",
    "local": "local",
    # TX81 tile compute reads and writes SPM; fragment buffers are
    # SPM-backed shadows of the reduce inputs and outputs.
    "local.fragment": "shared",
}

_REDUCE_KINDS = frozenset({"sum", "avg", "max", "min", "mul"})

# The non-innermost reduce engine treats the trailing axes as its channel
# dimension and only accepts an extent that is exactly one of these tiers; any
# other extent is rounded up (capped at 64) and silently reads the wrong
# stride. reduce_mul is a CRT software loop and is exempt.
_REDUCE_CHANNEL_TIERS = frozenset({4, 8, 16, 32, 64})

# Neutral values used to pad a non-tier trailing extent for the engine reduce
# (K73). They are only observable in the padded lanes, which are cropped away.
_REDUCE_FILL = {"sum": 0.0, "avg": 0.0, "mul": 1.0, "max": float("-inf"), "min": float("inf")}
# The engine reads a reduce's channel extent rounded up to its own alignment
# tier, so a buffer whose channel extent is not already aligned is read with
# the wrong stride (K72/K81). The alignment mirrors get_chip_aligned_ck for a
# non-int8 format: 4/8/16/32/64 tiers inside a 64-wide block.
_ENGINE_CHANNEL_BLOCK = 64


def _engine_channel_align(extent: int) -> int:
    """Return the channel extent the TX81 reduce engine actually reads."""

    if extent <= 0:
        return 0
    if extent <= _ENGINE_CHANNEL_BLOCK:
        for tier in sorted(_REDUCE_CHANNEL_TIERS):
            if tier >= extent:
                return tier
        return _ENGINE_CHANNEL_BLOCK
    remainder = extent % _ENGINE_CHANNEL_BLOCK
    aligned = (extent // _ENGINE_CHANNEL_BLOCK) * _ENGINE_CHANNEL_BLOCK
    if remainder:
        aligned += _engine_channel_align(remainder)
    return aligned


# GEMM inputs f16/bf16 or f32 with an f32 accumulator, or int8 with an int32
# accumulator. f32 inputs run in the engine's TF32 mode (19-bit effective
# precision). The engine takes its two operands in SPM and writes the
# accumulator in SPM as well.
_GEMM_INPUT_DTYPES = frozenset({"float16", "bfloat16", "float32", "int8"})
_GEMM_ACCUM_DTYPES = {
    "int8": "int32",
    "float16": "float32",
    "bfloat16": "float32",
    "float32": "float32",
}

_ATOMIC_OPS = {
    "tl.tileop.atomicadd": "add",
    "tl.tileop.atomicmin": "min",
    "tl.tileop.atomicmax": "max",
    "tl.tileop.atomicmul": "mul",
}

# Element-level atomics use the thread-level intrinsics and are only valid
# inside T.Parallel, where the loop nest gives the destination tile its shape.
_ELEMENT_ATOMIC_OPS = {
    "tl.atomic_add_elem_op": "add",
    "tl.atomic_min_elem_op": "min",
    "tl.atomic_max_elem_op": "max",
}

_BLOCK_AXIS = {
    "blockIdx.x": 0,
    "blockIdx.y": 1,
    "blockIdx.z": 2,
}

_LAYOUT = "row_major"
# A staging buffer that feeds a GEMM operand can be written straight into the
# engine's channel-blocked layout, so the GEMM needs no channel norm (K84).
_BLOCKED_LAYOUT = "channel_blocked"
# The SPM bank word is 2048 bit (256 B): one SPM port issues one address per
# cycle and transfers one 2048-bit word, so every buffer consumed by the NE
# (GEMM operands and their channel-norm scratch) must start on a bank-word
# boundary. Aligning every allocation to 256 B costs less than 256 B per
# buffer and guarantees no shape can silently read a misaligned operand. See
# docs/compiler_internals/tsm_mlir_tx81_gemm_constraints.md section 3.1.
_ALIGNMENT = 256
# MLIR's ShapedType::kDynamic: an extent the kernel does not read. The memref
# type is what the device sees; the launch grid is resolved by the JIT adapter.
_DYNAMIC_EXTENT = -9223372036854775808

_ELEMENTWISE_OPS = {
    tirx.Add: "add",
    tirx.Sub: "sub",
    tirx.Mul: "mul",
    tirx.Div: "div",
    tirx.Max: "max",
    tirx.Min: "min",
}

# Comparisons produce a numeric f32 mask (1.0 true, 0.0 false). The store path
# narrows or requantizes it; a select is composed from the mask in the kernel
# expression (see docs/compiler_internals/tsm_mlir_tx81_if_select.md).
_COMPARE_OPS = {
    tirx.EQ: "eq",
    tirx.NE: "ne",
    tirx.LT: "lt",
    tirx.LE: "le",
    tirx.GT: "gt",
    tirx.GE: "ge",
}

# A relation instruction takes the buffer as its first operand. Swapping the
# operands of a comparison therefore inverts the predicate.
_COMPARE_SWAP = {"eq": "eq", "ne": "ne", "lt": "gt", "gt": "lt", "le": "ge", "ge": "le"}

# Rounding kinds convert through an int32 scratch, so they always run in f32
# and the store narrows the result.
_CONVERT_UNARY = frozenset({"floor", "ceil", "trunc", "round"})

# The standard TileLang lowering legalizes rsqrt to 1 / sqrt(x) and lowers
# float32 sqrt to a pure extern call; f16/bf16 keep the TIRX intrinsic.
_UNARY_CALLS = {
    "tirx.fabs": "abs",
    "tirx.abs": "abs",
    "tirx.sqrt": "sqrt",
    "tirx.rsqrt": "rsqrt",
    "tirx.exp": "exp",
    "tirx.exp2": "exp2",
    "tirx.log": "ln",
    "tirx.log2": "log2",
    "tirx.tanh": "tanh",
    "tirx.sin": "sin",
    "tirx.cos": "cos",
    "tirx.erf": "erf",
    "tirx.floor": "floor",
    "tirx.ceil": "ceil",
    "tirx.trunc": "trunc",
    "tirx.nearbyint": "round",
    "floorf": "floor",
    "ceilf": "ceil",
    "truncf": "trunc",
    "nearbyintf": "round",
    "roundevenf": "round",
    "fabsf": "abs",
    "fabs": "abs",
    "sqrtf": "sqrt",
    "sqrt": "sqrt",
    "rsqrtf": "rsqrt",
    "rsqrt": "rsqrt",
    "expf": "exp",
    "exp2f": "exp2",
    "logf": "ln",
    "log2f": "log2",
    "tanhf": "tanh",
    "sinf": "sin",
    "sin": "sin",
    "cosf": "cos",
    "cos": "cos",
    "erff": "erf",
    "erf": "erf",
    "tirx.neg": "neg",
    "negf": "neg",
    "tirx.recip": "recip",
    "recipf": "recip",
}
_SQRT_CALLS = ("tirx.sqrt", "sqrtf", "sqrt")
# Serial loops are unrolled by the emitter; keep the expansion bounded.
_MAX_UNROLL = 1024
# Operand kinds that are not full-shape and carry (kind, handle, axes, shape).
_BROADCAST_KINDS = frozenset({"inner", "outer", "general", "axes"})
# The vector instructions always take the full-shape buffer on the left, so an
# operation is only freely reorderable when it is commutative.
_COMMUTATIVE_OPS = frozenset({"add", "mul", "max", "min"})
# Relative cost of expanding one broadcast operand to full shape: an inner
# expansion emits contiguous VV runs, an outer expansion adds an SPM
# invalidation plus one CPU scalar load per leading element, and the general /
# axes forms chain several expansions.
_BROADCAST_EXPAND_COST = {"inner": 0, "outer": 1, "general": 2, "axes": 3}
# TVM legalizes tirx.sigmoid before the backend pipeline; the emitter also
# accepts the intrinsic directly and always expands it (K76).
_SIGMOID_CALLS = ("tirx.sigmoid", "sigmoidf", "sigmoid")


class EmitError(RuntimeError):
    """Raised when the TIRX input is outside the T1 emitter subset."""


def _env_prepacked_params() -> list[int]:
    raw = os.environ.get("TSM_PREPACKED_PARAMS")
    if raw in (None, ""):
        raw = os.environ.get("TSM_PREPACKED_B")
    if raw in (None, "", "-1"):
        return []
    return [int(part) for part in raw.split(",") if part.strip()]


def _add_leading_unit_axes(region: dict[str, Any], target: list[int]) -> dict[str, Any]:
    """*region* with leading unit extents added until it matches *target*'s rank.

    A leading unit axis is packed, so its stride is the product of the extents it
    precedes. The region's own start offset is unaffected, which means the new
    axes take index zero: the caller zips indices against strides, so padding
    the extents without padding the indices would shift every index by one and
    read the region at the wrong offset.
    """

    extents = list(region["extents"])
    strides = list(region["strides"])
    indices = list(region["indices"])
    if len(extents) >= len(target):
        return region
    if list(target[len(target) - len(extents) :]) != extents:
        return region
    added = len(target) - len(extents)
    if any(extent != 1 for extent in target[:added]):
        return region
    leading = 1
    for extent in extents:
        leading *= extent
    return dict(
        region,
        extents=[1] * added + extents,
        strides=[leading] * added + strides,
        indices=[tirx.IntImm("int32", 0)] * added + indices,
    )


class XtaEmitter:
    """Translate one TIRX ``PrimFunc`` into the ``xta`` dialect."""

    def __init__(self, prepacked_params=None) -> None:
        self.builder = TileBuilder()
        # Kernel parameters that arrive in the engine's blocked layout (a
        # pre-packed weight or activation, see tsm_mlir_tx81_blocked_prepack.md).
        if prepacked_params is None:
            prepacked_params = _env_prepacked_params()
        self._prepacked_params = list(prepacked_params)
        self._prepacked_buffers: list[Any] = []
        self.buffers: dict[Any, int] = {}
        self.values: dict[Any, int] = {}
        # Symbolic global extents bound as trailing kernel scalar parameters,
        # plus their handles by name so another dynamic variable spelled with
        # the same name resolves to the same parameter.
        self._extent_params: list[tuple[str, Any]] = []
        self._extent_handles: dict[str, int] = {}
        # Scalar values the frontend bound with a `tirx.Bind` statement (a
        # local `rem = T.min(...)` inside a kernel), keyed by the bound Var.
        self._let_values: dict[Any, Any] = {}
        # K47: the frontend reduce macro copies shared -> fragment -> shared
        # because CUDA needs fragments. Fragments are SPM here, so the copies
        # are pure SPM traffic. The planner records the copies to drop and the
        # outer shared buffers the reduce should use directly.
        self._buffer_uses: dict[Any, int] = {}
        # TVM re-wraps nodes on every access, so identity is compared with
        # same_as instead of Python id()/hash.
        self._skip_calls: list[Any] = []
        self._reduce_overrides: list[tuple[Any, tuple[Any, Any]]] = []
        # K15: a fused-expression temporary is consumed exactly once, by the
        # node that combines it. Track the temporaries of the current store so
        # the next node can write its result in place instead of allocating
        # another full-shape buffer.
        self._reusable_temps: dict[int, tuple[tuple[int, ...], str]] = {}
        # K82: expanding a broadcast operand into the output buffer is only
        # legal when no operand of the store reads that buffer.
        self._store_reads: set[int] = set()
        # Static serial loops are unrolled, so their loop variable is a
        # compile-time constant when an index expression is evaluated.
        self._loop_consts: dict[Any, int] = {}
        # The unit-extent parallel loop variables of the store being emitted: TVM
        # spells their uses as the constant 0 while keeping the loop.
        self._unit_loop_vars: list[Any] = []
        # The extents of the parallel loops of the store being emitted.
        self._loop_extents: list[int] = []
        # Shared buffers whose staging copy writes the engine's channel-blocked
        # layout directly, so the GEMM can skip its channel norm (K84).
        self._blocked_staging: set[Any] = set()
        # (index, extent) while an unrolled loop body is being emitted, so a
        # GEMM chain can keep its blocked accumulator across iterations.
        self._unroll_ctx: tuple[int, int] | None = None
        self._unroll_chain_ok = False
        # Keeps the blocked GEMM accumulator across a K loop instead of
        # re-priming and dechannel-normalizing it every step (K85). Set
        # TSM_BLOCKED_ACCUM=0 to fall back to the per-step form.
        self._blocked_accumulator = os.environ.get("TSM_BLOCKED_ACCUM", "1") != "0"
        # K86: a T.Pipelined loop rotates its staging buffers over the stages,
        # so the next step's DMA writes SPM the current GEMM does not read.
        # Plans are keyed by the loop variable, slots by buffer.
        self._pipeline_plans: dict[Any, dict[str, Any]] = {}
        self._pipeline_refs: dict[Any, int] = {}
        self._pipeline_staged: dict[Any, int] = {}
        self._pipeline_slots: dict[Any, list[int]] = {}
        # K88: accumulators whose blocked engine layout lives in the kernel's
        # own C buffer, so a chained GEMM keeps a single SPM region instead of
        # a row-major C plus a separate persistent blocked copy.
        self._blocked_accum: set[Any] = set()
        # P1/P2: a global buffer's live SPM image (DDR→SPM staging, an
        # identity store result, or a whole-buffer T.copy into shared).
        # Keyed by the declared buffer handle. Lives across sequential
        # Parallel nests until a write, Pipelined slot rotation, or an
        # overwrite of the SPM tile invalidates it.
        self._staged_from: dict[int, int] = {}

    def emit(self, func: tirx.PrimFunc) -> str:
        self._prepacked_buffers = [
            func.buffer_map[func.params[index]]
            for index in self._prepacked_params
            if index < len(func.params) and func.params[index] in func.buffer_map
        ]
        self._plan_blocked_staging(func.body)
        self._plan_blocked_accumulator(func.body)
        # A pipelined staging buffer must be loop-local: a reference anywhere
        # else would read the wrong slot after the rotation (K86).
        self._pipeline_refs = self._region_refs(func.body)
        self._plan_pipeline(func.body)
        self._plan_reduce_peephole(func.body)
        self._bind_params(func)
        self._collect_allocations(func.body)
        self._emit_stmt(func.body)
        return self.builder.verify_and_print()

    # -- Parameters and allocations -------------------------------------

    def _bind_params(self, func: tirx.PrimFunc) -> None:
        for param in func.params:
            buffer = func.buffer_map.get(param)
            if buffer is not None:
                handle = self.builder.buffer_param(self._buffer_shape(buffer), self._dtype(buffer.dtype))
                self.buffers[buffer] = handle
                self.values[param] = handle
            else:
                handle = self.builder.scalar_param(self._dtype(param.dtype))
                self.values[param] = handle
        self._bind_extent_params()

    def _record_extent(self, var: Any) -> None:
        """Remember a symbolic global extent, in first-seen (parameter, axis) order.

        The extent becomes a trailing kernel scalar parameter, so it has to be
        introduced before the body is emitted; the launch appends the same
        values in the same order.
        """

        name = str(var.name)
        if all(existing != name for existing, _ in self._extent_params):
            self._extent_params.append((name, var))

    def _bind_extent_params(self) -> None:
        """Bind every recorded symbolic extent as a trailing scalar parameter.

        A dynamic buffer extent is otherwise not a value inside the kernel, so
        a loop bound or a uniform condition over it cannot be lowered. The
        handle is also recorded by name, so another ``T.dynamic`` object with
        the same name resolves to the same parameter.
        """

        for name, var in self._extent_params:
            handle = self.builder.scalar_param(self._dtype(var.dtype))
            self.values[var] = handle
            self._extent_handles[name] = handle

    def _buffer_shape(self, buffer: Any) -> list[int]:
        """The extent list of *buffer*, with a symbolic outer extent as kDynamic.

        Only a global buffer may keep a symbolic extent, and only on its
        outermost axis. An inner axis has to stay constant because its extent
        multiplies into the strides of every axis before it; a second symbolic
        axis would therefore make those strides symbolic. An SPM tile is sized
        by the allocator at compile time, so a shared allocation always stays
        static (``_shape`` keeps rejecting those).
        """

        shape = []
        for axis, dim in enumerate(buffer.shape):
            if isinstance(dim, tirx.IntImm):
                value = int(dim.value)
                if value <= 0:
                    raise EmitError(f"T1 emitter requires positive shapes for buffer {buffer.name!r}")
                shape.append(value)
                continue
            if buffer.scope() not in ("global",):
                raise EmitError(
                    f"T1 emitter requires static shapes for buffer {buffer.name!r}; "
                    f"only a global buffer may have a symbolic extent, got scope "
                    f"{buffer.scope()!r}"
                )
            if axis != 0:
                raise EmitError(
                    f"T1 emitter supports a symbolic extent only on the outermost "
                    f"axis of buffer {buffer.name!r}; axis {axis} is {dim!r} and "
                    "would make an earlier stride symbolic"
                )
            # The memref type carries kDynamic. A copy takes its count from the
            # static region extents, but a loop bound or a condition may need
            # the extent as a value, so it also becomes a trailing parameter.
            self._record_extent(dim)
            shape.append(_DYNAMIC_EXTENT)
        return shape

    def _is_unused_shadow(self, buffer: Any) -> bool:
        """Whether a block allocation is a fragment the emit path never uses.

        The reduce macro allocates a shared buffer and a fragment shadow per
        operand. The peephole redirects the reduce to the shared buffer and
        skips the copies that touched the shadow, so the shadow has no
        reference in the emitted IR.
        """

        if not self._is_fragment(buffer):
            return False
        for skipped in self._skip_calls:
            for arg in skipped.args:
                if not isinstance(arg, tirx.Call) or arg.op.name != "tl.region":
                    continue
                load = arg.args[0]
                if isinstance(load, tirx.BufferLoad) and load.buffer == buffer:
                    return True
        return False

    def _collect_allocations(self, stmt: Any) -> None:
        """Emit ``xta.alloc`` for every block allocation before the body."""

        if isinstance(stmt, tirx.SBlockRealize):
            self._collect_allocations(stmt.block)
        elif isinstance(stmt, tirx.SBlock):
            for buffer in stmt.alloc_buffers:
                if buffer in self.buffers:
                    continue
                if self._is_unused_shadow(buffer):
                    # The frontend keeps a fragment shadow behind a tile op
                    # that is emitted directly (the reduce macro's a_frag /
                    # r_frag, K47). Nothing references it, so allocating it
                    # would reserve SPM no op can touch.
                    continue
                self._check_buffer(buffer)
                space = self._memory_space(buffer)
                if space == "global":
                    # Non-parameter global buffers would be assigned the DDR
                    # placeholder base (0x1000000), which is not a real host
                    # or workspace pointer. Reject instead of silently
                    # writing to an invalid address.
                    raise EmitError(
                        f"T1 emitter does not support a non-parameter global buffer {buffer.name!r}; "
                        "the TX81 backend has no workspace allocator yet, so pass it as a kernel "
                        "parameter or allocate it in shared memory"
                    )
                blocked = buffer in self._blocked_staging or buffer in self._blocked_accum
                handle = self.builder.alloc(
                    self._shape(buffer),
                    self._dtype(buffer.dtype),
                    space,
                    self._alignment(buffer),
                    _BLOCKED_LAYOUT if blocked else _LAYOUT,
                )
                self.buffers[buffer] = handle
                slots = self._pipeline_staged.get(buffer, 1)
                if slots > 1:
                    # One independent SPM buffer per pipeline stage: the next
                    # step's DMA and channel norm write a slot the current
                    # GEMM does not read (K86).
                    self._pipeline_slots[buffer] = [handle] + [
                        self.builder.alloc(
                            self._shape(buffer),
                            self._dtype(buffer.dtype),
                            space,
                            self._alignment(buffer),
                            _BLOCKED_LAYOUT if buffer in self._blocked_staging else _LAYOUT,
                        )
                        for _ in range(slots - 1)
                    ]
            if stmt.init:
                raise EmitError("T1 emitter does not support SBlock init statements")
            self._collect_allocations(stmt.body)
        elif isinstance(stmt, tirx.For):
            self._collect_allocations(stmt.body)
        elif isinstance(stmt, tirx.SeqStmt):
            for item in stmt.seq:
                self._collect_allocations(item)

    # -- K86 software pipelining -----------------------------------------

    def _plan_pipeline(self, stmt: Any) -> None:
        """Find the ``T.Pipelined`` loops that can rotate staging slots (K86).

        The kernel itself selects the behaviour through ``num_stages``: 1 (or an
        absent annotation) keeps one staging buffer per operand, N >= 2 asks for
        N slots. There is no environment switch.
        """

        if isinstance(stmt, tirx.SBlockRealize):
            self._plan_pipeline(stmt.block)
        elif isinstance(stmt, tirx.SBlock):
            self._plan_pipeline(stmt.body)
        elif isinstance(stmt, tirx.SeqStmt):
            for item in stmt.seq:
                self._plan_pipeline(item)
        elif isinstance(stmt, tirx.For):
            plan = self._pipeline_plan(stmt)
            if plan is not None:
                self._pipeline_plans[stmt.loop_var] = plan
                for buffer in plan["staged"]:
                    self._pipeline_staged[buffer] = plan["stages"]
            self._plan_pipeline(stmt.body)

    def _pipeline_plan(self, stmt: tirx.For) -> dict[str, Any] | None:
        """Describe one pipelineable K loop, or return None.

        The body has to be exactly a set of copies into shared staging buffers
        plus one GEMM that reads all of them: that is the shape whose staging
        can be rotated without changing any other op. The staged buffers must
        not be referenced outside the loop, otherwise a later op would read the
        wrong slot.
        """

        stages = self._pipeline_stages(stmt)
        if stages < 2:
            return None
        try:
            extent = self._static_extent(stmt)
        except EmitError:
            return None
        if extent < 2:
            return None
        calls = self._flat_calls(stmt.body)
        if calls is None:
            return None
        producers: list[Any] = []
        staged: list[Any] = []
        gemms: list[Any] = []
        for call in calls:
            name = call.op.name
            if name == "tl.tileop.copy":
                try:
                    dst = self._region_buffer(call.args[1])
                except EmitError:
                    return None
                if self._memory_space(dst) != "shared":
                    return None
                producers.append(call)
                staged.append(dst)
            elif name == "tl.tileop.gemm":
                gemms.append(call)
            else:
                return None
        if len(gemms) != 1 or not producers or len(set(staged)) != len(staged):
            return None
        gemm = gemms[0]
        try:
            operands = {self._region_buffer(gemm.args[0]), self._region_buffer(gemm.args[1])}
        except EmitError:
            return None
        if not set(staged) <= operands:
            return None
        inside = self._region_refs(stmt)
        for buffer in staged:
            if self._pipeline_refs.get(buffer, 0) != inside.get(buffer, 0):
                return None
        return {
            "stages": min(stages, extent),
            "extent": extent,
            "producers": producers,
            "consumer": gemm,
            "staged": staged,
        }

    @staticmethod
    def _pipeline_stages(stmt: tirx.For) -> int:
        """The ``num_stages`` annotation of a serial loop (1 when absent)."""

        annotations = stmt.annotations
        if not annotations:
            return 1
        value = annotations.get("num_stages")
        if value is None:
            return 1
        try:
            return int(value.value) if hasattr(value, "value") else int(value)
        except (TypeError, ValueError):
            return 1

    def _flat_calls(self, stmt: Any) -> list[Any] | None:
        """Flatten a loop body into call statements, or None if it is nested."""

        if isinstance(stmt, tirx.SeqStmt):
            calls: list[Any] = []
            for item in stmt.seq:
                part = self._flat_calls(item)
                if part is None:
                    return None
                calls.extend(part)
            return calls
        if isinstance(stmt, tirx.SBlockRealize):
            return self._flat_calls(stmt.block)
        if isinstance(stmt, tirx.SBlock):
            return self._flat_calls(stmt.body)
        if isinstance(stmt, tirx.For):
            return None
        if isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call):
            return [stmt.value]
        return None

    def _region_refs(self, stmt: Any) -> dict[Any, int]:
        """Count the ``tl.region`` references to each buffer under a statement."""

        counts: dict[Any, int] = {}

        def visit(node: Any) -> None:
            if isinstance(node, tirx.SeqStmt):
                for item in node.seq:
                    visit(item)
            elif isinstance(node, tirx.SBlockRealize):
                visit(node.block)
            elif isinstance(node, (tirx.SBlock, tirx.For)):
                visit(node.body)
            elif isinstance(node, tirx.Evaluate):
                if not isinstance(node.value, tirx.Call):
                    return
                for arg in node.value.args:
                    if isinstance(arg, tirx.Call) and arg.op.name == "tl.region":
                        buffer = self._region_buffer(arg)
                        counts[buffer] = counts.get(buffer, 0) + 1

        visit(stmt)
        return counts

    def _emit_pipelined(self, stmt: tirx.For, plan: dict[str, Any]) -> None:
        """Emit a K loop with the staging buffers rotated over the stages (K86).

        The loop is still unrolled because the tile ops are static, but
        iteration ``i`` stages A/B into slot ``i % stages``. The DMA and the
        channel norm of step ``i`` therefore write SPM that the GEMM of step
        ``i - 1`` does not read, so the implicit producer wait at the next
        barrier no longer serializes them.
        """

        extent = plan["extent"]
        stages = plan["stages"]
        saved_context = self._unroll_ctx
        saved_chain = self._unroll_chain_ok
        # Slot rotation rebinds buffer handles; any prior SPM image keyed by
        # the steady-state handle would point at the wrong tile (P2).
        self._staged_from = {}
        # The plan already proved the body has exactly one GEMM, and it is the
        # only op that can clear the accumulator.
        self._unroll_chain_ok = True
        try:
            for index in range(extent):
                self._loop_consts[stmt.loop_var] = index
                self._unroll_ctx = (index, extent)
                slot = index % stages
                override = {buffer: self._pipeline_slots[buffer][slot] for buffer in plan["staged"]}
                saved_buffers = {buffer: self.buffers[buffer] for buffer in override}
                self.buffers.update(override)
                try:
                    for call in plan["producers"]:
                        self._emit_call(call)
                    self._emit_call(plan["consumer"])
                finally:
                    self.buffers.update(saved_buffers)
                # Each stage writes a different slot; drop images before the
                # next rotation so a later Parallel does not reuse a stale one.
                self._staged_from = {}
        finally:
            self._unroll_ctx = saved_context
            self._unroll_chain_ok = saved_chain
            self._loop_consts.pop(stmt.loop_var, None)
            self._staged_from = {}

    # -- K84 channel-blocked staging -------------------------------------

    _BLOCKED_CHANNEL_TIERS = (16, 32, 64)

    def _plan_blocked_staging(self, stmt: Any) -> None:
        """Mark the GEMM A staging buffers that can be written blocked (K84).

        A staging buffer is eligible when the GEMM consumes it directly (no
        transpose), its channel axis is a whole number of 64-element engine
        blocks above one block, and nothing but a copy writes it. The copy
        then lays it out as ``(channel/64, rows, 64)`` and ``xta-to-tx81``
        skips the channel norm for that operand.
        """

        stored: set[Any] = set()

        def scan(node: Any) -> None:
            if isinstance(node, tirx.SBlockRealize):
                scan(node.block)
            elif isinstance(node, tirx.SBlock):
                scan(node.body)
            elif isinstance(node, tirx.SeqStmt):
                for item in node.seq:
                    scan(item)
            elif isinstance(node, tirx.For):
                scan(node.body)
            elif isinstance(node, tirx.BufferStore):
                stored.add(node.buffer)

        scan(stmt)
        self._blocked_staging = set()

        # A pre-packed parameter is consumed directly, so its copy destination
        # is a blocked staging buffer even when K84 staging is off.
        def plan_source(node: Any) -> None:
            if isinstance(node, tirx.SBlockRealize):
                plan_source(node.block)
            elif isinstance(node, tirx.SBlock):
                plan_source(node.body)
            elif isinstance(node, tirx.SeqStmt):
                for item in node.seq:
                    plan_source(item)
            elif isinstance(node, tirx.For):
                plan_source(node.body)
            elif isinstance(node, tirx.Evaluate):
                call = node.value
                if isinstance(call, tirx.Call) and call.op.name == "tl.tileop.copy":
                    self._plan_prepacked_copy(call)

        plan_source(stmt)
        # Off by default: splitting the copy into one descriptor per 64-element
        # engine block measured slower than one block copy plus a channel norm
        # (2048-cubed 1.16 -> 1.93 ms, 4096-cubed 7.70 -> 13.52 ms), because
        # each descriptor moves only `64 x rows` elements. Kept behind
        # TSM_BLOCKED_STAGING=1 for the follow-up that makes the descriptor
        # stride-aware on the destination side too.
        # K84 stages A blocked; a pre-packed weight is the only reason to
        # stage B blocked. Keep them independent: enabling one must not turn
        # the other operand into the slow per-block copy.
        stage_a = os.environ.get("TSM_BLOCKED_STAGING", "0") != "0"
        if not stage_a:
            return

        def visit(node: Any) -> None:
            if isinstance(node, tirx.SBlockRealize):
                visit(node.block)
            elif isinstance(node, tirx.SBlock):
                visit(node.body)
            elif isinstance(node, tirx.SeqStmt):
                for item in node.seq:
                    visit(item)
            elif isinstance(node, tirx.For):
                visit(node.body)
            elif isinstance(node, tirx.Evaluate):
                call = node.value
                if isinstance(call, tirx.Call) and call.op.name == "tl.tileop.gemm":
                    self._plan_blocked_gemm(call, stored, stage_a)

        visit(stmt)

    def _plan_blocked_gemm(self, call: Any, stored: set[Any], plan_a: bool) -> None:
        if plan_a:
            self._plan_blocked_operand(call, stored, 0, 3, "transpose_A")

    def _plan_prepacked_copy(self, call: Any) -> None:
        """Mark the destination of a copy from a pre-packed parameter."""

        if not self._prepacked_buffers:
            return
        try:
            source = self._region_buffer(call.args[0])
            destination = self._region_buffer(call.args[1])
        except EmitError:
            return
        if any(source.same_as(buffer) for buffer in self._prepacked_buffers):
            self._blocked_staging.add(destination)

    def _plan_blocked_operand(self, call: Any, stored: set[Any], operand: int, transpose_slot: int, slot_name: str) -> None:
        try:
            transposed = self._bool_slot(call.args[transpose_slot], slot_name)
            buffer = self._region_buffer(call.args[operand])
        except EmitError:
            return
        if transposed or buffer in stored:
            return
        if self._dtype(buffer.dtype) not in ("f16", "bf16", "f32"):
            return
        shape = self._shape(buffer)
        if len(shape) < 2:
            return
        channel = shape[-1]
        # Whole engine blocks only: the buffer keeps its element count, so the
        # memref type and every existing size check stay valid.
        if channel <= _ENGINE_CHANNEL_BLOCK or channel % _ENGINE_CHANNEL_BLOCK != 0:
            return
        self._blocked_staging.add(buffer)

    # -- K88 single-region blocked accumulator ---------------------------

    def _plan_blocked_accumulator(self, root: Any) -> None:
        """Mark chained accumulators that can keep the blocked layout in C.

        A chained GEMM normally carries two SPM copies of C: the row-major
        buffer the kernel declares and a persistent blocked region the engine
        accumulates in. When the accumulator is filled before the loop and its
        only later consumer is an elementwise epilogue that reads nothing but
        C, the kernel buffer can hold the blocked layout itself: the epilogue
        writes a temp and one blocked-to-row-major copy converts it (K88).
        """

        if not self._blocked_accumulator or os.environ.get("TSM_SINGLE_REGION_ACCUM", "1") == "0":
            return

        self._blocked_accum = set()

        def scan(node: Any) -> None:
            if isinstance(node, tirx.For):
                if self._loop_chain_candidate(node.body):
                    for buffer in set(self._loop_gemm_outputs(node.body)):
                        channel = self._shape(buffer)[-1]
                        # A channel up to one engine block is consumed
                        # row-major, so no blocked layout is involved.
                        if channel <= _ENGINE_CHANNEL_BLOCK:
                            continue
                        if self._single_region_candidate(buffer, node, root):
                            self._blocked_accum.add(buffer)
                scan(node.body)
            elif isinstance(node, tirx.SBlockRealize):
                scan(node.block)
            elif isinstance(node, tirx.SBlock):
                scan(node.body)
            elif isinstance(node, tirx.SeqStmt):
                for item in node.seq:
                    scan(item)

        scan(root)

    def _loop_gemm_outputs(self, stmt: Any) -> list[Any]:
        outputs: list[Any] = []

        def visit(node: Any) -> None:
            if isinstance(node, tirx.SeqStmt):
                for item in node.seq:
                    visit(item)
            elif isinstance(node, tirx.SBlockRealize):
                visit(node.block)
            elif isinstance(node, (tirx.SBlock, tirx.For)):
                visit(node.body)
            elif isinstance(node, tirx.Evaluate):
                call = node.value
                if isinstance(call, tirx.Call) and call.op.name == "tl.tileop.gemm":
                    try:
                        outputs.append(self._region_buffer(call.args[2]))
                    except EmitError:
                        return

        visit(stmt)
        return outputs

    def _single_region_candidate(self, buffer: Any, loop: Any, root: Any) -> bool:
        """Whether ``buffer`` is only filled before ``loop`` and read once after.

        The single post-loop read must be an elementwise store that touches no
        other buffer, so the blocked element order survives the epilogue.
        """

        fills: list[Any] = []
        stores: list[Any] = []
        bad = False

        def visit(node: Any, inside: bool) -> None:
            nonlocal bad
            if isinstance(node, tirx.SBlockRealize):
                visit(node.block, inside)
            elif isinstance(node, tirx.SBlock):
                visit(node.body, inside)
            elif isinstance(node, tirx.SeqStmt):
                for item in node.seq:
                    visit(item, inside)
            elif isinstance(node, tirx.For):
                visit(node.body, inside or node == loop)
            elif isinstance(node, tirx.Evaluate):
                call = node.value
                if not isinstance(call, tirx.Call):
                    return
                name = call.op.name
                if name == "tl.tileop.fill":
                    try:
                        target = self._region_buffer(call.args[0])
                    except EmitError:
                        return
                    if target == buffer:
                        if inside:
                            bad = True
                        else:
                            fills.append(node)
                elif name == "tl.tileop.copy":
                    for arg in call.args:
                        try:
                            if self._region_buffer(arg) == buffer:
                                bad = True
                        except EmitError:
                            continue
                elif name == "tl.tileop.gemm":
                    if inside or len(call.args) < 3:
                        return
                    try:
                        if self._region_buffer(call.args[2]) == buffer:
                            bad = True
                    except EmitError:
                        return
                else:
                    for arg in call.args:
                        if isinstance(arg, tirx.Call) and arg.op.name == "tl.region":
                            try:
                                if self._region_buffer(arg) == buffer:
                                    bad = True
                            except EmitError:
                                continue
            elif isinstance(node, tirx.BufferStore):
                if node.buffer == buffer:
                    # Writing the accumulator outside the chain would mix
                    # layouts; only the loop may write it.
                    bad = True
                    return
                loads: list[Any] = []
                self._collect_loads(node.value, loads)
                if not any(load.buffer == buffer for load in loads):
                    return
                if inside or any(load.buffer != buffer for load in loads):
                    bad = True
                elif any(list(load.indices) != list(node.indices) for load in loads):
                    # The blocked order only survives an identity mapping;
                    # a transpose or permutation would need the row-major C.
                    bad = True
                else:
                    stores.append(node)

        visit(root, False)
        if bad or not stores or len(fills) > 1:
            return False
        store = stores[0]
        return self._store_reads_only(store.value, buffer)

    def _collect_loads(self, expr: Any, loads: list[Any]) -> None:
        if isinstance(expr, tirx.BufferLoad):
            loads.append(expr)
            return
        for child in self._expr_children(expr):
            self._collect_loads(child, loads)

    def _store_reads_only(self, expr: Any, buffer: Any) -> bool:
        if isinstance(expr, tirx.BufferLoad):
            return expr.buffer == buffer
        return all(self._store_reads_only(child, buffer) for child in self._expr_children(expr))

    # -- K47 reduce peephole ---------------------------------------------

    @staticmethod
    def _evaluate_call(stmt: Any):
        if isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call):
            return stmt.value
        return None

    @staticmethod
    def _children(stmt: Any) -> list[Any]:
        if isinstance(stmt, tirx.SeqStmt):
            return list(stmt.seq)
        if isinstance(stmt, tirx.SBlockRealize):
            return [stmt.block]
        if isinstance(stmt, tirx.SBlock):
            return [stmt.body]
        if isinstance(stmt, tirx.For):
            return [stmt.body]
        return []

    @staticmethod
    def _is_fragment(buffer: Any) -> bool:
        return buffer.scope() == "local.fragment"

    def _plan_reduce_peephole(self, stmt: Any) -> None:
        """Drop the shared <-> fragment copies around a reduce (K47).

        The frontend reduce macro copies shared -> fragment and fragment ->
        shared because CUDA reduces on fragments. Fragments are SPM here, so
        the copies only add SPM traffic. When a fragment is used by exactly
        one copy and the reduce, the reduce reads/writes the outer shared
        buffer directly.
        """

        def count(node: Any) -> None:
            call = self._evaluate_call(node)
            if call is not None:
                if call.op.name.startswith("tl.tileop."):
                    for arg in call.args:
                        if isinstance(arg, tirx.Call) and arg.op.name == "tl.region":
                            load = arg.args[0]
                            if isinstance(load, tirx.BufferLoad):
                                self._buffer_uses[load.buffer] = self._buffer_uses.get(load.buffer, 0) + 1
                return
            for child in self._children(node):
                count(child)

        def plan(node: Any) -> None:
            if isinstance(node, tirx.SeqStmt):
                items = list(node.seq)
                for index, item in enumerate(items):
                    call = self._evaluate_call(item)
                    if call is not None and call.op.name == "tl.tileop.reduce":
                        self._plan_reduce_copies(call, items, index)
                for item in items:
                    plan(item)
                return
            for child in self._children(node):
                plan(child)

        count(stmt)
        plan(stmt)

    def _plan_reduce_copies(self, call: Any, items: list[Any], index: int) -> None:
        def copy_at(position: int):
            if position < 0 or position >= len(items):
                return None
            candidate = self._evaluate_call(items[position])
            if candidate is None or candidate.op.name != "tl.tileop.copy":
                return None
            return candidate

        src = self._region_buffer(call.args[0])
        dst = self._region_buffer(call.args[1])
        src_override = None
        dst_override = None
        # A copy into the source fragment precedes the reduce.
        if self._is_fragment(src) and self._buffer_uses.get(src, 0) == 2:
            for offset in (1, 2):
                previous = copy_at(index - offset)
                if previous is not None and self._region_buffer(previous.args[1]) == src:
                    src_override = self._region_buffer(previous.args[0])
                    self._skip_calls.append(previous)
                    break
        # A copy out of the destination fragment follows the reduce.
        if self._is_fragment(dst) and self._buffer_uses.get(dst, 0) == 2:
            for offset in (1, 2):
                following = copy_at(index + offset)
                if following is not None and self._region_buffer(following.args[0]) == dst:
                    dst_override = self._region_buffer(following.args[1])
                    self._skip_calls.append(following)
                    break
        if src_override is not None or dst_override is not None:
            self._reduce_overrides.append((call, (src_override, dst_override)))

    def _is_skipped(self, call: Any) -> bool:
        return any(call.same_as(item) for item in self._skip_calls)

    def _reduce_override(self, call: Any) -> tuple[Any, Any]:
        for item, override in self._reduce_overrides:
            if call.same_as(item):
                return override
        return (None, None)

    # -- Statements ------------------------------------------------------

    def _emit_stmt(self, stmt: Any) -> None:
        if isinstance(stmt, tirx.SeqStmt):
            for item in stmt.seq:
                self._emit_stmt(item)
        elif isinstance(stmt, tirx.SBlockRealize):
            if stmt.iter_values:
                raise EmitError("T1 emitter does not support SBlock iter_values")
            self._emit_stmt(stmt.block)
        elif isinstance(stmt, tirx.SBlock):
            self._emit_stmt(stmt.body)
        elif isinstance(stmt, tirx.For):
            self._emit_for(stmt)
        elif isinstance(stmt, tirx.IfThenElse):
            self._emit_if(stmt)
        elif isinstance(stmt, tirx.Bind):
            # Bind has no body: the variable stays visible in the rest of the
            # enclosing sequence. Thread-index bindings are not scalar values,
            # but a local `rem = T.min(...)` resolves through this map.
            self._let_values[stmt.var] = stmt.value
            return
        elif isinstance(stmt, tirx.Evaluate):
            self._emit_call(stmt.value)
        else:
            raise EmitError(f"T1 emitter does not support TIRX node {type(stmt).__name__}")

    def _emit_for(self, stmt: tirx.For) -> None:
        if stmt.kind == tirx.ForKind.PARALLEL:
            self._emit_parallel(stmt)
            return
        binding = stmt.thread_binding
        if binding is None:
            # A serial loop is unrolled: the TX81 tile ops are static, so a
            # K-block loop becomes one copy/gemm sequence per iteration. A
            # T.Pipelined loop with num_stages >= 2 rotates its staging buffers
            # over the stages instead (K86); everything else is emitted in
            # order and the barrier pass preserves the data dependencies.
            plan = self._pipeline_plans.get(stmt.loop_var)
            if plan is not None:
                self._emit_pipelined(stmt, plan)
                return
            if not isinstance(stmt.extent, tirx.IntImm):
                self._emit_dynamic_for(stmt)
                return
            extent = self._static_extent(stmt)
            saved_context = self._unroll_ctx
            saved_chain = self._unroll_chain_ok
            # A blocked-accumulator chain is only safe when the loop body has
            # exactly one accumulating GEMM and never re-clears its output.
            self._unroll_chain_ok = self._loop_chain_candidate(stmt.body)
            for index in range(extent):
                self._loop_consts[stmt.loop_var] = index
                self._unroll_ctx = (index, extent)
                self._emit_stmt(stmt.body)
            self._unroll_ctx = saved_context
            self._unroll_chain_ok = saved_chain
            self._loop_consts.pop(stmt.loop_var, None)
            return
        tag = getattr(binding, "thread_tag", None)
        axis = _BLOCK_AXIS.get(tag)
        if axis is None:
            raise EmitError(f"T2 emitter does not support thread binding {tag!r}")
        self.values[stmt.loop_var] = self.builder.program_id(axis)
        self._emit_stmt(stmt.body)

    def _emit_dynamic_for(self, stmt: tirx.For) -> None:
        """Emit one run-time loop for a serial loop with a symbolic extent.

        A constant extent is unrolled; a symbolic one becomes ``xta.loop``,
        whose induction variable is an SSA value the address arithmetic can
        read. The body reuses the SPM tiles every iteration, so the barrier
        pass has to order the DMA and compute of each iteration (it recurses
        into the loop region).
        """

        if not (isinstance(stmt.min, tirx.IntImm) and int(stmt.min.value) == 0):
            raise EmitError(f"T1 emitter requires a dynamic loop to start at zero, got min {stmt.min} for loop {stmt.loop_var}")
        upper = self._scalar_value(stmt.extent, "loop bound")
        loop_var = self.builder.loop_begin(upper)
        self.values[stmt.loop_var] = loop_var
        try:
            self._emit_stmt(stmt.body)
        finally:
            self.values.pop(stmt.loop_var, None)
            self.builder.loop_end()

    def _emit_if(self, stmt: tirx.IfThenElse) -> None:
        """Emit a statement-level ``if``.

        A condition over unrolled loop constants is folded: the surviving
        branch is emitted and the other one disappears. Anything else becomes
        a real ``scf.if``; the device CPU issues the engine commands inside the
        branch, so a guarded DMA or GEMM simply does not run.
        """

        folded = self._const_condition(stmt.condition)
        if folded is True:
            self._emit_stmt(stmt.then_case)
            return
        if folded is False:
            if stmt.else_case is not None:
                self._emit_stmt(stmt.else_case)
            return
        condition = self._condition_value(stmt.condition)
        self.builder.if_begin(condition, stmt.else_case is not None)
        self._emit_stmt(stmt.then_case)
        if stmt.else_case is not None:
            self.builder.else_begin()
            self._emit_stmt(stmt.else_case)
        self.builder.if_end()

    def _const_int(self, expr: Any) -> int | None:
        """Fold an integer expression whose operands are all loop constants."""

        if isinstance(expr, tirx.IntImm):
            return int(expr.value)
        if isinstance(expr, tirx.Var):
            if expr in self._loop_consts:
                return self._loop_consts[expr]
            bound = self._let_values.get(expr)
            return None if bound is None else self._const_int(bound)
        if isinstance(expr, (tirx.Add, tirx.Sub, tirx.Mul)):
            left = self._const_int(expr.a)
            right = self._const_int(expr.b)
            if left is None or right is None:
                return None
            if isinstance(expr, tirx.Add):
                return left + right
            if isinstance(expr, tirx.Sub):
                return left - right
            return left * right
        if isinstance(expr, tirx.Min):
            left = self._const_int(expr.a)
            right = self._const_int(expr.b)
            return None if left is None or right is None else min(left, right)
        if isinstance(expr, tirx.Max):
            left = self._const_int(expr.a)
            right = self._const_int(expr.b)
            return None if left is None or right is None else max(left, right)
        if isinstance(expr, (tirx.FloorDiv, tirx.Div, tirx.FloorMod, tirx.Mod)) and isinstance(expr.b, tirx.IntImm):
            left = self._const_int(expr.a)
            divisor = int(expr.b.value)
            if left is None or divisor == 0:
                return None
            if isinstance(expr, tirx.FloorMod):
                return left % divisor
            if isinstance(expr, tirx.Mod):
                quotient = int(left / divisor)
                return left - quotient * divisor
            if isinstance(expr, tirx.FloorDiv):
                return left // divisor
            return int(left / divisor)
        if isinstance(expr, tirx.Call) and expr.op.name in ("tirx.truncmod", "tirx.floormod"):
            left = self._const_int(expr.args[0])
            divisor = expr.args[1]
            if left is None or not isinstance(divisor, tirx.IntImm) or int(divisor.value) == 0:
                return None
            return left % int(divisor.value)
        return None

    def _const_condition(self, expr: Any) -> bool | None:
        """Fold a condition over loop constants, or return None."""

        if isinstance(expr, (tirx.EQ, tirx.NE, tirx.LT, tirx.LE, tirx.GT, tirx.GE)):
            left = self._const_int(expr.a)
            right = self._const_int(expr.b)
            if left is None or right is None:
                return None
            if isinstance(expr, tirx.EQ):
                return left == right
            if isinstance(expr, tirx.NE):
                return left != right
            if isinstance(expr, tirx.LT):
                return left < right
            if isinstance(expr, tirx.LE):
                return left <= right
            if isinstance(expr, tirx.GT):
                return left > right
            return left >= right
        if isinstance(expr, tirx.And):
            left = self._const_condition(expr.a)
            right = self._const_condition(expr.b)
            if left is False or right is False:
                return False
            if left is None or right is None:
                return None
            return True
        if isinstance(expr, tirx.Or):
            left = self._const_condition(expr.a)
            right = self._const_condition(expr.b)
            if left is True or right is True:
                return True
            if left is None or right is None:
                return None
            return False
        if isinstance(expr, tirx.Not):
            inner = self._const_condition(expr.a)
            return None if inner is None else not inner
        value = self._const_int(expr)
        return None if value is None else bool(value)

    def _condition_value(self, expr: Any):
        """Emit *expr* as an i1 value for a control-flow branch.

        Conditions are integer comparisons over known scalars (kernel
        parameters, program ids, loop variables) combined with and/or/not. A
        bare integer is true when nonzero. Floating-point conditions need a
        mask materialized in a tile and are refused here.
        """

        if isinstance(expr, (tirx.EQ, tirx.NE, tirx.LT, tirx.LE, tirx.GT, tirx.GE)):
            kind = _COMPARE_OPS[type(expr)]
            return self.builder.compare_int(
                self._scalar_value(expr.a, "comparison operand"),
                self._scalar_value(expr.b, "comparison operand"),
                kind,
            )
        if isinstance(expr, tirx.And):
            return self.builder.bool_and(self._condition_value(expr.a), self._condition_value(expr.b))
        if isinstance(expr, tirx.Or):
            return self.builder.bool_or(self._condition_value(expr.a), self._condition_value(expr.b))
        if isinstance(expr, tirx.Not):
            return self.builder.bool_not(self._condition_value(expr.a))
        zero = self.builder.index_linear(0, [])
        try:
            value = self._scalar_value(expr, "condition")
        except EmitError as exc:
            raise EmitError(
                f"T1 emitter cannot lower condition {expr}: it must be an integer "
                "comparison over kernel scalar parameters, program ids, or loop "
                "variables"
            ) from exc
        return self.builder.compare_int(value, zero, "ne")

    def _scalar_value(self, expr: Any, what: str):
        """Emit a run-time integer expression as an i64 SSA value.

        The expression must be affine in known scalars (kernel parameters,
        program ids, loop variables), optionally divided by a positive
        constant, so ``steps``, ``ceildiv(k, 64)``, and ``bx + 1`` all work. A
        dynamic buffer extent is not a kernel value yet and is refused.
        """

        if isinstance(expr, tirx.Var) and expr in self._let_values:
            return self._scalar_value(self._let_values[expr], what)
        if isinstance(expr, tirx.BufferLoad):
            # A run-time value the kernel only reads at launch time (a varlen
            # segment boundary, for example).
            return self._load_scalar(expr)
        if isinstance(expr, tirx.Min):
            return self.builder.index_min(self._scalar_value(expr.a, what), self._scalar_value(expr.b, what))
        if isinstance(expr, tirx.Max):
            return self.builder.index_max(self._scalar_value(expr.a, what), self._scalar_value(expr.b, what))
        if isinstance(expr, (tirx.FloorDiv, tirx.Div, tirx.FloorMod, tirx.Mod)):
            if not isinstance(expr.b, tirx.IntImm):
                raise EmitError(f"T1 emitter requires a constant divisor in {what} {expr}")
            divisor = int(expr.b.value)
            if divisor <= 0:
                raise EmitError(f"T1 emitter requires a positive {what} divisor, got {divisor}")
            inner = self._scalar_value(expr.a, what)
            if isinstance(expr, (tirx.FloorMod, tirx.Mod)):
                return self.builder.index_mod(inner, divisor)
            return self.builder.index_div(inner, divisor)
        # The frontend spells `x % c` as a call in some paths.
        if isinstance(expr, tirx.Call) and expr.op.name in ("tirx.truncmod", "tirx.floormod"):
            divisor = expr.args[1]
            if not isinstance(divisor, tirx.IntImm) or int(divisor.value) <= 0:
                raise EmitError(f"T1 emitter requires a positive constant divisor in {what} {expr}")
            return self.builder.index_mod(self._scalar_value(expr.args[0], what), int(divisor.value))
        # The frontend lowers `x % 2^k` to `x & (2^k - 1)`.
        if isinstance(expr, tirx.Call) and expr.op.name == "tirx.bitwise_and":
            left, right = expr.args
            if isinstance(left, tirx.IntImm):
                left, right = right, left
            if isinstance(right, tirx.IntImm):
                mask = int(right.value)
                if mask > 0 and mask & (mask + 1) == 0:
                    return self.builder.index_mod(self._scalar_value(left, what), mask + 1)
            raise EmitError(f"T1 emitter requires a 2^k-1 mask in {what} {expr}")
        # TVM canonicalizes `ceildiv(x, 64)` to `(x + 63) >> 6`; for a
        # non-negative value that is the same division.
        if isinstance(expr, tirx.Call) and expr.op.name == "tirx.shift_right":
            shift = expr.args[1]
            if not isinstance(shift, tirx.IntImm) or not 0 <= int(shift.value) <= 62:
                raise EmitError(f"T1 emitter requires a constant shift in {what} {expr}")
            amount = int(shift.value)
            inner = self._scalar_value(expr.args[0], what)
            return inner if amount == 0 else self.builder.index_div(inner, 1 << amount)
        if isinstance(expr, tirx.Call):
            raise EmitError(f"T1 emitter cannot lower {what} {expr} ({expr.op.name})")
        try:
            constant, terms = self._linear_index(expr)
        except EmitError as exc:
            raise EmitError(
                f"T1 emitter cannot lower {what} {expr} ({type(expr).__name__}): "
                "it must be an integer scalar parameter, a program id, or such "
                "an expression divided by a positive constant"
            ) from exc
        return self.builder.index_linear(constant, terms)

    def _loop_chain_candidate(self, body: Any) -> bool:
        """Whether an unrolled loop body is one step of an accumulation chain.

        The chain keeps each GEMM's blocked accumulator across iterations,
        which is only equivalent to priming and draining every step when every
        GEMM writes a distinct accumulator that the body does not clear. One
        body may hold several GEMMs: a block that serves several M tiles with
        a shared B tile runs one GEMM per M tile (K87).
        """

        gemm_outputs: list[Any] = []
        # A buffer the body rewrites itself (an elementwise store or a copy)
        # cannot stay in the engine's blocked layout across iterations: the
        # rewrite addresses it row-major. Fills count too, as before.
        rewritten: set[Any] = set()

        def buffer_of(arg: Any) -> Any:
            try:
                return self._region_buffer(arg)
            except EmitError:
                return None

        def visit(node: Any) -> None:
            if isinstance(node, tirx.SBlockRealize):
                visit(node.block)
            elif isinstance(node, tirx.SBlock):
                visit(node.body)
            elif isinstance(node, tirx.SeqStmt):
                for item in node.seq:
                    visit(item)
            elif isinstance(node, tirx.For):
                visit(node.body)
            elif isinstance(node, tirx.BufferStore):
                rewritten.add(node.buffer)
            elif isinstance(node, tirx.Evaluate):
                call = node.value
                if not isinstance(call, tirx.Call):
                    return
                if call.op.name == "tl.tileop.gemm":
                    buffer = buffer_of(call.args[2])
                    if buffer is not None:
                        gemm_outputs.append(buffer)
                elif call.op.name == "tl.tileop.fill":
                    buffer = buffer_of(call.args[0])
                    if buffer is not None:
                        rewritten.add(buffer)
                elif call.op.name == "tl.tileop.copy":
                    buffer = buffer_of(call.args[1])
                    if buffer is not None:
                        rewritten.add(buffer)

        visit(body)
        if not gemm_outputs:
            return False
        if len(set(gemm_outputs)) != len(gemm_outputs):
            # Two GEMMs writing one accumulator in the same step would each
            # seed it on the first iteration and clobber the other's result.
            return False
        return all(output not in rewritten for output in gemm_outputs)

    def _emit_parallel(self, stmt: tirx.For) -> None:
        """Lower a nest of parallel loops with one elementwise store."""

        loops = []
        node: Any = stmt
        while isinstance(node, tirx.For) and node.kind == tirx.ForKind.PARALLEL:
            loops.append((node.loop_var, node.extent))
            node = node.body
        self._unit_loop_vars = [loop_var for loop_var, extent in loops if isinstance(extent, tirx.IntImm) and int(extent.value) == 1]
        self._loop_extents = [int(extent.value) if isinstance(extent, tirx.IntImm) else 0 for _, extent in loops]
        # P2: keep ``_staged_from`` across Parallel nests so a later nest can
        # reuse SPM images published by an earlier one. Writes / Pipelined
        # rotation invalidate entries explicitly.
        node = self._strip_single(node)
        self._emit_parallel_item(loops, node)

    def _emit_parallel_item(self, loops: list[Any], node: Any) -> None:
        """Emit one statement of a ``T.Parallel`` body.

        A body may hold several stores (K22) and element-level atomics. Each
        becomes its own elementwise pass over the tile, in source order, which
        is the same lane schedule the frontend's parallel semantics imply.
        """

        node = self._strip_single(node)
        if isinstance(node, tirx.SeqStmt):
            for item in node.seq:
                self._emit_parallel_item(loops, item)
            return
        if isinstance(node, tirx.BufferStore):
            self._emit_store(loops, node)
            return
        if isinstance(node, tirx.IfThenElse):
            self._emit_guarded_store(loops, node)
            return
        if isinstance(node, tirx.Evaluate):
            self._emit_element_atomic(loops, node.value)
            return
        raise EmitError(
            f"T2 emitter supports BufferStore, an element-level if, and an element atomic in a T.Parallel loop, got {type(node).__name__}"
        )

    @staticmethod
    def _access_ptr_buffer(arg: Any):
        """The ``(buffer, indices)`` an ``access_ptr`` call addresses."""

        if not isinstance(arg, tirx.Call) or "access_ptr" not in arg.op.name:
            return None
        for item in arg.args:
            if isinstance(item, tirx.BufferLoad):
                return item.buffer, list(item.indices)
        return None

    def _emit_element_atomic(self, loops: list[Any], call: Any) -> None:
        """Lower an element-level ``T.atomic_add(B[i], value)`` in ``T.Parallel``.

        The tile atomic primitive addresses whole buffers, so this requires the
        parallel nest to cover the destination buffer in loop order. The value
        is materialized into a tile and combined atomically; every lane of the
        destination region is updated exactly once by the whole tile.
        """

        if not isinstance(call, tirx.Call):
            raise EmitError(f"T2 emitter expected an atomic call, got {type(call).__name__}")
        kind = _ELEMENT_ATOMIC_OPS.get(call.op.name)
        if kind is None:
            raise EmitError(f"T2 emitter does not support element atomic {call.op.name!r}")
        target = self._access_ptr_buffer(call.args[0])
        if target is None:
            raise EmitError("T2 emitter requires an access_ptr destination for an element atomic")
        buffer, indices = target
        loop_vars = [var for var, _ in loops]
        loop_extents = [self._static_extent_value(extent, "parallel loop extent") for _, extent in loops]
        handle = self.buffers.get(buffer)
        if handle is None:
            raise EmitError(f"T2 emitter has no value for buffer {buffer.name!r}")
        if (
            self._shape(buffer) != loop_extents
            or len(indices) != len(loop_vars)
            or not all(self._same_loop_index(index, var) for index, var in zip(indices, loop_vars, strict=True))
        ):
            raise EmitError(
                "T2 emitter requires an element atomic to cover the whole destination buffer "
                f"in loop order; got {buffer.name}[{', '.join(str(i) for i in indices)}] over "
                f"shape {self._shape(buffer)} and loops {loop_extents}"
            )
        dtype = self._dtype(buffer.dtype)
        value = self._eval_operand(call.args[1], loop_vars, loop_extents, dtype)
        tile = value[1] if value[0] == "full" else self._as_full(value, loop_extents, dtype)
        self.builder.atomic(tile, handle, kind)

    @staticmethod
    def _strip_single(node: Any) -> Any:
        """Strip the single-statement wrappers around a parallel body."""

        while isinstance(node, tirx.SeqStmt) and len(node.seq) == 1:
            node = node.seq[0]
        return node

    def _branch_store(self, node: Any):
        """The one ``BufferStore`` of an element-level branch, or None."""

        node = self._strip_single(node)
        if isinstance(node, tirx.SBlockRealize):
            node = self._strip_single(node.block)
        if isinstance(node, tirx.SBlock):
            node = self._strip_single(node.body)
        return node if isinstance(node, tirx.BufferStore) else None

    def _same_store_target(self, left: tirx.BufferStore, right: tirx.BufferStore) -> bool:
        if not left.buffer.same_as(right.buffer) or len(left.indices) != len(right.indices):
            return False
        return all(self._same_loop_index(a, b) for a, b in zip(left.indices, right.indices, strict=True))

    def _uses_loop_var(self, expr: Any, loop_vars: list[Any]) -> bool:
        """Whether *expr* names any of the parallel loop variables."""

        if isinstance(expr, tirx.Var):
            return any(expr.same_as(var) for var in loop_vars)
        if isinstance(expr, tirx.BufferLoad):
            return any(self._uses_loop_var(index, loop_vars) for index in expr.indices)
        return any(self._uses_loop_var(child, loop_vars) for child in self._expr_children(expr))

    def _emit_guarded_store(self, loops: list[Any], stmt: tirx.IfThenElse) -> None:
        """Lower an element-level ``if`` inside ``T.Parallel``.

        A condition that names a loop variable varies per lane, so the branch
        becomes one store of a ``Select``: the false lanes read their previous
        value at the same index. That keeps the one-store-per-parallel
        invariant (K22) and reuses the select primitive. A condition that does
        not name a loop variable is uniform across the tile, so it stays a
        statement-level branch around the whole elementwise op.
        """

        then_store = self._branch_store(stmt.then_case)
        if then_store is None:
            raise EmitError("T2 emitter supports an element-level if only when the branch is one BufferStore")
        else_store = None
        if stmt.else_case is not None:
            else_store = self._branch_store(stmt.else_case)
            if else_store is None:
                raise EmitError("T2 emitter supports an element-level if only when both branches are one BufferStore")
            if not self._same_store_target(then_store, else_store):
                raise EmitError("T2 emitter cannot merge an element-level if/else that writes two different buffers")

        if not self._uses_loop_var(stmt.condition, [var for var, _ in loops]):
            condition = self._condition_value(stmt.condition)
            self.builder.if_begin(condition, stmt.else_case is not None)
            self._emit_store(loops, then_store)
            if else_store is not None:
                self.builder.else_begin()
                self._emit_store(loops, else_store)
            self.builder.if_end()
            return

        if else_store is None:
            previous = tirx.BufferLoad(then_store.buffer, list(then_store.indices))
            value = tirx.Select(stmt.condition, then_store.value, previous)
        else:
            value = tirx.Select(stmt.condition, then_store.value, else_store.value)
        self._emit_store(loops, tirx.BufferStore(then_store.buffer, value, list(then_store.indices)))

    @staticmethod
    def _call_name(call: tirx.Call) -> str:
        name = call.op.name
        if name in _UNARY_CALLS:
            return name
        if ("call_pure_extern" in name or "call_extern" in name) and call.args and isinstance(call.args[0], tirx.StringImm):
            return call.args[0].value
        return name

    @staticmethod
    def _call_operands(call: tirx.Call) -> list[Any]:
        name = call.op.name
        if "call_pure_extern" in name or "call_extern" in name:
            return list(call.args[1:])
        return list(call.args)

    def _classify_unary(self, value: Any):
        """Return ``(op, operand)`` for a unary store value, else ``None``."""

        if isinstance(value, tirx.Call):
            op = _UNARY_CALLS.get(self._call_name(value))
            operands = self._call_operands(value)
            if op is not None and len(operands) == 1:
                return op, operands[0]
            return None
        # rsqrt is legalized to 1 / sqrt(x) before the backend pipeline.
        if (
            isinstance(value, tirx.Div)
            and isinstance(value.a, tirx.FloatImm)
            and float(value.a.value) == 1.0
            and isinstance(value.b, tirx.Call)
        ):
            operands = self._call_operands(value.b)
            if self._call_name(value.b) in _SQRT_CALLS and len(operands) == 1:
                return "rsqrt", operands[0]
        return None

    def _same_loop_index(self, left: Any, right: Any) -> bool:
        """Whether two spellings denote the same loop-axis value.

        TVM rewrites a unit-extent ``T.Parallel`` loop variable to the constant 0 in
        the body while keeping the loop, so the store may name the variable while
        its loads name 0. Both address the same axis, whose only value is 0.
        """

        if left is right:
            return True
        if isinstance(left, tirx.IntImm) and isinstance(right, tirx.IntImm):
            return int(left.value) == int(right.value)
        if isinstance(left, tirx.IntImm) and int(left.value) == 0:
            return any(right.same_as(unit) for unit in self._unit_loop_vars)
        if isinstance(right, tirx.IntImm) and int(right.value) == 0:
            return any(left.same_as(unit) for unit in self._unit_loop_vars)
        if isinstance(left, tirx.Var) and isinstance(right, tirx.Var):
            return left.same_as(right)
        return False

    def _loop_position(self, loop_vars: list[Any], index: Any) -> int | None:
        """The axis *index* addresses, or None when it is not a loop variable.

        An index spelled as an affine expression that folds to ``1 * loop_var`` is
        the loop variable too: a serial loop token inside the index (``g * 16 + j``
        with ``g`` unrolled) leaves a composite node that is not the bare ``Var``.
        Only a zero constant qualifies, so the index still names the whole axis.
        """

        for position, loop_var in enumerate(loop_vars):
            if self._same_loop_index(index, loop_var):
                return position
        if isinstance(index, (tirx.IntImm, tirx.Var)):
            return None
        parsed = self._affine_terms(index)
        if parsed is None or parsed[0] != 0 or len(parsed[1]) != 1:
            return None
        var, coefficient = parsed[1][0]
        if coefficient != 1:
            return None
        for position, loop_var in enumerate(loop_vars):
            if var.same_as(loop_var):
                return position
        return None

    @staticmethod
    def _row_major_strides(shape: list[int]) -> list[int]:
        strides = [0] * len(shape)
        running = 1
        for axis in range(len(shape) - 1, -1, -1):
            strides[axis] = running
            running *= shape[axis]
        return strides

    def _affine_terms(self, expr: Any):
        """Split an index into constant + sum(coefficient * var), or None.

        A serial loop that is currently being unrolled has a compile-time value,
        so an index naming it folds to a constant. That is what lets a parallel
        nest live inside a serial loop (top-k's per-slot column writes).
        """

        if isinstance(expr, tirx.IntImm):
            return int(expr.value), []
        if isinstance(expr, tirx.Var):
            folded = self._loop_consts.get(expr)
            if folded is not None:
                return folded, []
            return 0, [(expr, 1)]
        if isinstance(expr, (tirx.Add, tirx.Sub)):
            left = self._affine_terms(expr.a)
            right = self._affine_terms(expr.b)
            if left is None or right is None:
                return None
            sign = 1 if isinstance(expr, tirx.Add) else -1
            terms = list(left[1])
            terms += [(var, sign * coefficient) for var, coefficient in right[1]]
            return left[0] + sign * right[0], terms
        if isinstance(expr, tirx.Mul):
            for side, other in ((expr.a, expr.b), (expr.b, expr.a)):
                if isinstance(side, tirx.IntImm):
                    parsed = self._affine_terms(other)
                    if parsed is None:
                        continue
                    value = int(side.value)
                    return parsed[0] * value, [(var, coefficient * value) for var, coefficient in parsed[1]]
        return None

    def _affine_axis(self, index: Any, loop_vars: list[Any]):
        """Return ``(position, stride, offset)`` for an affine loop index, else None.

        A unit-extent loop variable is spelled as the constant 0 in the body, so a
        constant 0 index names that axis with an arbitrary stride (the extent is 1).
        """
        parsed = self._affine_terms(index)
        if parsed is None:
            return None
        constant, terms = parsed
        if not terms:
            # A constant index addresses no loop axis; the caller drops it when the
            # buffer axis has extent one.
            return None
        if len(terms) != 1:
            return None
        var, coefficient = terms[0]
        if coefficient < 1 or constant < 0:
            return None
        position = next((p for p, loop_var in enumerate(loop_vars) if var.same_as(loop_var)), None)
        if position is None:
            return None
        return position, coefficient, constant

    def _loop_extent_of(self, position: int) -> int:
        if position < len(self._loop_extents):
            return self._loop_extents[position]
        return 0

    def _active_axes(self, loop_vars: list[Any]) -> list[int]:
        """The loop positions that carry more than one value."""

        if len(self._loop_extents) != len(loop_vars):
            return list(range(len(loop_vars)))
        return [position for position, extent in enumerate(self._loop_extents) if extent != 1]

    def _buffer_axis_of(self, indices: Any, buffer_shape: list[int], position: int) -> int | None:
        """The buffer axis a loop position addresses, counting only the active axes."""

        active = []
        for axis, index in enumerate(indices):
            terms = self._affine_terms(index)
            if (terms is not None and terms[1]) or buffer_shape[axis] != 1:
                active.append(axis)
        active = [axis for axis in active if buffer_shape[axis] != 1]
        if position >= len(active):
            return None
        return active[position]

    def _affine_axes(self, indices: Any, buffer_shape: list[int], loop_vars: list[Any]):
        """The affine map of a full-rank index list, dropping unit buffer axes.

        A leading or middle axis of extent one is addressed by the constant 0; it
        contributes no stride and no output axis, so a ``[1, H, W]`` buffer can be
        written from a two-axis parallel loop.
        """

        axes = []
        fixed = 0
        strides = self._row_major_strides(buffer_shape)
        for axis, index in enumerate(indices):
            parsed = self._affine_axis(index, loop_vars)
            if parsed is not None:
                position, coefficient, constant = parsed
                if self._loop_extent_of(position) == 1:
                    # The axis holds one value, so it is always 0: the index reduces to
                    # its constant part.
                    fixed += constant * strides[axis]
                    continue
                axes.append((*parsed, axis))
                continue
            terms = self._affine_terms(index)
            if terms is not None and not terms[1]:
                # A constant index names one position of this axis: it carries the
                # offset and takes no loop axis, whether the axis holds one value or a
                # whole plane (a degenerate pooled axis addresses offset 0).
                if terms[0] >= buffer_shape[axis]:
                    return None
                fixed += terms[0] * strides[axis]
                continue
            if terms is not None and len(terms[1]) == 1:
                # A loop axis of extent one is spelled as its variable in an index of
                # the form `c + 1*k` only when TVM kept it; the position must be a real
                # loop axis, and a unit one moves nothing.
                var, coefficient = terms[1][0]
                if coefficient == 1 and terms[0] == 0:
                    position = next(
                        (p for p, loop_var in enumerate(loop_vars) if var.same_as(loop_var)),
                        None,
                    )
                    if position is not None and self._loop_extent_of(position) == 1:
                        continue
            return None
        return axes, fixed

    def _affine_descriptor(self, operand: Any, loop_vars: list[Any]):
        """The affine descriptor of a load, or None when an index is not affine."""

        handle = self.buffers.get(operand.buffer)
        if handle is None:
            raise EmitError(f"T2 emitter has no value for buffer {operand.buffer.name!r}")
        buffer_shape = self._shape(operand.buffer)
        parsed = self._affine_axes(operand.indices, buffer_shape, loop_vars)
        if parsed is None:
            return None
        affine, fixed = parsed
        return (
            "affine",
            handle,
            tuple(item[0] for item in affine),
            tuple(item[1] for item in affine),
            tuple(item[2] for item in affine),
            tuple(item[3] for item in affine),
            fixed,
            buffer_shape,
            self._dtype(operand.buffer.dtype),
        )

    def _operand_shape_mismatch(self, operand: Any, classified: Any, shape: list[int]) -> bool:
        """Whether the load's buffer is not the tile the classification assumes."""

        buffer_shape = list(self._shape(operand.buffer))
        kind = classified[0]
        if kind == "full":
            return buffer_shape != list(shape)
        if kind == "inner":
            return buffer_shape != list(shape[len(shape) - len(buffer_shape) :])
        if kind == "outer":
            return buffer_shape != list(shape[: len(buffer_shape)])
        if kind in ("general", "axes"):
            positions = classified[2]
            return buffer_shape != [shape[position] for position in positions]
        return False

    def _materialize_affine(self, operand: Any, shape: list[int], dtype: str):
        """Gather a strided SPM operand into a contiguous tile.

        ``x[i, 2*j]``, ``x[i, j + half]`` and ``x[i*s + dh, j]`` name elements a
        row-major tile cannot address directly; one gather-scatter descriptor copies
        them into the tile shape the elementwise lowering consumes.
        """

        (
            _,
            handle,
            positions,
            coefficients,
            constants,
            axes,
            fixed,
            buffer_shape,
            source_dtype,
        ) = operand
        buffer_strides = self._row_major_strides(buffer_shape)
        # A rank mismatch between the map and the tile means the source carries fixed
        # axes; their start offset is folded in below through `constants` only when
        # the descriptor kept them, so re-derive it from the operand here.
        # The tile has the shape of the parallel loops (unit axes included), so the
        # elementwise lowering sees the same rank it indexes.
        extents = list(shape)
        if len(self._loop_extents) == len(shape):
            # The tile speaks the loop nest's shape; a unit loop axis is part of it.
            extents = list(shape)
        src_strides = [0] * len(extents)
        offset = fixed
        for position, coefficient, constant, axis in zip(positions, coefficients, constants, axes, strict=True):
            src_strides[position] = coefficient * buffer_strides[axis]
            offset += constant * buffer_strides[axis]
            reach = constant + coefficient * (extents[position] - 1)
            if reach >= buffer_shape[axis]:
                raise EmitError(f"affine operand reads past buffer axis {axis}: {reach} >= {buffer_shape[axis]}")
        packed = self._row_major_strides(extents)
        temp = self.builder.alloc(extents, source_dtype, "shared", _ALIGNMENT, _LAYOUT)
        # Prefer a Parallel-body SPM image of this buffer when present, so an
        # affine gather after an identity global store does not re-read DDR.
        gather_src = self._staged_from.get(handle, handle)
        self.builder.copy_region(
            gather_src,
            temp,
            self.builder.index_linear(offset, []),
            self.builder.index_linear(0, []),
            extents,
            src_strides,
            packed,
            _LAYOUT,
        )
        if source_dtype != dtype:
            # The consumer wants a wider element type; the gather stays in the source
            # dtype and one elementwise pass widens it.
            widened = self.builder.alloc(extents, dtype, "shared", _ALIGNMENT, _LAYOUT)
            self.builder.elementwise([temp], widened, "add", "scalar", 0.0)
            return ("full", widened)
        return ("full", temp)

    def _emit_store(self, loops: list[Any], store: tirx.BufferStore) -> None:
        loop_vars = [var for var, _ in loops]
        loop_extents = [self._static_extent_value(extent, "parallel loop extent") for _, extent in loops]
        indices_match = len(store.indices) == len(loop_vars) and all(
            self._same_loop_index(index, var) for index, var in zip(store.indices, loop_vars, strict=True)
        )
        buffer_shape = self._shape(store.buffer)
        # The identity store writes the whole buffer, so the loop nest has to
        # cover every axis; a buffer with an extra axis (a row of a wider
        # matrix) goes through the affine store instead.
        identity = indices_match and list(buffer_shape) == loop_extents
        if not identity:
            parsed = self._affine_axes(store.indices, buffer_shape, loop_vars)
            if parsed is not None:
                affine, fixed = parsed
                positions = [item[0] for item in affine]
                active = self._active_axes(loop_vars)
                # A loop axis of extent one may still be named by the affine map (TVM
                # spells it as 0); it moves nothing, so the map need only cover the
                # active axes.
                if all(position in positions for position in active) and len(set(positions)) == len(positions):
                    self._emit_affine_store(loops, store, affine, fixed)
                    return
            raise EmitError(
                "T2 emitter requires the elementwise output indices to be the parallel "
                f"loop variables in order; got {[str(index) for index in store.indices]} "
                f"over {[str(var) for var in loop_vars]}"
            )
        declared = self.buffers.get(store.buffer)
        if declared is None:
            raise EmitError(f"T2 emitter has no value for buffer {store.buffer.name!r}")
        shape = self._shape(store.buffer)
        dtype = self._dtype(store.buffer.dtype)
        # A blocked accumulator is elementwise-order preserving, so the
        # epilogue computes into a temp and one channel transform converts it
        # back to row-major (K88).
        blocked = self._reads_blocked_accum(store.value)
        # CT vector ops only address SPM. Global kernel parameters used as the
        # Parallel store destination (GPU-style ``C[i] = A[i] + B[i]``) are
        # staged through a shared tile; inputs are staged by
        # ``_stage_non_shared``. Explicit ``alloc_shared`` outputs stay as-is.
        stage_output = self._memory_space(store.buffer) != "shared"
        output = self._new_temp(shape, dtype) if (blocked or stage_output) else declared
        self._emit_store_value(loop_vars, store, output, shape, dtype)
        if blocked:
            self.builder.copy(output, declared, _BLOCKED_LAYOUT)
            # Channel transform rewrote the tile; drop any prior SPM image.
            self._staged_from.pop(declared, None)
        elif stage_output:
            self.builder.copy(output, declared, _LAYOUT)
            # Publish the result tile so a later store in this Parallel body
            # can read C without another DDR→SPM round trip (alias / multi-store).
            self._staged_from[declared] = output
        else:
            # In-place shared store: the declared buffer is the live image.
            self._staged_from[declared] = output

    def _emit_affine_store(self, loops: list[Any], store: tirx.BufferStore, affine: list, fixed: int = 0) -> None:
        """Store an elementwise result at strided SPM offsets.

        The expression is evaluated into a contiguous tile, then one gather-scatter
        descriptor writes it to the affine positions (RoPE's interleaved output, a
        pooling window's strided rows).
        """

        loop_vars = [var for var, _ in loops]
        loop_extents = [self._static_extent_value(extent, "parallel loop extent") for _, extent in loops]
        declared = self.buffers.get(store.buffer)
        # A constant index pins a buffer axis that no loop walks; the tile
        # written before the gather carries a unit axis there. The affine map
        # already reports the loop position of each moving axis, and an output
        # axis a loop does not walk stays unit.
        axes_of_loops = {position for position, *_ in affine}
        extents = [loop_extents[position] if position in axes_of_loops else 1 for position in range(len(store.indices))]
        if declared is None:
            raise EmitError(f"T2 emitter has no value for buffer {store.buffer.name!r}")
        buffer_shape = self._shape(store.buffer)
        dtype = self._dtype(store.buffer.dtype)
        if self._reads_blocked_accum(store.value):
            raise EmitError("an affine store of a blocked accumulator is not supported")
        temp = self.builder.alloc(extents, dtype, "shared", _ALIGNMENT, _LAYOUT)
        if isinstance(store.value, tirx.BufferLoad):
            info = self._eval_operand(store.value, loop_vars, extents, dtype)
            value = info[1] if info[0] == "full" else self._as_full(info, extents, dtype)
            self.builder.elementwise([value], temp, "add", "scalar", 0.0)
        else:
            self._emit_store_value(loop_vars, store, temp, extents, dtype)
        buffer_strides = self._row_major_strides(buffer_shape)
        # One stride entry per extent, i.e. per buffer axis.
        dst_strides = [0] * len(extents)
        offset = fixed
        for position, coefficient, constant, axis in affine:
            dst_strides[position] = coefficient * buffer_strides[axis]
            offset += constant * buffer_strides[axis]
            # The extent belongs to the loop *position*, not to the buffer
            # axis: they differ whenever the store names a sub-block.
            reach = constant + coefficient * (extents[position] - 1)
            if reach >= buffer_shape[axis]:
                raise EmitError(f"affine store writes past buffer axis {axis}: {reach} >= {buffer_shape[axis]}")
        packed = self._row_major_strides(extents)
        self.builder.copy_region(
            temp,
            declared,
            self.builder.index_linear(0, []),
            self.builder.index_linear(offset, []),
            extents,
            packed,
            dst_strides,
            _LAYOUT,
        )
        # A partial/affine write leaves the full-buffer SPM image stale.
        self._staged_from.pop(declared, None)

    def _static_extent_value(self, extent: Any, what: str) -> int:
        if not isinstance(extent, tirx.IntImm):
            raise EmitError(f"T2 emitter requires a constant {what}, got {extent}")
        return int(extent.value)

    def _reads_blocked_accum(self, expr: Any) -> bool:
        if isinstance(expr, tirx.BufferLoad):
            return expr.buffer in self._blocked_accum
        return any(self._reads_blocked_accum(child) for child in self._expr_children(expr))

    def _emit_store_value(self, loop_vars: list[Any], store: tirx.BufferStore, output: int, shape: list[int], dtype: str) -> None:
        expr = store.value
        if isinstance(expr, tirx.BufferLoad):
            # An f32 store of an f32 load loses its cast in the frontend, so the
            # value is a bare load. It is an elementwise copy of the whole tile, or a
            # gather when the load is strided.
            identity = len(expr.indices) == len(loop_vars) and all(
                self._same_loop_index(index, var) for index, var in zip(expr.indices, loop_vars, strict=True)
            )
            if not identity:
                info = self._eval_operand(expr, loop_vars, shape, dtype)
                value = info[1] if info[0] == "full" else self._as_full(info, shape, dtype)
                self.builder.elementwise([value], output, "add", "scalar", 0.0)
                return
            handle = self.buffers.get(expr.buffer)
            if handle is None:
                raise EmitError(f"T2 emitter has no value for buffer {expr.buffer.name!r}")
            # The plain copy only works when the load fills the destination
            # exactly; an output with more axes (a column of a wider buffer) is
            # a broadcast, so it takes the elementwise path above.
            if len(shape) != len(self._shape(expr.buffer)):
                value = self._as_full(("full", handle), shape, dtype)
                self.builder.elementwise([value], output, "add", "scalar", 0.0)
                return
            # Prefer a cached SPM image (P2 cross-Parallel reuse); otherwise
            # DMA from the declared buffer and publish the result tile as the
            # source's live image when the source was global.
            staged = self._staged_from.get(handle)
            if staged is not None:
                self.builder.copy(staged, output, _LAYOUT)
            else:
                self.builder.copy(handle, output, _LAYOUT)
                if self._memory_space(expr.buffer) != "shared":
                    self._staged_from[handle] = output
            return
        self._reusable_temps = {}
        self._store_reads = set()
        self._collect_reads(expr, self._store_reads)

        if isinstance(expr, tirx.Var):
            # A parallel loop index stored on its own builds the lane ramp, which an
            # index table (a route id per slot) needs. The store converts it to the
            # buffer's dtype.
            info = self._eval_operand(expr, loop_vars, shape, dtype)
            value = info[1] if info[0] == "full" else self._as_full(info, shape, dtype)
            self.builder.elementwise([value], output, "add", "scalar", 0.0)
            return

        if isinstance(expr, tirx.Cast) and dtype in ("i8", "i32", "f16", "bf16") and str(expr.dtype) == str(store.buffer.dtype):
            # Requantization: evaluate the enclosed expression in f32 and let
            # the elementwise lowering convert the result back (integer
            # truncation/saturation or float narrowing).
            self._emit_f32_through(expr.value, loop_vars, shape, output)
            return

        if type(expr) in _COMPARE_OPS:
            # A comparison stored on its own has the same shape: compute the
            # f32 mask and let the store dtype convert it.
            self._emit_f32_through(expr, loop_vars, shape, output)
            return

        if self._match_select(expr) is not None:
            # A select root evaluates in f32; the store narrows it.
            self._emit_f32_through(expr, loop_vars, shape, output)
            return

        if isinstance(expr, tirx.Cast) and str(expr.dtype) == str(store.buffer.dtype):
            # A widening cast (f16/bf16 -> f32) or an identity cast stored on its own.
            # The elementwise lowering widens the narrow operand into the f32 buffer,
            # as it does for an f32 expression fed by a narrow operand.
            evaluated = self._eval_operand(expr.value, loop_vars, shape, dtype)
            value = evaluated[1] if evaluated[0] == "full" else self._as_full(evaluated, shape, dtype)
            self.builder.elementwise([value], output, "add", "scalar", 0.0)
            return

        sigmoid_operand = self._match_legalized_sigmoid(expr)
        if sigmoid_operand is not None:
            value = self._eval_full_operand(sigmoid_operand, loop_vars, shape, dtype, "sigmoid")
            self._emit_sigmoid(value, output)
            return

        if self._is_sigmoid_call(expr):
            value = self._eval_full_operand(self._call_operands(expr)[0], loop_vars, shape, dtype, "sigmoid")
            self._emit_sigmoid(value, output)
            return

        unary = self._classify_unary(expr)
        if unary is not None:
            op, operand = unary
            if op in _CONVERT_UNARY:
                # The conversion core is f32-only; the store narrows the result.
                value = self._eval_full_operand(operand, loop_vars, shape, "f32", f"unary {op}")
                if str(operand.dtype) != "float32":
                    widened = self._new_temp(shape, "f32")
                    self.builder.elementwise([value], widened, "add", "scalar", 0.0)
                    value = widened
                temp = self._new_temp(shape, "f32")
                self.builder.unary(value, temp, op)
                self.builder.elementwise([temp], output, "add", "scalar", 0.0)
                return
            value = self._eval_full_operand(operand, loop_vars, shape, dtype, f"unary {op}")
            self.builder.unary(value, output, op)
            return

        op = _ELEMENTWISE_OPS.get(type(expr))
        if op is None:
            detail = f" ({self._call_name(expr)})" if isinstance(expr, tirx.Call) else ""
            raise EmitError(f"T2 emitter does not support elementwise expression {type(expr).__name__}{detail}")
        self._emit_binary(
            op,
            self._eval_operand(expr.a, loop_vars, shape, dtype),
            self._eval_operand(expr.b, loop_vars, shape, dtype),
            output,
            shape,
            dtype,
        )

    def _emit_f32_through(self, expr: Any, loop_vars: list[Any], shape: list[int], output: int) -> None:
        """Evaluate *expr* in f32 and write it into *output* with a conversion store."""

        evaluated = self._eval_operand(expr, loop_vars, shape, "f32")
        value = evaluated[1] if evaluated[0] == "full" else self._as_full(evaluated, shape, "f32")
        self.builder.elementwise([value], output, "add", "scalar", 0.0)

    def _eval_full_operand(self, expr: Any, loop_vars: list[Any], shape: list[int], dtype: str, context: str) -> int:
        """Evaluate an operand that must be full-shape (no broadcast)."""

        result = self._eval_operand(expr, loop_vars, shape, dtype)
        if result[0] != "full":
            raise EmitError(f"T2 emitter requires a full-shape input for {context}, got {result[0]!r}")
        return result[1]

    def _eval_operand(self, expr: Any, loop_vars: list[Any], shape: list[int], dtype: str):
        """Return ``(kind, payload)`` for one expression-tree node.

        Buffer loads keep their full/inner/outer shape class. Arithmetic and
        unary nodes are materialized into full-shape SPM temporaries so the
        existing single-operation xta lowering can consume them.
        """

        if isinstance(expr, (tirx.FloatImm, tirx.IntImm)):
            return ("scalar", float(expr.value))
        if isinstance(expr, tirx.Var):
            return self._loop_index_operand(expr, loop_vars)
        if isinstance(expr, tirx.BufferLoad):
            classified = self._classify_elementwise_operand(expr, loop_vars)
            if classified[0] == "affine":
                return self._materialize_affine(classified, shape, dtype)
            if self._operand_shape_mismatch(expr, classified, shape):
                descriptor = self._affine_descriptor(expr, loop_vars)
                if descriptor is None:
                    raise EmitError("T2 emitter requires a whole-tile operand, or an affine index expression for a sub-block")
                return self._materialize_affine(descriptor, shape, dtype)
            return self._stage_non_shared(expr, classified)
        if isinstance(expr, tirx.Cast):
            cast_dtype = str(expr.dtype)
            if cast_dtype == "float32":
                if type(expr.value) in _COMPARE_OPS:
                    # A comparison already materializes the f32 1.0/0.0 mask,
                    # so a cast to f32 is the mask itself.
                    return self._eval_operand(expr.value, loop_vars, shape, "f32")
                inner_dtype = self._dtype(expr.value.dtype)
                evaluated = self._eval_operand(
                    expr.value,
                    loop_vars,
                    shape,
                    inner_dtype if inner_dtype in ("f16", "bf16") else dtype,
                )
                if evaluated[0] != "full":
                    # A broadcast operand is widened by the consuming op's
                    # lowering (it converts narrow inputs into f32 shadows).
                    return evaluated
                if inner_dtype in ("f16", "bf16"):
                    # A widening cast (for example inside TVM's bf16 sigmoid
                    # legalization): evaluate in the narrow dtype and convert
                    # the result into an f32 shadow.
                    temp = self._new_temp(shape, "f32")
                    self.builder.elementwise([evaluated[1]], temp, "add", "scalar", 0.0)
                    return ("full", temp)
                # int8/int32 -> f32 dequant: the lowering converts the integer
                # input into a reserved f32 shadow before the vector op.
                return evaluated
            if cast_dtype in ("int8", "int32") and str(expr.value.dtype) in ("int8", "int32"):
                # A same-kind integer cast is a width promotion the comparison
                # does not need: the lowering converts the narrow operand.
                return self._eval_operand(expr.value, loop_vars, shape, dtype)
            if cast_dtype in ("float16", "bfloat16"):
                # A nested narrowing cast (for example TVM's bf16 sigmoid
                # legalization): evaluate in f32 and narrow with a conversion
                # store, like the root requantization path.
                evaluated = self._eval_operand(expr.value, loop_vars, shape, "f32")
                value = evaluated[1] if evaluated[0] == "full" else self._as_full(evaluated, shape, "f32")
                temp = self._new_temp(shape, self._dtype(expr.dtype))
                self.builder.elementwise([value], temp, "add", "scalar", 0.0)
                return ("full", temp)
            raise EmitError(
                f"T2 emitter supports only integer-to-float32 and float narrowing casts in elementwise expressions, got {cast_dtype}"
            )

        select = self._match_select(expr)
        if select is not None:
            condition, true_value, false_value = select
            mask = self._mask_operand(condition, loop_vars, shape)
            true_info = self._eval_operand(true_value, loop_vars, shape, "f32")
            false_info = self._eval_operand(false_value, loop_vars, shape, "f32")
            true_full = self._as_f32_tile(true_info, true_value, shape)
            false_full = self._as_f32_tile(false_info, false_value, shape)
            # The lowering writes the false value into the output before the
            # masked move reads the true value and the mask, so the output must
            # not alias any of the three inputs.
            temp = self._node_temp(shape, "f32", ())
            self.builder.select(mask, true_full, false_full, temp)
            return ("full", temp)

        predicate = self._nan_predicate(expr, loop_vars, shape)
        if predicate is not None:
            return predicate

        sigmoid_operand = self._match_legalized_sigmoid(expr)
        if sigmoid_operand is not None:
            evaluated = self._eval_operand(sigmoid_operand, loop_vars, shape, dtype)
            if evaluated[0] in _BROADCAST_KINDS:
                return self._apply_unary_on_broadcast("sigmoid", evaluated, dtype)
            if evaluated[0] != "full":
                raise EmitError("T2 emitter requires a full-shape input for sigmoid")
            temp = self._node_temp(shape, dtype, (evaluated,))
            self._emit_sigmoid(evaluated[1], temp)
            return ("full", temp)

        if self._is_sigmoid_call(expr):
            evaluated = self._eval_operand(self._call_operands(expr)[0], loop_vars, shape, dtype)
            if evaluated[0] in _BROADCAST_KINDS:
                return self._apply_unary_on_broadcast("sigmoid", evaluated, dtype)
            if evaluated[0] != "full":
                raise EmitError("T2 emitter requires a full-shape input for sigmoid")
            temp = self._node_temp(shape, dtype, (evaluated,))
            self._emit_sigmoid(evaluated[1], temp)
            return ("full", temp)

        unary = self._classify_unary(expr)
        if unary is not None:
            op, operand = unary
            value_dtype = "f32" if op in _CONVERT_UNARY else dtype
            evaluated = self._eval_operand(operand, loop_vars, shape, value_dtype)
            if op in _CONVERT_UNARY:
                if evaluated[0] != "full":
                    evaluated = ("full", self._as_full(evaluated, shape, "f32"))
                else:
                    evaluated = self._widen_f32(evaluated, operand, shape)
            if evaluated[0] in _BROADCAST_KINDS:
                return self._apply_unary_on_broadcast(op, evaluated, value_dtype)
            if evaluated[0] != "full":
                raise EmitError(f"T2 emitter requires a full-shape input for unary {op}")
            temp = self._node_temp(shape, value_dtype, (evaluated,))
            self.builder.unary(evaluated[1], temp, op)
            return ("full", temp)

        compare = _COMPARE_OPS.get(type(expr))
        if compare is not None:
            # The hardware relation writes 1.0 / 0.0 in f32; the caller's
            # store path narrows or requantizes the mask.
            lhs = self._eval_operand(expr.a, loop_vars, shape, "f32")
            rhs = self._eval_operand(expr.b, loop_vars, shape, "f32")
            temp = self._node_temp(shape, "f32", (lhs, rhs))
            self._emit_binary(compare, lhs, rhs, temp, shape, "f32")
            return ("full", temp)

        op = _ELEMENTWISE_OPS.get(type(expr))
        if op is not None:
            lhs = self._eval_operand(expr.a, loop_vars, shape, dtype)
            rhs = self._eval_operand(expr.b, loop_vars, shape, dtype)
            scaled = self._try_broadcast_scalar(op, lhs, rhs, dtype)
            if scaled is not None:
                return scaled
            temp = self._node_temp(shape, dtype, (lhs, rhs))
            self._emit_binary(op, lhs, rhs, temp, shape, dtype)
            return ("full", temp)

        detail = f" ({self._call_name(expr)})" if isinstance(expr, tirx.Call) else ""
        raise EmitError(f"T2 emitter does not support elementwise expression {type(expr).__name__}{detail}")

    @staticmethod
    def _match_select(expr: Any):
        """Return (condition, true_value, false_value) for a select node, else None."""

        if isinstance(expr, tirx.Select):
            return expr.condition, expr.true_value, expr.false_value
        if isinstance(expr, tirx.Call) and len(expr.args) == 3:
            name = expr.op.name
            if name in ("tir.if_then_else", "tirx.if_then_else"):
                return expr.args[0], expr.args[1], expr.args[2]
        return None

    def _as_f32_tile(self, info: Any, expr: Any, shape: list[int]) -> int:
        """A full-shape f32 buffer for a select branch, widening narrow data."""

        if info[0] != "full":
            return self._as_full(info, shape, "f32")
        if str(expr.dtype) == "float32":
            return info[1]
        temp = self._new_temp(shape, "f32")
        self.builder.elementwise([info[1]], temp, "add", "scalar", 0.0)
        return temp

    def _widen_f32(self, info: Any, expr: Any, shape: list[int]) -> Any:
        """A full-shape f32 operand, widening a full f16/bf16 buffer."""

        if info[0] != "full" or str(expr.dtype) == "float32":
            return info
        temp = self._new_temp(shape, "f32")
        self.builder.elementwise([info[1]], temp, "add", "scalar", 0.0)
        return ("full", temp)

    def _mask_operand(self, condition: Any, loop_vars: list[Any], shape: list[int]) -> int:
        """The f32 0/1 mask for a select condition."""

        predicate = type(condition) in _COMPARE_OPS or (isinstance(condition, tirx.Call) and self._call_name(condition) == "tirx.isnan")
        value = self._eval_operand(condition, loop_vars, shape, "f32")
        if value[0] != "full":
            value = ("full", self._as_full(value, shape, "f32"))
        if predicate:
            return value[1]
        # A bool/int8 condition holds 0/1; the elementwise lowering widens it.
        mask = self._new_temp(shape, "f32")
        self.builder.elementwise([value[1]], mask, "add", "scalar", 0.0)
        return mask

    def _nan_predicate(self, expr: Any, loop_vars: list[Any], shape: list[int]):
        """Lower ``T.isnan`` / ``T.isfinite`` to the relation instructions.

        ``isnan(x)`` is ``x != x``; ``isfinite(x)`` is ``|x| < inf`` (false for
        NaN and for both infinities). The comparisons write the same f32 0/1
        mask as any other relation, so the caller's store converts it.
        """

        if not isinstance(expr, tirx.Call):
            return None
        name = self._call_name(expr)
        if name not in ("tirx.isnan", "tirx.isfinite", "isnan", "isfinite"):
            return None
        operands = self._call_operands(expr)
        if len(operands) != 1:
            return None
        value = self._eval_operand(operands[0], loop_vars, shape, "f32")
        if value[0] != "full":
            return None
        if "isnan" in name:
            temp = self._node_temp(shape, "f32", (value,))
            self._emit_binary("ne", value, value, temp, shape, "f32")
            return ("full", temp)
        absolute = self._node_temp(shape, "f32", (value,))
        self.builder.unary(value[1], absolute, "abs")
        temp = self._node_temp(shape, "f32", (("full", absolute),))
        self._emit_binary("lt", ("full", absolute), ("scalar", float("inf")), temp, shape, "f32")
        return ("full", temp)

    def _apply_unary_on_broadcast(self, op: str, operand: Any, dtype: str):
        """Apply a unary op to a broadcast operand in its own shape (K16)."""

        small_shape = list(operand[3])
        small = self._small_temp(small_shape, dtype)
        self.builder.unary(operand[1], small, op)
        return (operand[0], small, operand[2], operand[3])

    def _try_broadcast_scalar(self, op: str, lhs: Any, rhs: Any, dtype: str):
        """Scale a broadcast operand in its own shape (K16).

        ``a[i] * 2`` over ``[i, j]`` otherwise materializes ``a[i]`` to the
        full output shape with a zero fill plus a broadcast add. Applying the
        scalar operation to the small operand avoids those full-shape passes
        and keeps the result a broadcast operand for the parent node.
        """

        kinds = {lhs[0], rhs[0]}
        if "scalar" not in kinds or len(kinds) != 2:
            return None
        broadcast = lhs if lhs[0] != "scalar" else rhs
        if broadcast[0] not in _BROADCAST_KINDS:
            return None
        scalar = rhs[1] if lhs[0] != "scalar" else lhs[1]
        small_shape = list(broadcast[3])
        small = self._small_temp(small_shape, dtype)
        left = ("scalar", scalar) if lhs[0] == "scalar" else ("full", broadcast[1])
        right = ("scalar", scalar) if rhs[0] == "scalar" else ("full", broadcast[1])
        self._emit_binary(op, left, right, small, small_shape, dtype)
        return (broadcast[0], small, broadcast[2], broadcast[3])

    def _is_sigmoid_call(self, value: Any) -> bool:
        """Return whether ``value`` is a sigmoid call the emitter expands.

        TVM legalizes ``tirx.sigmoid`` to ``1 / (1 + exp(-x))`` before the
        backend pipeline, but direct emitter tests see the intrinsic itself.
        Both forms lower to the single hardware ``sigmoid`` op (K76).
        """

        if not isinstance(value, tirx.Call):
            return False
        return self._call_name(value) in _SIGMOID_CALLS and len(self._call_operands(value)) == 1

    def _emit_sigmoid(self, value: int, output: int) -> None:
        """Emit the single hardware activation sigmoid."""

        self.builder.unary(value, output, "sigmoid")

    @staticmethod
    def _is_one(value: Any) -> bool:
        return isinstance(value, tirx.FloatImm) and float(value.value) == 1.0

    @staticmethod
    def _strip_float_casts(value: Any) -> Any:
        """Remove f16/bf16/f32 casts around a legalized expression."""

        while isinstance(value, tirx.Cast) and str(value.dtype) in ("float16", "bfloat16", "float32"):
            value = value.value
        return value

    @classmethod
    def _negated_operand(cls, value: Any):
        """Return ``x`` for ``-x`` (``0 - x``, ``x * -1``, or ``-x``), else None."""

        if isinstance(value, tirx.Sub) and isinstance(value.a, tirx.FloatImm) and float(value.a.value) == 0.0:
            return value.b
        if isinstance(value, tirx.Mul):
            if isinstance(value.a, tirx.FloatImm) and float(value.a.value) == -1.0:
                return value.b
            if isinstance(value.b, tirx.FloatImm) and float(value.b.value) == -1.0:
                return value.a
        if isinstance(value, tirx.Call) and cls._call_name(value) in ("tirx.neg", "negf", "neg"):
            operands = cls._call_operands(value)
            if len(operands) == 1:
                return operands[0]
        return None

    def _match_legalized_sigmoid(self, expr: Any):
        """Return the operand of a legalized sigmoid, else None.

        TVM's default ``FLegalize`` rewrites ``tirx.sigmoid`` to
        ``1 / (1 + exp(-x))`` before the backend pipeline (and to the same
        composition wrapped in f16/bf16 casts for narrow dtypes). Recover the
        single hardware activation op instead of four CT instructions.
        """

        if not isinstance(expr, tirx.Div) or not self._is_one(expr.a):
            return None
        add = expr.b
        if not isinstance(add, tirx.Add):
            return None
        if self._is_one(add.a):
            exponent = add.b
        elif self._is_one(add.b):
            exponent = add.a
        else:
            return None
        exponent = self._strip_float_casts(exponent)
        if not isinstance(exponent, tirx.Call):
            return None
        if self._call_name(exponent) not in ("tirx.exp", "expf", "exp"):
            return None
        operands = self._call_operands(exponent)
        if len(operands) != 1:
            return None
        return self._negated_operand(self._strip_float_casts(operands[0]))

    def _as_full(self, operand: Any, shape: list[int], dtype: str) -> int:
        """Return a full-shape handle for a broadcast or scalar operand."""

        return self._to_full(operand, shape, dtype)

    def _to_full(self, operand: Any, shape: list[int], dtype: str, dest: int | None = None) -> int:
        """Return a full-shape handle for any operand kind (K82).

        When ``dest`` is given and the operand has to be materialized, the
        result is written there instead of into a fresh temporary. ``dest``
        must not be read by the store being lowered.
        """

        if operand[0] == "full":
            return operand[1]
        if operand[0] == "general":
            return self._materialize_broadcast_dimensions(operand, shape, dtype, dest)[1]
        target = dest if dest is not None else self._new_temp(shape, dtype)
        if operand[0] in ("inner", "outer"):
            self._expand_broadcast_into(operand, target, dtype)
        elif operand[0] == "axes":
            self.builder.fill(target, 0.0)
            self.builder.elementwise([target, operand[1]], target, "add", "axes", None, list(operand[2]))
        elif operand[0] == "scalar":
            self.builder.fill(target, operand[1])
        else:
            raise EmitError(f"T2 emitter cannot materialize operand kind {operand[0]!r} to full shape")
        return target

    def _expansion_dest(self, output: int, lhs: Any, rhs: Any) -> int | None:
        """Return the buffer a broadcast operand may expand into, if any (K82).

        The output is only reusable when the store does not read it and it is
        not one of the node's own operands: a K15 temporary selected as this
        node's output still holds the value being combined.
        """

        if output in self._store_reads:
            return None
        if any(operand[0] == "full" and operand[1] == output for operand in (lhs, rhs)):
            return None
        return output

    def _collect_reads(self, expr: Any, handles: set[int]) -> None:
        """Collect the buffer handles a store expression reads (K82)."""

        if isinstance(expr, tirx.BufferLoad):
            handle = self.buffers.get(expr.buffer)
            if handle is not None:
                handles.add(handle)
            return
        for child in self._expr_children(expr):
            self._collect_reads(child, handles)

    @classmethod
    def _expr_children(cls, expr: Any) -> tuple[Any, ...]:
        if isinstance(expr, (tirx.Add, tirx.Sub, tirx.Mul, tirx.Div, tirx.Max, tirx.Min)):
            return (expr.a, expr.b)
        if isinstance(expr, (tirx.EQ, tirx.NE, tirx.LT, tirx.LE, tirx.GT, tirx.GE)):
            return (expr.a, expr.b)
        if isinstance(expr, tirx.Select):
            return (expr.condition, expr.true_value, expr.false_value)
        if isinstance(expr, tirx.Cast):
            return (expr.value,)
        if isinstance(expr, tirx.Call):
            return tuple(cls._call_operands(expr))
        return ()

    def _emit_binary(self, op: str, lhs: Any, rhs: Any, output: int, shape: list[int], dtype: str) -> None:
        """Emit one binary operation into ``output``.

        The vector-scalar instructions always take the buffer as the left
        operand, so a scalar left operand of a non-commutative operation is
        rewritten with neg/recip: ``c - x`` becomes ``-x + c`` and ``c / x``
        becomes ``recip(x) * c``. A comparison is not rewritten; it swaps the
        operands and inverts the predicate instead.
        """

        if op in _COMPARE_SWAP:
            op, lhs, rhs = self._orient_compare(op, lhs, rhs)

        if lhs[0] == "scalar" and rhs[0] != "scalar" and op in ("sub", "div"):
            full = self._as_full(rhs, shape, dtype)
            unary_op = "neg" if op == "sub" else "recip"
            neutral = 0.0 if op == "sub" else 1.0
            if lhs[1] == neutral:
                self.builder.unary(full, output, unary_op)
                return
            temp = self._new_temp(shape, dtype)
            self.builder.unary(full, temp, unary_op)
            self.builder.elementwise([temp], output, "add" if op == "sub" else "mul", "scalar", lhs[1])
            return
        if op == "div" and dtype in ("f16", "bf16", "f32"):
            # The CT divider keeps about 10 mantissa bits (K79), so ``a / b`` is
            # lowered to ``a * recip(b)``. The reciprocal is accurate to the
            # dtype's rounding, and this is the same rewrite already used for a
            # scalar left operand.
            if rhs[0] == "scalar" and rhs[1] != 0.0:
                self._emit_binary("mul", lhs, ("scalar", 1.0 / rhs[1]), output, shape, dtype)
                return
            if rhs[0] != "scalar":
                recip = self._new_temp(shape, dtype)
                self.builder.unary(self._as_full(rhs, shape, dtype), recip, "recip")
                self._emit_binary("mul", lhs, ("full", recip), output, shape, dtype)
                return
        # K82: expand a broadcast operand into the output itself when the store
        # does not read that buffer and the output is not one of this node's
        # operands (a K15 in-place temporary would be zero-filled first).
        dest = self._expansion_dest(output, lhs, rhs)
        inputs, broadcast, scalar, axes = self._combine_operands(lhs, rhs, shape, dtype, op, dest)
        self.builder.elementwise(inputs, output, op, broadcast, scalar, axes or [])

    @staticmethod
    def _orient_compare(op: str, lhs: Any, rhs: Any):
        """Put the full-shape buffer first, inverting the predicate on a swap.

        A relation instruction reads a buffer as its first operand. When the
        left side is a scalar or a broadcast operand and the right side is
        full, evaluating ``b <op> a`` with the inverted predicate gives the
        same mask and avoids materializing the left side.
        """

        if rhs[0] == "full" and (lhs[0] == "scalar" or lhs[0] in _BROADCAST_KINDS):
            return _COMPARE_SWAP[op], rhs, lhs
        return op, lhs, rhs

    def _combine_operands(
        self,
        lhs: Any,
        rhs: Any,
        shape: list[int],
        dtype: str,
        op: str = "add",
        dest: int | None = None,
    ):
        """Combine two operands, materializing a broadcast-only side if needed.

        Scalar-on-broadcast and unary-on-broadcast are handled earlier (K16).
        A side that has to be expanded to full shape is written into ``dest``
        when the caller can spare it (K82); otherwise it gets a temporary.
        """

        if lhs[0] == "axes" or rhs[0] == "axes":
            return self._combine_axes_operand(lhs, rhs, shape, dtype, op, dest)
        if lhs[0] == "general":
            # The left side stays the left operand of the emitted instruction,
            # so it may expand directly into the output.
            lhs = self._materialize_broadcast_dimensions(lhs, shape, dtype, dest)
            dest = None
        if rhs[0] == "general":
            # A full-shape right operand is only consumed in place when the
            # operation is commutative or the left side is already full;
            # otherwise the output stays free for the left-side expansion.
            rhs_dest = dest if (op in _COMMUTATIVE_OPS or lhs[0] == "full") else None
            rhs = self._materialize_broadcast_dimensions(rhs, shape, dtype, rhs_dest)
            if rhs_dest is not None:
                dest = None
        try:
            inputs, broadcast, scalar = self._combine_elementwise_operands(lhs, rhs, op)
            return inputs, broadcast, scalar, None
        except EmitError:
            return self._combine_dual_broadcast(lhs, rhs, shape, dtype, op, dest)

    def _combine_dual_broadcast(
        self,
        lhs: Any,
        rhs: Any,
        shape: list[int],
        dtype: str,
        op: str,
        dest: int | None = None,
    ):
        """Combine the operands when no direct ``xta.elementwise`` form fits.

        The vector instructions always take the full-shape buffer on the left,
        so a non-commutative operation must expand its left operand and a
        commutative one expands the cheaper side (inner before outer, K82).
        """

        side, other = self._choose_expanded_side(lhs, rhs, op)
        full = ("full", self._to_full(side, shape, dtype, dest))
        inputs, broadcast, scalar = self._combine_elementwise_operands(full, other, op)
        return inputs, broadcast, scalar, None

    @staticmethod
    def _choose_expanded_side(lhs: Any, rhs: Any, op: str):
        """Return ``(side_to_expand, other_side)`` preserving the operand order."""

        if lhs[0] == "scalar" and rhs[0] == "scalar":
            raise EmitError("T2 emitter does not support a scalar-scalar elementwise operation")
        if op not in _COMMUTATIVE_OPS:
            # The expanded operand becomes the left input, so only the left
            # operand may be expanded without reversing the operation.
            return lhs, rhs
        if lhs[0] == "full":
            return rhs, lhs
        if rhs[0] == "full":
            return lhs, rhs
        lhs_cost = _BROADCAST_EXPAND_COST.get(lhs[0], len(_BROADCAST_EXPAND_COST))
        rhs_cost = _BROADCAST_EXPAND_COST.get(rhs[0], len(_BROADCAST_EXPAND_COST))
        return (rhs, lhs) if rhs_cost < lhs_cost else (lhs, rhs)

    def _combine_axes_operand(
        self,
        lhs: Any,
        rhs: Any,
        shape: list[int],
        dtype: str,
        op: str,
        dest: int | None = None,
    ):
        """Combine a non-contiguous broadcast operand with the other side.

        The lowering consumes one axes operand plus one full-shape operand. A
        scalar or a broadcast-only other side is materialized to a full-shape
        buffer first; two non-contiguous operands are not supported yet.
        """

        axes_side = lhs if lhs[0] == "axes" else rhs
        other = rhs if lhs[0] == "axes" else lhs
        if other[0] == "axes":
            raise EmitError(
                "T2 emitter supports one non-contiguous broadcast operand per operation; "
                "materialize the other operand with a full-shape temporary first"
            )
        if axes_side is lhs and op not in _COMMUTATIVE_OPS:
            # The axes form computes ``full op axes``, so an axes operand on
            # the left of a non-commutative operation would be silently
            # reversed. Materialize both sides and combine them in order.
            left = self._to_full(lhs, shape, dtype, dest)
            right = self._to_full(rhs, shape, dtype)
            return [left, right], "none", None, None
        other_full = self._to_full(other, shape, dtype, dest)
        return [other_full, axes_side[1]], "axes", None, list(axes_side[2])

    def _expand_broadcast_into(self, operand: Any, dst: int, dtype: str) -> None:
        """Expand an inner/outer broadcast operand into ``dst`` (K82).

        Filling the destination with zero and adding the operand is exactly the
        previous fill + add pair, but it needs no second full-shape buffer.
        """

        self.builder.fill(dst, 0.0)
        self.builder.elementwise([dst, operand[1]], dst, "add", operand[0], None)

    def _expand_broadcast(self, handle: int, shape: list[int], dtype: str, kind: str) -> int:
        dst = self._new_temp(shape, dtype)
        self._expand_broadcast_into((kind, handle), dst, dtype)
        return dst

    def _materialize_broadcast_dimensions(
        self,
        operand: Any,
        shape: list[int],
        dtype: str,
        dest: int | None = None,
    ):
        """Expand a middle-axis or contiguous multi-axis broadcast operand (K14).

        An inner broadcast can only prepend leading axes and an outer broadcast
        can only append trailing axes, so the operand's axes must be a
        contiguous ascending run of the output axes. The leading axes are added
        with one inner broadcast (the operand is the suffix) and the trailing
        axes with one outer broadcast (the expanded operand is the prefix). The
        final full-shape step can write into ``dest`` (K82).
        """

        _, handle, axes, buffer_shape = operand
        if list(axes) != list(range(axes[0], axes[0] + len(axes))):
            raise EmitError(
                f"T2 emitter supports middle-axis broadcast only when the indexed output axes "
                f"{list(axes)} form a contiguous ascending run; non-contiguous broadcasts require "
                "explicit materialization"
            )
        if [shape[axis] for axis in axes] != list(buffer_shape):
            raise EmitError("T2 emitter broadcast operand shape does not match the indexed output axes")
        current = handle
        if axes[0] > 0:
            current = self._expand_broadcast(current, list(shape[: axes[0]]) + list(buffer_shape), dtype, "inner")
        trailing = list(shape[axes[-1] + 1 :])
        if trailing:
            if dest is not None:
                self._expand_broadcast_into(("outer", current), dest, dtype)
                return ("full", dest)
            current = self._expand_broadcast(current, list(shape[: axes[-1] + 1]) + trailing, dtype, "outer")
        return ("full", current)

    def _new_temp(self, shape: list[int], dtype: str) -> int:
        return self.builder.alloc(shape, dtype, "shared", _ALIGNMENT, _LAYOUT)

    def _node_temp(self, shape: list[int], dtype: str, candidates: tuple[Any, ...]) -> int:
        """Return a temporary for one expression node, reusing a dead one.

        Each fused-expression node produces a value that its parent consumes
        exactly once, so a dead temporary can be the next node's in-place
        output (K15). User buffers are never candidates.
        """

        key = (tuple(shape), dtype)
        temp = None
        for operand in candidates:
            if operand[0] != "full":
                continue
            if self._reusable_temps.get(operand[1]) == key:
                temp = operand[1]
                break
        if temp is None:
            temp = self._new_temp(shape, dtype)
        # The node result can feed its parent the same way, so keep it in the
        # reusable set whether it was freshly allocated or reused.
        self._reusable_temps[temp] = key
        return temp

    def _small_temp(self, shape: list[int], dtype: str) -> int:
        temp = self._new_temp(shape, dtype)
        self._reusable_temps[temp] = (tuple(shape), dtype)
        return temp

    def _loop_index_operand(self, var: Any, loop_vars: list[Any]):
        """A parallel loop variable as a lane-index tile.

        An expression such as ``j < 32`` compares the lane index itself, not a
        buffer value, so the index has to exist as data. The ramp is built with
        fill + cumsum, one tile per use, and returned as the broadcast operand
        for the axis the variable walks.
        """

        position = next((index for index, candidate in enumerate(loop_vars) if candidate.same_as(var)), None)
        if position is None:
            raise EmitError(
                f"T2 emitter cannot materialize variable {var}: only a parallel loop variable may appear as an elementwise operand"
            )
        extent = self._loop_extents[position]
        if extent <= 0:
            raise EmitError(f"T2 emitter needs a static extent to materialize loop variable {var}")
        ramp = self._build_index_ramp(extent)
        if len(loop_vars) == 1:
            return ("full", ramp)
        if position == len(loop_vars) - 1:
            return ("inner", ramp, None, [extent])
        if position == 0:
            return ("outer", ramp, None, [extent])
        return ("general", ramp, (position,), [extent])

    def _build_index_ramp(self, extent: int) -> int:
        """Emit an f32 ``[0, 1, ..., extent-1]`` tile and return its handle."""

        ones = self.builder.alloc([extent], "f32", "shared", _ALIGNMENT, _LAYOUT)
        self.builder.fill(ones, 1.0)
        prefix = self.builder.alloc([extent], "f32", "shared", _ALIGNMENT, _LAYOUT)
        self.builder.cumsum(ones, prefix, 0, False)
        ramp = self.builder.alloc([extent], "f32", "shared", _ALIGNMENT, _LAYOUT)
        self.builder.elementwise([prefix], ramp, "add", "scalar", -1.0)
        return ramp

    def _forget_staged_tile(self, tile: int) -> None:
        """Drop cache entries whose SPM image is *tile* (the tile was overwritten)."""

        stale = [key for key, value in self._staged_from.items() if value == tile]
        for key in stale:
            del self._staged_from[key]

    def _invalidate_staged_handle(self, handle: int) -> None:
        """Drop the SPM image recorded for a declared buffer handle."""

        self._staged_from.pop(handle, None)

    def _note_whole_copy_staging(self, src_handle: int, src_space: str, dst_handle: int, dst_space: str) -> None:
        """Update the SPM-image cache after a whole-buffer ``T.copy`` (P2).

        A DDR→SPM copy publishes the shared tile as the global's live image so
        a later Parallel can skip another RDMA. An SPM→DDR copy publishes the
        same way (the shared tile still holds what was written). Any other
        write to a global drops its image; overwriting a shared tile drops
        entries that pointed at it.
        """

        if dst_space == "shared":
            self._forget_staged_tile(dst_handle)
            if src_space != "shared":
                self._staged_from[src_handle] = dst_handle
            return
        # Destination is global (DDR).
        if src_space == "shared":
            self._staged_from[dst_handle] = src_handle
            return
        self._invalidate_staged_handle(dst_handle)

    def _stage_non_shared(self, operand: Any, classified: tuple) -> tuple:
        """Bring a DDR operand into SPM before it feeds an elementwise op.

        The CT vector instructions read SPM addresses only, so a kernel parameter
        (the correction bias, a per-row index, any global buffer the kernel did
        not stage) cannot be an elementwise input directly. Copy the whole buffer
        into a shared tile and keep the broadcast class, so a ``[rows]`` or
        ``[cols]`` operand still expands into the output the same way.

        The SPM image is cached across Parallel nests (P1/P2): a later store
        that reads the same global buffer, a second use in
        ``C[i] = C[i] + C[i]``, or a following Parallel that rereads A/C,
        reuses the tile instead of another DMA.
        """

        if self._memory_space(operand.buffer) == "shared":
            return classified
        source = classified[1]
        cached = self._staged_from.get(source)
        if cached is not None:
            return (classified[0], cached, *classified[2:])
        source_dtype = self._dtype(operand.buffer.dtype)
        temp = self._new_temp(self._shape(operand.buffer), source_dtype)
        self.builder.copy(source, temp, _LAYOUT)
        self._staged_from[source] = temp
        return (classified[0], temp, *classified[2:])

    def _classify_elementwise_operand(self, operand: Any, loop_vars: list[Any]):
        if isinstance(operand, (tirx.FloatImm, tirx.IntImm)):
            return ("scalar", float(operand.value))
        if not isinstance(operand, tirx.BufferLoad):
            raise EmitError("T2 emitter supports buffer loads and scalar constants in elementwise expressions")
        handle = self.buffers.get(operand.buffer)
        if handle is None:
            raise EmitError(f"T2 emitter has no value for buffer {operand.buffer.name!r}")
        buffer_shape = self._shape(operand.buffer)
        parsed = self._affine_axes(operand.indices, buffer_shape, loop_vars)
        if parsed is not None:
            affine, fixed = parsed
            affine_positions = [item[0] for item in affine]
            coefficients = [item[1] for item in affine]
            constants = [item[2] for item in affine]
            active = self._active_axes(loop_vars)
            # A pinned operand names one element and no loop axis; it is
            # materialized as a full tile (every stride is zero). A buffer axis
            # pinned by a constant index (``kept[i, g]`` with ``g`` unrolled) is
            # the same case on one axis of a full-rank load, so it takes the
            # affine path and its constant becomes the gather offset.
            addressed = {axis for *_, axis in affine}
            pinned_axis = any(buffer_shape[axis] != 1 for axis in range(len(buffer_shape)) if axis not in addressed)
            pinned = not affine_positions
            if (
                pinned
                or pinned_axis
                or (
                    sorted(affine_positions) == active
                    and any(c != 1 or k != 0 or len(buffer_shape) != len(loop_vars) for c, k in zip(coefficients, constants, strict=True))
                )
            ) and len(set(affine_positions)) == len(affine_positions):
                return (
                    "affine",
                    handle,
                    tuple(affine_positions),
                    tuple(coefficients),
                    tuple(constants),
                    tuple(axis for *_, axis in affine),
                    fixed,
                    buffer_shape,
                    self._dtype(operand.buffer.dtype),
                )
        positions = []
        for axis, index in enumerate(operand.indices):
            position = self._loop_position(loop_vars, index)
            if position is None:
                parsed = self._affine_terms(index)
                if parsed is not None and not parsed[1] and buffer_shape[axis] == 1:
                    # A constant index on a one-element buffer axis names that element.
                    continue
                raise EmitError(
                    "T2 emitter requires buffer indices to be parallel loop variables; "
                    f"indices {[str(x) for x in operand.indices]} over "
                    f"{[str(x) for x in loop_vars]}, buffer shape {buffer_shape}"
                )
            positions.append(position)
        if not positions:
            raise EmitError("T2 emitter does not support scalar buffer loads in elementwise expressions")
        if positions == list(range(len(loop_vars))):
            return ("full", handle)
        if positions == list(range(len(loop_vars) - len(positions), len(loop_vars))):
            return ("inner", handle, None, buffer_shape)
        if positions == list(range(len(positions))):
            return ("outer", handle, None, buffer_shape)
        if positions != sorted(positions):
            raise EmitError(
                "T2 emitter requires broadcast indices in ascending output-axis order, "
                f"got {positions} over output axes {list(range(len(loop_vars)))}"
            )
        if positions == list(range(positions[0], positions[0] + len(positions))):
            # Middle-axis or multi-axis broadcast: materialize it with a chain
            # of inner (prepend) and outer (append) steps (K14).
            return ("general", handle, tuple(positions), self._shape(operand.buffer))
        # Non-contiguous axes (for example b[i, k] over [i, j, k]): the
        # lowering emits contiguous VV/VS runs split at the gap axes (K71).
        return ("axes", handle, tuple(positions), self._shape(operand.buffer))

    @staticmethod
    def _combine_elementwise_operands(lhs: Any, rhs: Any, op: str):
        """Pair the operands for one ``xta.elementwise``.

        The vector and vector-scalar instructions take the full-shape buffer on
        the left, so a full operand that appears on the right may only be moved
        to the left for a commutative operation.
        """

        kinds = {lhs[0], rhs[0]}
        if kinds == {"full"}:
            return [lhs[1], rhs[1]], "none", None
        if "scalar" in kinds:
            if lhs[0] == "scalar" and rhs[0] == "full":
                if op not in _COMMUTATIVE_OPS:
                    raise EmitError("T2 emitter cannot lower a scalar left operand of a non-commutative operation")
                return [rhs[1]], "scalar", lhs[1]
            if lhs[0] == "full" and rhs[0] == "scalar":
                return [lhs[1]], "scalar", rhs[1]
            raise EmitError("T2 emitter requires one buffer and one scalar for scalar broadcast")
        if kinds == {"full", "inner"} or kinds == {"full", "outer"}:
            broadcast_kind = rhs[0] if lhs[0] == "full" else lhs[0]
            if lhs[0] == "full":
                return [lhs[1], rhs[1]], broadcast_kind, None
            if op not in _COMMUTATIVE_OPS:
                raise EmitError("T2 emitter cannot put a full-shape right operand first for a non-commutative operation")
            return [rhs[1], lhs[1]], broadcast_kind, None
        raise EmitError("T2 emitter requires one full buffer and one broadcast operand")

    # -- Calls -----------------------------------------------------------

    def _emit_call(self, call: Any) -> None:
        if not isinstance(call, tirx.Call):
            raise EmitError(f"T1 emitter expected a call, got {type(call).__name__}")
        if self._is_skipped(call):
            return
        name = call.op.name
        if name == "tl.tileop.copy":
            self._emit_copy(call)
        elif name == "tl.tileop.fill":
            self._emit_fill(call)
        elif name == "tirx.tvm_storage_sync":
            self.builder.sync()
        elif name == "tl.tileop.reduce":
            self._emit_reduce(call)
        elif name == "tl.tileop.cumsum":
            self._emit_cumsum(call)
        elif name == "tl.tileop.copy1d":
            self._emit_copy_1d(call)
        elif name in _ATOMIC_OPS:
            self._emit_atomic(call, _ATOMIC_OPS[name])
        elif name == "tl.tileop.gemm":
            self._emit_gemm(call)
        else:
            raise EmitError(f"T1 emitter does not support TIRX call {name!r}")

    def _emit_copy(self, call: tirx.Call) -> None:
        src = self._region_info(call.args[0])
        dst = self._region_info(call.args[1])
        src_space = self._memory_space(src["buffer"])
        dst_space = self._memory_space(dst["buffer"])
        # A blocked staging buffer must be written block by block even when the
        # copy spans the whole buffer, so it never takes the plain 1-D path.
        if src["whole"] and dst["whole"] and dst["buffer"] not in self._blocked_staging:
            self.builder.copy(src["handle"], dst["handle"], _LAYOUT)
            self._note_whole_copy_staging(src["handle"], src_space, dst["handle"], dst_space)
            return
        if src["extents"] != dst["extents"]:
            # One side may name fewer leading unit axes than the other (a whole
            # buffer against a [1, H, W] region). A unit axis carries no data, so the
            # shorter side gains it; the offsets keep the strides they were built
            # from.
            src = _add_leading_unit_axes(src, dst["extents"])
            dst = _add_leading_unit_axes(dst, src["extents"])
            if src["extents"] != dst["extents"]:
                raise EmitError(f"T1 emitter copy requires matching region extents, got {src['extents']} and {dst['extents']}")
        if src_space != "shared" and dst_space != "shared":
            raise EmitError("T1 emitter supports whole-buffer DDR copies only; a partial global region needs one shared side")
        if any(src["buffer"].same_as(buffer) for buffer in self._prepacked_buffers):
            src_offset = self._blocked_offset(src)
        else:
            src_offset = self._flat_offset(src)
        dst_offset = self._flat_offset(dst)
        self.builder.copy_region(
            src["handle"],
            dst["handle"],
            src_offset,
            dst_offset,
            src["extents"],
            src["strides"],
            dst["strides"],
            _LAYOUT,
        )
        # Partial copies leave any full-buffer SPM image of the destination stale.
        if dst_space == "shared":
            self._forget_staged_tile(dst["handle"])
        else:
            self._invalidate_staged_handle(dst["handle"])

    @staticmethod
    def _buffer_start(arg: Any):
        """The ``(buffer, start indices)`` of a copy operand.

        A whole buffer starts at index zero; a ``BufferLoad`` names its start.
        The run-time-count copy only needs the start, because the count is an
        explicit SSA operand.
        """

        if isinstance(arg, tirx.BufferLoad):
            return arg.buffer, list(arg.indices)
        if isinstance(arg, tirx.Buffer):
            return arg, [tirx.IntImm("int32", 0) for _ in range(len(arg.shape))]
        return None

    def _buffer_strides(self, buffer: Any) -> list[int]:
        """Row-major element strides; a symbolic outer extent contributes none."""

        strides = []
        running = 1
        for dim in reversed(self._buffer_shape(buffer)):
            strides.append(running)
            if dim != _DYNAMIC_EXTENT:
                running *= dim
        strides.reverse()
        return strides

    def _element_offset(self, buffer: Any, indices: list[Any]):
        """Emit the flat element offset of *indices* as an i64 handle."""

        strides = self._buffer_strides(buffer)
        if len(indices) != len(strides):
            raise EmitError(f"T1 emitter requires {len(strides)} indices for buffer {buffer.name!r}, got {len(indices)}")
        constant = 0
        terms: list[tuple[int, int]] = []
        for index, stride in zip(indices, strides, strict=True):
            if isinstance(index, tirx.BufferLoad):
                # A run-time index (a varlen segment start) is itself a scalar
                # load; scale it by the stride.
                terms.append((self._scalar_value(index, "copy offset"), stride))
                continue
            index_constant, index_terms = self._linear_index(index)
            constant += index_constant * stride
            terms.extend((handle, coefficient * stride) for handle, coefficient in index_terms)
        return self.builder.index_linear(constant, terms)

    def _emit_copy_1d(self, call: Any) -> None:
        """Lower a copy whose element count is only known at run time.

        The caller passes ``min(tile, remaining)``, so a partial tail tile moves
        exactly its live elements. Both sides are contiguous; one side must be
        SPM.
        """

        src = self._buffer_start(call.args[0])
        dst = self._buffer_start(call.args[1])
        if src is None or dst is None:
            raise EmitError("T1 emitter requires a buffer or a buffer load on both sides of copy_1d")
        src_buffer, src_indices = src
        dst_buffer, dst_indices = dst
        src_handle = self.buffers.get(src_buffer)
        dst_handle = self.buffers.get(dst_buffer)
        if src_handle is None or dst_handle is None:
            raise EmitError("T1 emitter has no value for a copy_1d operand")
        if self._memory_space(src_buffer) != "shared" and self._memory_space(dst_buffer) != "shared":
            raise EmitError("T1 emitter requires one shared side for copy_1d")
        count = self._scalar_value(call.args[2], "copy count")
        self.builder.copy_1d(
            src_handle,
            dst_handle,
            self._element_offset(src_buffer, src_indices),
            self._element_offset(dst_buffer, dst_indices),
            count,
            _LAYOUT,
        )
        # A run-time-sized copy is never a full-buffer publish.
        if self._memory_space(dst_buffer) == "shared":
            self._forget_staged_tile(dst_handle)
        else:
            self._invalidate_staged_handle(dst_handle)

    def _load_scalar(self, load: Any):
        """Read one integer element into an i64 scalar for bounds or conditions."""

        buffer = load.buffer
        handle = self.buffers.get(buffer)
        if handle is None:
            raise EmitError(f"T1 emitter has no value for buffer {buffer.name!r}")
        if self._dtype(buffer.dtype) not in ("i8", "i16", "i32", "i64"):
            raise EmitError(f"T1 emitter can only load an integer scalar, got {buffer.dtype} from {buffer.name!r}")
        offset = self._element_offset(buffer, list(load.indices))
        return self.builder.load_scalar(handle, offset, self._memory_space(buffer) == "shared")

    def _region_info(self, call: Any) -> dict[str, Any]:
        """Describe one ``tl.region`` operand (K83 tiled copy).

        Returns the buffer handle, its row-major element strides, the region
        extents, the start index expressions, and whether the region covers
        the whole buffer (so the plain contiguous copy applies).
        """

        buffer = self._region_buffer(call)
        handle = self.buffers.get(buffer)
        if handle is None:
            raise EmitError(f"T1 emitter has no value for buffer {buffer.name!r}")
        load = call.args[0]
        shape = self._buffer_shape(buffer)
        # Row-major: each stride is the product of the extents *after* it. A
        # symbolic outermost extent is not a stride multiplier for any axis, so
        # every stride stays a compile-time constant.
        strides = []
        running = 1
        for dim in reversed(shape):
            strides.append(running)
            if dim != _DYNAMIC_EXTENT:
                running *= dim
        strides.reverse()
        if any(dim == _DYNAMIC_EXTENT for dim in shape):
            # The symbolic extent has no SSA value inside the kernel, so an
            # index that names it (`m - 1`) cannot be lowered. The copy may
            # only start at an offset that is a program id plus a constant.
            for index in load.indices:
                if isinstance(index, tirx.IntImm):
                    continue
                if self._linear_index_or_none(index) is None:
                    raise EmitError(
                        f"T1 emitter cannot address buffer {buffer.name!r} through "
                        f"index {index}; a dynamic outer extent is not available "
                        "to address arithmetic"
                    )

        buffer_shape = list(shape)
        extents = call.args[2:]
        if len(extents) == 1:
            # A single extent is a flat view of the buffer.
            total = 1
            for dim in buffer_shape:
                total *= dim
            flat = self._static_value(extents[0], "copy extent")
            if flat == total and len(buffer_shape) == 1:
                extents = [flat]
            else:
                extents = [flat] + [1] * (len(buffer_shape) - 1)
                strides = [1] * len(buffer_shape)
        else:
            if len(extents) != len(shape):
                raise EmitError(f"T1 emitter cannot interpret the region extents for buffer {buffer.name!r}")
            extents = [self._static_value(extent, "copy extent") for extent in extents]

        indices = list(load.indices)
        whole = all(isinstance(index, tirx.IntImm) and int(index.value) == 0 for index in indices) and list(extents) == list(buffer_shape)
        return {
            "buffer": buffer,
            "handle": handle,
            "shape": buffer_shape,
            "strides": list(strides),
            "extents": list(extents),
            "indices": indices,
            "whole": whole,
        }

    def _blocked_offset(self, region: dict[str, Any]) -> int:
        """Flat element offset of a region start in the blocked layout.

        The pre-packed parameter keeps its logical [K, N] shape but stores
        `(N/64, K, 64)`, so the flat start is
        `(col/64) * K * 64 + row * 64`.
        """

        block = 64
        shape = region["shape"]
        if len(shape) != 2:
            raise EmitError("a pre-packed weight must be 2-D")
        rows = shape[0]
        row_constant, row_terms = self._linear_index(region["indices"][0])
        col_constant, col_terms = self._linear_index(region["indices"][1])
        if col_constant % block or any(coefficient % block for _, coefficient in col_terms):
            raise EmitError("a pre-packed weight copy must start on a 64-element block boundary")
        constant = (col_constant // block) * rows * block + row_constant * block
        terms = [(handle, (coefficient // block) * rows * block) for handle, coefficient in col_terms]
        terms += [(handle, coefficient * block) for handle, coefficient in row_terms]
        return self.builder.index_linear(constant, terms)

    def _flat_offset(self, region: dict[str, Any]) -> int:
        """Emit the flat element offset of a region's start index."""

        constant = 0
        terms: list[tuple[int, int]] = []
        for index, stride in zip(region["indices"], region["strides"]):
            if isinstance(index, tirx.IntImm):
                constant += int(index.value) * stride
                continue
            coeff_constant, coeff_terms = self._linear_index(index)
            constant += coeff_constant * stride
            for handle, coefficient in coeff_terms:
                terms.append((handle, coefficient * stride))
        return self.builder.index_linear(constant, terms)

    def _linear_index_or_none(self, expr: Any):
        """``_linear_index`` when the expression is affine in a known variable."""

        try:
            return self._linear_index(expr)
        except EmitError:
            return None

    def _linear_index(self, expr: Any) -> tuple[int, list[tuple[int, int]]]:
        """Split an index expression into a constant and variable terms."""

        if isinstance(expr, tirx.IntImm):
            return int(expr.value), []
        if isinstance(expr, tirx.BufferLoad):
            # A run-time scalar (a varlen boundary) enters affine arithmetic as
            # a leaf term.
            return 0, [(self._load_scalar(expr), 1)]
        if isinstance(expr, tirx.Var):
            if expr in self._loop_consts:
                return self._loop_consts[expr], []
            bound = self._let_values.get(expr)
            if bound is not None:
                return self._linear_index(bound)
            handle = self.values.get(expr)
            if handle is None:
                # A dynamic extent becomes a trailing parameter, so a loop
                # bound or an affine index may name it.
                handle = self._extent_handles.get(str(expr.name))
            if handle is None:
                raise EmitError(f"T1 emitter cannot resolve index variable {expr} to a program id or an unrolled loop constant")
            return 0, [(handle, 1)]
        if isinstance(expr, tirx.Add):
            left_constant, left_terms = self._linear_index(expr.a)
            right_constant, right_terms = self._linear_index(expr.b)
            return left_constant + right_constant, left_terms + right_terms
        if isinstance(expr, tirx.Sub):
            left_constant, left_terms = self._linear_index(expr.a)
            right_constant, right_terms = self._linear_index(expr.b)
            return left_constant - right_constant, left_terms + [(handle, -coefficient) for handle, coefficient in right_terms]
        if isinstance(expr, tirx.Mul):
            for side, other in ((expr.a, expr.b), (expr.b, expr.a)):
                if isinstance(side, tirx.IntImm):
                    constant, terms = self._linear_index(other)
                    value = int(side.value)
                    return constant * value, [(handle, coefficient * value) for handle, coefficient in terms]
        if isinstance(expr, (tirx.FloorDiv, tirx.Div, tirx.FloorMod, tirx.Mod, tirx.Min, tirx.Max)):
            # A non-affine scalar (a program-id quotient, a ceildiv) becomes one
            # opaque term instead of failing the whole index.
            return 0, [(self._scalar_value(expr, "index"), 1)]
        if isinstance(expr, tirx.Call) and expr.op.name in ("tirx.shift_right", "tirx.bitwise_and"):
            return 0, [(self._scalar_value(expr, "index"), 1)]
        detail = f" {expr!r}" if isinstance(expr, tirx.Call) else ""
        raise EmitError(f"T1 emitter supports affine index expressions for tiled copies, got {type(expr).__name__}{detail}")

    def _static_value(self, expr: Any, what: str) -> int:
        if not isinstance(expr, tirx.IntImm):
            raise EmitError(f"T1 emitter requires a constant {what}, got {expr}")
        return int(expr.value)

    def _static_extent(self, stmt: tirx.For) -> int:
        extent = stmt.extent
        if not isinstance(extent, tirx.IntImm):
            raise EmitError(f"T1 emitter requires a static loop extent, got {extent} for loop {stmt.loop_var}")
        value = int(extent.value)
        if value < 0 or value > _MAX_UNROLL:
            raise EmitError(f"T1 emitter unrolls serial loops up to {_MAX_UNROLL} iterations, got {value} for loop {stmt.loop_var}")
        return value

    def _emit_fill(self, call: tirx.Call) -> None:
        dst_buffer = self._region_buffer(call.args[0])
        dst = self._region(call.args[0])
        value = call.args[1]
        if isinstance(value, (tirx.FloatImm, tirx.IntImm)):
            scalar = float(value.value)
        else:
            raise EmitError(f"T1 emitter requires a constant fill value, got {type(value).__name__}")
        self.builder.fill(dst, scalar)
        if self._memory_space(dst_buffer) == "shared":
            self._forget_staged_tile(dst)
        else:
            self._invalidate_staged_handle(dst)

    def _emit_reduce(self, call: tirx.Call) -> None:
        src_override, dst_override = self._reduce_override(call)
        src_buffer = src_override if src_override is not None else self._region_buffer(call.args[0])
        src = self.buffers[src_buffer] if src_override is not None else self._region(call.args[0])
        dst = self.buffers[dst_override] if dst_override is not None else self._region(call.args[1])
        kind = call.args[2]
        if not isinstance(kind, tirx.StringImm) or kind.value not in _REDUCE_KINDS:
            raise EmitError(f"T3 emitter does not support reduce kind {kind!r}")
        axis = call.args[3]
        if not isinstance(axis, tirx.IntImm):
            raise EmitError("T3 emitter requires a constant reduce axis")
        rank = len(src_buffer.shape)
        axis = int(axis.value)
        if axis < 0:
            axis += rank
        if axis < 0 or axis >= rank:
            raise EmitError(f"T3 emitter reduce axis {axis} is out of range for rank {rank}")
        clear = call.args[4] if len(call.args) > 4 else None
        if clear is not None and int(clear.value) == 0:
            raise EmitError("T3 emitter supports clear=True reductions only")
        axes = self._reduce_axes(call, rank, axis)
        shape = self._shape(src_buffer)
        if len(axes) > 1:
            self._emit_reduce_chain(src, src_buffer, dst, axes, kind.value)
        else:
            self._emit_reduce_step(src, dst, shape, axis, kind.value, self._dtype(src_buffer.dtype))
        dst_buffer = dst_override if dst_override is not None else self._region_buffer(call.args[1])
        if self._memory_space(dst_buffer) == "shared":
            self._forget_staged_tile(dst)
        else:
            self._invalidate_staged_handle(dst)

    @staticmethod
    def _reduce_axis_is_direct(shape: list[int], axis: int, kind: str) -> bool:
        """Return whether one reduction step matches the engine's layout rules.

        The non-innermost engine path reads the trailing axes as its channel
        dimension and rounds that extent up to the next 4/8/16/32/64 tier, so
        any other trailing extent reads the wrong stride. ``reduce_mul`` runs a
        software loop instead and has no such constraint.
        """

        if kind == "mul":
            return True
        if axis == len(shape) - 1:
            # The innermost path reads the reduced axis as the channel. Above
            # one 64-wide block the lowering reduces each leading row on its
            # own, which the engine reads correctly (K77); below it only an
            # exact tier is consumed directly (K81).
            extent = shape[axis]
            return extent > _ENGINE_CHANNEL_BLOCK or extent in _REDUCE_CHANNEL_TIERS
        trailing = 1
        for dim in shape[axis + 1 :]:
            trailing *= dim
        return trailing in _REDUCE_CHANNEL_TIERS

    @staticmethod
    def _reduce_pad_target(shape: list[int], axis: int, kind: str) -> int | None:
        """Return the tier to pad a non-direct step's trailing extent to.

        A non-innermost step whose trailing product is not a channel tier can
        be made consumable by padding that product up to the next tier (K73).
        Only products at most 64 are handled; the engine's layout above one
        64-wide block is not characterized.
        """

        if kind in ("mul", "avg") and axis == len(shape) - 1:
            # reduce_mul is stride-generic; avg divides by the channel extent,
            # so padding the innermost axis would change the divisor.
            return None
        if kind == "mul":
            return None
        if axis == len(shape) - 1:
            extent = shape[axis]
            if extent > _ENGINE_CHANNEL_BLOCK:
                return None
        else:
            extent = 1
            for dim in shape[axis + 1 :]:
                extent *= dim
            if extent in _REDUCE_CHANNEL_TIERS or extent > _ENGINE_CHANNEL_BLOCK:
                return None
        target = _engine_channel_align(extent)
        return None if target == extent else target

    def _plan_reduce_steps(self, shape: list[int], axes: list[int], kind: str):
        """Plan the single-axis steps of a multi-axis reduce.

        Prefers orders that need no padding; among the rest it prefers fewer
        padded steps and then a smaller padded footprint (K73). Returns a list
        of ``(axis, pad_target_or_None)`` or ``None``.
        """

        def search(sizes: list[int], labels: list[int], remaining: set[int]):
            if not remaining:
                return (0, 0), []
            best = None
            for axis in sorted(remaining):
                position = labels.index(axis)
                direct = self._reduce_axis_is_direct(sizes, position, kind)
                pad = None if direct else self._reduce_pad_target(sizes, position, kind)
                if not direct and pad is None:
                    continue
                suffix = search(
                    sizes[:position] + sizes[position + 1 :],
                    labels[:position] + labels[position + 1 :],
                    remaining - {axis},
                )
                if suffix is None:
                    continue
                leading, reduced, _ = self._reduce_leading(sizes, position)
                padded_elems = 0 if pad is None else leading * reduced * pad + leading * pad
                cost = (suffix[0][0] + (0 if pad is None else 1), suffix[0][1] + padded_elems)
                steps = [(axis, pad)] + suffix[1]
                if best is None or cost < best[0]:
                    best = (cost, steps)
            return best

        result = search(list(shape), list(range(len(shape))), set(axes))
        return None if result is None else result[1]

    @staticmethod
    def _reduce_leading(shape: list[int], position: int) -> tuple[int, int, int]:
        leading = 1
        for dim in shape[:position]:
            leading *= dim
        reduced = shape[position]
        trailing = 1
        for dim in shape[position + 1 :]:
            trailing *= dim
        return leading, reduced, trailing

    def _emit_padded_reduce(self, src: int, target: int, shape: list[int], position: int, kind: str, dtype: str, pad: int) -> int:
        """Reduce a step whose channel extent must be padded to ``pad``.

        The engine reads the reduced (innermost) extent, or the trailing
        extents of a non-innermost step, as its channel dimension. The source
        is copied into a padded buffer (extra lanes hold the reduce's neutral
        value), reduced, and cropped back to the real shape (K73/K81).
        """

        leading, reduced, trailing = self._reduce_leading(shape, position)
        if position == len(shape) - 1:
            # The channel is the reduced extent itself.
            rows = leading
            padded = self._new_temp([rows, pad], dtype)
            self.builder.pad(src, padded, reduced, _REDUCE_FILL[kind])
            self.builder.reduce(padded, target, kind, 1)
            return target
        padded = self._new_temp([leading, reduced, pad], dtype)
        self.builder.pad(src, padded, trailing, _REDUCE_FILL[kind])
        reduced_out = self._new_temp([leading, pad], dtype)
        self.builder.reduce(padded, reduced_out, kind, 1)
        self.builder.pad(reduced_out, target, pad)
        return target

    def _emit_reduce_step(self, src: int, dst: int, shape: list[int], axis: int, kind: str, dtype: str) -> None:
        """Emit one single-axis reduce, padding the trailing extent if needed."""

        if self._reduce_axis_is_direct(shape, axis, kind):
            self.builder.reduce(src, dst, kind, axis)
            return
        pad = self._reduce_pad_target(shape, axis, kind)
        if pad is None:
            _, _, trailing = self._reduce_leading(shape, axis)
            raise EmitError(
                f"T3 emitter reduce axis {axis} on shape {shape} has trailing extent {trailing}; "
                "the non-innermost reduce engine requires a trailing extent of 4, 8, 16, 32, or 64, "
                "and only extents up to 64 can be padded (K73); reduce the innermost axis first, or reshape"
            )
        self._emit_padded_reduce(src, dst, shape, axis, kind, dtype, pad)

    @staticmethod
    def _reduce_axes(call: tirx.Call, rank: int, axis: int) -> list[int]:
        """Return the reduced axes, decoding the multi-axis annotation (K49)."""

        annotations = call.annotations
        mask = annotations.get("reduce_axis_mask") if annotations is not None else None
        if mask is None:
            return [axis]
        bits = int(mask.value) if hasattr(mask, "value") else int(mask)
        axes = [index for index in range(rank) if bits >> index & 1]
        if not axes:
            raise EmitError("T3 emitter reduce axis mask selects no axis")
        return axes

    def _emit_reduce_chain(self, src: int, src_buffer: Any, dst: int, axes: list[int], kind: str) -> None:
        """Expand a multi-axis reduce into single-axis reductions (K49).

        Each step reduces one original axis and drops it from the intermediate
        shape. The order prefers direct steps; a non-tier trailing extent up
        to 64 is padded to the next channel tier (K73).
        """

        dtype = self._dtype(src_buffer.dtype)
        shape = self._shape(src_buffer)
        steps = self._plan_reduce_steps(shape, axes, kind)
        if steps is None:
            raise EmitError(
                f"T3 emitter cannot reduce axes {axes} of shape {shape}: every step must leave a "
                "trailing extent of 4, 8, 16, 32, or 64 for the non-innermost reduce engine, "
                "and only extents up to 64 can be padded (K73)"
            )
        current = src
        current_shape = shape
        labels = list(range(len(shape)))
        for index, (axis, pad) in enumerate(steps):
            position = labels.index(axis)
            next_shape = current_shape[:position] + current_shape[position + 1 :]
            final = index == len(steps) - 1
            target = dst if final else self._new_temp(next_shape, dtype)
            if pad is None:
                self.builder.reduce(current, target, kind, position)
            else:
                self._emit_padded_reduce(current, target, current_shape, position, kind, dtype, pad)
            current = target
            current_shape = next_shape
            labels.pop(position)

    def _emit_cumsum(self, call: tirx.Call) -> None:
        src_buffer = self._region_buffer(call.args[0])
        src = self._region(call.args[0])
        dst = self._region(call.args[1])
        axis = call.args[2]
        if not isinstance(axis, tirx.IntImm):
            raise EmitError("T3 emitter requires a constant cumsum axis")
        rank = len(src_buffer.shape)
        axis = int(axis.value)
        if axis < 0:
            axis += rank
        if axis < 0 or axis >= rank:
            raise EmitError(f"T3 emitter cumsum axis {axis} is out of range for rank {rank}")
        reverse = call.args[3] if len(call.args) > 3 else None
        reverse = reverse is not None and int(reverse.value) != 0
        self.builder.cumsum(src, dst, axis, reverse)

    def _emit_atomic(self, call: tirx.Call, kind: str) -> None:
        src = self._region(call.args[0])
        dst = self._region(call.args[1])
        self.builder.atomic(src, dst, kind)

    @staticmethod
    def _bool_slot(arg: Any, name: str) -> bool:
        if not isinstance(arg, tirx.IntImm):
            raise EmitError(f"T4 emitter requires a constant {name} in GEMM")
        return bool(int(arg.value))

    @staticmethod
    def _integer_slot(arg: Any, name: str) -> int:
        if not isinstance(arg, tirx.IntImm):
            raise EmitError(f"T4 emitter requires a static {name} in GEMM")
        return int(arg.value)

    # The NE instruction accepts M/N/K up to 16384. The per-tile SPM capacity
    # check is the practical gate: combinations that do not fit are rejected by
    # xta-spm-allocate at compile time.
    _MAX_GEMM_EXTENT = 16384

    @classmethod
    def _is_gemm_dim(cls, value: int) -> bool:
        # M is a non-channel axis, so it carries no alignment constraint; its
        # bound is the SPM capacity check, not the channel layout.
        return 4 <= value <= cls._MAX_GEMM_EXTENT

    @classmethod
    def _is_gemm_k(cls, value: int) -> bool:
        return 4 <= value <= cls._MAX_GEMM_EXTENT

    @classmethod
    def _check_gemm_channel(cls, operand: str, axis: str, extent: int, int8: bool = False) -> None:
        if int8:
            # int8 uses a 128-element alignment base; non-tier extents are
            # re-laid through the 128-wide channel norm, including a padded
            # remainder block.
            if 4 <= extent <= cls._MAX_GEMM_EXTENT:
                return
            raise EmitError(
                f"T4 emitter GEMM {operand} channel axis {axis} = {extent} must be in [4, 16384] for int8; "
                "extents that match an alignment tier (4/8/16/32/64/128) are consumed directly, "
                "and every other extent is re-laid through the 128-wide channel norm with a padded remainder block"
            )
        # Alignment tiers (4/8/16/32/64) are consumed directly. Every other
        # extent is re-laid through channel norm, including extents that are not
        # multiples of the base (padded remainder block).
        if 4 <= extent <= cls._MAX_GEMM_EXTENT:
            return
        raise EmitError(
            f"T4 emitter GEMM {operand} channel axis {axis} = {extent} must be in [4, 16384]; "
            "extents that match an alignment tier (4/8/16/32/64) are consumed directly, "
            "and every other extent is re-laid through channel norm with a padded remainder block"
        )

    def _emit_gemm(self, call: tirx.Call) -> None:
        a_buffer = self._region_buffer(call.args[0])
        b_buffer = self._region_buffer(call.args[1])
        c_buffer = self._region_buffer(call.args[2])
        a = self._region(call.args[0])
        b = self._region(call.args[1])
        c = self._region(call.args[2])

        transpose_a = self._bool_slot(call.args[3], "transpose_A")
        transpose_b = self._bool_slot(call.args[4], "transpose_B")

        m = self._integer_slot(call.args[5], "M")
        n = self._integer_slot(call.args[6], "N")
        k = self._integer_slot(call.args[7], "K")
        # Slot 8 is the warp policy; TX81 ignores it.
        clear_accum = self._bool_slot(call.args[9], "clear_accum")
        for slot, name in ((10, "mbarrier"), (11, "C row offset"), (12, "C column offset")):
            if len(call.args) > slot and self._integer_slot(call.args[slot], name) != 0:
                raise EmitError(f"T4 emitter GEMM v1 requires {name} to be 0")

        a_dtype = str(a_buffer.dtype)
        b_dtype = str(b_buffer.dtype)
        c_dtype = str(c_buffer.dtype)
        if a_dtype != b_dtype:
            raise EmitError(f"T4 emitter GEMM requires A and B to share one dtype, got {a_dtype} and {b_dtype}")
        if a_dtype not in _GEMM_INPUT_DTYPES:
            raise EmitError(
                f"T4 emitter GEMM supports float16, bfloat16, or int8 inputs, got {a_dtype}; other input types are not supported"
            )
        expected_accum = _GEMM_ACCUM_DTYPES[a_dtype]
        if c_dtype != expected_accum:
            raise EmitError(f"T4 emitter GEMM requires a {expected_accum} accumulator for {a_dtype} inputs, got {c_dtype}")

        # The engine reads the innermost stored axis as the operand's channel
        # axis: A is K (M when transposed), B is N (K when transposed), C is N.
        # Each operand is re-laid between row-major and the blocked channel
        # layout independently when its own channel extent exceeds the
        # alignment base (64 for f16/bf16, 128 for int8), so all transpose
        # combinations are legal.
        int8 = a_dtype == "int8"
        # int8 materializes both operands in the native layout (channel K)
        # through a gather-scatter when the stored layouts are transposed.
        self._check_gemm_channel(
            "A",
            "K" if int8 else ("M" if transpose_a else "K"),
            k if int8 else (m if transpose_a else k),
            int8,
        )
        self._check_gemm_channel(
            "B",
            "K" if int8 else ("K" if transpose_b else "N"),
            k if int8 else (k if transpose_b else n),
            int8,
        )
        # C is the accumulator (f32 or int32), so it always uses the 64 base.
        self._check_gemm_channel("C", "N", n)
        if not self._is_gemm_dim(m):
            raise EmitError(f"T4 emitter GEMM requires M to be in [4, 16384], got {m}")
        if not self._is_gemm_k(n):
            raise EmitError(f"T4 emitter GEMM requires N to be in [4, 16384], got {n}")
        if not self._is_gemm_k(k):
            raise EmitError(f"T4 emitter GEMM requires K to be in [4, 16384], got {k}")

        a_shape = self._shape(a_buffer)
        b_shape = self._shape(b_buffer)
        c_shape = self._shape(c_buffer)
        for shape, name in ((a_shape, "A"), (b_shape, "B"), (c_shape, "C")):
            if len(shape) < 2:
                raise EmitError(f"T4 emitter GEMM requires a rank-2 or higher {name} buffer")
            if any(dim != 1 for dim in shape[:-2]):
                raise EmitError(f"T4 emitter GEMM requires all leading {name} dimensions to be 1")
        a_stored = [k, m] if transpose_a else [m, k]
        b_stored = [n, k] if transpose_b else [k, n]
        if a_shape[-2:] != a_stored:
            raise EmitError(f"T4 emitter GEMM A stored shape {a_shape[-2:]} does not match {'KxM' if transpose_a else 'MxK'} = {a_stored}")
        if b_shape[-2:] != b_stored:
            raise EmitError(f"T4 emitter GEMM B stored shape {b_shape[-2:]} does not match {'NxK' if transpose_b else 'KxN'} = {b_stored}")
        if c_shape[-2:] != [m, n]:
            raise EmitError(f"T4 emitter GEMM C shape {c_shape[-2:]} does not match MxN = {[m, n]}")

        # A GEMM that accumulates inside an unrolled K loop is one step of a
        # chain: only the first step seeds the blocked accumulator and only the
        # last one dechannel-normalizes it, so the accumulator stays in the
        # engine layout across the whole loop (K85).
        c_prime, c_drain = True, True
        if c_buffer in self._blocked_accum:
            # The engine writes its blocked layout straight into the kernel's
            # C buffer, so there is nothing to prime or drain (K88).
            c_prime, c_drain = False, False
        elif self._unroll_ctx is not None and self._unroll_chain_ok and not clear_accum and self._blocked_accumulator:
            index, extent = self._unroll_ctx
            c_prime = index == 0
            c_drain = index == extent - 1
        self.builder.gemm(
            a,
            b,
            c,
            m,
            n,
            k,
            transpose_a,
            transpose_b,
            not clear_accum,
            c_prime,
            c_drain,
        )
        # GEMM overwrites C; any prior full-buffer SPM image is stale.
        if self._memory_space(c_buffer) == "shared":
            self._forget_staged_tile(c)
        else:
            self._invalidate_staged_handle(c)

    # -- Regions and buffers --------------------------------------------

    def _region_buffer(self, call: Any) -> Any:
        if not isinstance(call, tirx.Call) or call.op.name != "tl.region":
            raise EmitError("T1 emitter requires tl.region operands for copy and fill")
        load = call.args[0]
        if not isinstance(load, tirx.BufferLoad):
            raise EmitError("T1 emitter requires a buffer load inside tl.region")
        return load.buffer

    def _region(self, call: Any) -> int:
        buffer = self._region_buffer(call)
        load = call.args[0]
        handle = self.buffers.get(buffer)
        if handle is None:
            raise EmitError(f"T1 emitter has no value for buffer {buffer.name!r}")
        for index in load.indices:
            if not isinstance(index, tirx.IntImm) or int(index.value) != 0:
                raise EmitError(f"T1 emitter supports whole-buffer regions only; buffer {buffer.name!r} has a non-zero start index")

        shape = self._shape(buffer)
        extents = call.args[2:]
        if len(extents) == 1:
            total = 1
            for dim in shape:
                total *= dim
            if not isinstance(extents[0], tirx.IntImm) or int(extents[0].value) != total:
                raise EmitError(f"T1 emitter supports whole-buffer regions only; buffer {buffer.name!r} has a partial extent")
        elif len(extents) == len(shape):
            for extent, dim in zip(extents, shape):
                if not isinstance(extent, tirx.IntImm) or int(extent.value) != dim:
                    raise EmitError(f"T1 emitter supports whole-buffer regions only; buffer {buffer.name!r} has a partial extent")
        else:
            raise EmitError(f"T1 emitter cannot interpret the region extents for buffer {buffer.name!r}")
        return handle

    def _check_buffer(self, buffer: Any) -> None:
        self._shape(buffer)
        self._dtype(buffer.dtype)
        self._memory_space(buffer)
        strides = tuple(int(s) for s in buffer.strides)
        shape = self._shape(buffer)
        if strides:
            expected = []
            running = 1
            for dim in reversed(shape):
                expected.append(running)
                running *= dim
            expected.reverse()
            if strides != tuple(expected):
                raise EmitError(f"T1 emitter requires row-major strides for buffer {buffer.name!r}, got {strides}")

    @staticmethod
    def _shape(buffer: Any) -> list[int]:
        shape = []
        for dim in buffer.shape:
            if not isinstance(dim, tirx.IntImm):
                raise EmitError(f"T1 emitter requires static shapes for buffer {buffer.name!r}")
            value = int(dim.value)
            if value <= 0:
                raise EmitError(f"T1 emitter requires positive shapes for buffer {buffer.name!r}")
            shape.append(value)
        return shape

    @staticmethod
    def _dtype(dtype: Any) -> str:
        name = str(dtype)
        if name not in _DTYPE_NAMES:
            raise EmitError(f"T1 emitter does not support dtype {name!r}")
        return _DTYPE_NAMES[name]

    @staticmethod
    def _memory_space(buffer: Any) -> str:
        scope = buffer.scope()
        space = _MEMORY_SPACES.get(scope)
        if space is None:
            raise EmitError(f"T1 emitter does not support storage scope {scope!r}")
        return space

    @staticmethod
    def _alignment(buffer: Any) -> int:
        # The frontend stamps a 64-byte data_alignment on its buffers; keep any
        # stronger request but never go below the SPM bank-word alignment.
        alignment = getattr(buffer, "data_alignment", 0)
        return max(int(alignment), _ALIGNMENT)


def emit_prim_func(func: tirx.PrimFunc, prepacked_params=None) -> str:
    """Return verified ``xta`` MLIR text for *func*.

    ``TILELANG_TSM_ISOLATE=1`` runs the native builder in a subprocess so a
    crash in the MLIR layer cannot terminate the Python interpreter (K29);
    the default in-process path keeps the JIT latency low.
    """

    if os.environ.get("TILELANG_TSM_ISOLATE") == "1":
        return _emit_isolated(func)
    return XtaEmitter(prepacked_params=prepacked_params).emit(func)


def _emit_isolated(func: tirx.PrimFunc) -> str:
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    from tvm import IRModule, ir as tvm_ir

    payload = tvm_ir.save_json(IRModule({"main": func}))
    with tempfile.NamedTemporaryFile("w", suffix=".mlir", delete=False) as output:
        output_path = Path(output.name)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(part for part in sys.path if part)
    if os.environ.get("PYTHONPATH"):
        env["PYTHONPATH"] += os.pathsep + os.environ["PYTHONPATH"]
    timeout = float(os.environ.get("TILELANG_TSM_EMIT_TIMEOUT", "120"))
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "tilelang.tsingmicro.emit.worker", str(output_path)],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        if completed.returncode != 0:
            raise EmitError(f"isolated emitter failed (exit {completed.returncode}): {completed.stderr.strip()}")
        return output_path.read_text()
    except subprocess.TimeoutExpired as exc:
        detail = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        raise EmitError(f"isolated emitter timed out after {timeout:g}s: {detail.strip()}") from exc
    finally:
        output_path.unlink(missing_ok=True)
