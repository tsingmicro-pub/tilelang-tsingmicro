"""JIT adapter for TsingMicro TX81 kernels loaded through Kuiper."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from tvm import tirx
from tvm.target import Target

from tilelang import tvm
from tilelang.engine.param import KernelParam
from tilelang.jit.adapter.base import BaseKernelAdapter, CachedTextSource
from tilelang.tsingmicro.codegen import ARTIFACT_KEY, device_passes, take_artifact
from tilelang.tsingmicro.compile import KernelArtifact, compile_kernel_artifact
from tilelang.tsingmicro.runtime import TxdaModule, current_stream
from tilelang.tsingmicro.emit.emitter import emit_prim_func
from tilelang.utils.language import retrieve_func_from_module


class TxdaKernelAdapter(BaseKernelAdapter):
    """Compile an emitted ``xta`` kernel and launch it through Kuiper."""

    def __init__(
        self,
        params: list[KernelParam],
        result_idx: list[int] | int | None,
        target: str | dict[str, object] | Target,
        func_or_mod: tirx.PrimFunc | tvm.IRModule,
        host_mod: tvm.IRModule | None = None,
        device_mod: tvm.IRModule | None = None,
        device_kernel_source: str | None = None,
        verbose: bool = False,
        pass_configs: dict[str, Any] | None = None,
        compile_flags: list[str] | None = None,
        kernel_artifact: KernelArtifact | None = None,
        mlir_text: str | None = None,
    ):
        self.params = params
        # result_idx holds the absolute parameter positions of the outputs.
        # A returned T.empty() buffer becomes a negative index in the PrimFunc
        # attribute and _legalize_result_idx resolves it against params.
        self.result_idx = self._legalize_result_idx(result_idx)
        self.func_or_mod = func_or_mod
        self.prim_func = func_or_mod if isinstance(func_or_mod, tirx.PrimFunc) else retrieve_func_from_module(func_or_mod)
        self.target = target if isinstance(target, Target) else Target(target)
        self.verbose = verbose
        self.pass_configs = pass_configs
        self.compile_flags = compile_flags
        # The emitted MLIR function and the ELF entry are always "kernel";
        # codegen stores the in-process artifact under the same key.
        self.kernel_name = ARTIFACT_KEY

        if kernel_artifact is None:
            self.mlir_text = emit_prim_func(self.prim_func)
            kernel_artifact = take_artifact(ARTIFACT_KEY)
            if kernel_artifact is None:
                kernel_artifact = self._compile_fallback()
        else:
            self.mlir_text = mlir_text or ""
        self.elf = kernel_artifact.elf
        self.intermediate_files = dict(kernel_artifact.intermediates)
        self.grid = self._grid_dims(self.prim_func)
        # A symbolic grid axis is resolved from the call tensors at launch, so
        # every variable it names has to come from a buffer parameter's shape.
        self._grid_vars = self._buffer_extent_vars(self.prim_func)
        self._check_grid_resolvable()
        # Each symbolic global extent is also a trailing kernel parameter
        # (Phase 4b), so the launch appends one value per name, in the same
        # order the emitter bound them.
        self.symbolic_extents = self._symbolic_extents(self.prim_func)
        self.device = self._current_device()
        self.module = TxdaModule(self.elf, "kernel", device=self.device)
        self._post_init()

    @staticmethod
    def _grid_dims(func: tirx.PrimFunc) -> tuple[Any, Any, Any]:
        """Grid extents from the block thread bindings.

        A constant extent is returned as an ``int``; anything else is kept as
        an expression and evaluated at launch by ``_grid_at_launch``. A
        symbolic axis that cannot be resolved is still an error: it used to be
        skipped, which left that axis at one block and silently wrote only the
        first tile.
        """

        axes = {"blockIdx.x": 0, "blockIdx.y": 1, "blockIdx.z": 2}
        grid: list[Any] = [1, 1, 1]

        def visit(stmt: Any) -> None:
            if isinstance(stmt, tirx.SBlockRealize):
                visit(stmt.block)
            elif isinstance(stmt, tirx.SBlock):
                visit(stmt.body)
            elif isinstance(stmt, tirx.SeqStmt):
                for item in stmt.seq:
                    visit(item)
            elif isinstance(stmt, tirx.For):
                binding = stmt.thread_binding
                tag = getattr(binding, "thread_tag", None) if binding is not None else None
                axis = axes.get(tag)
                if axis is not None:
                    if isinstance(stmt.extent, tirx.IntImm):
                        grid[axis] = int(stmt.extent.value)
                    else:
                        grid[axis] = stmt.extent
                visit(stmt.body)

        visit(func.body)
        return tuple(grid)

    @staticmethod
    def _buffer_extent_vars(func: tirx.PrimFunc) -> dict[str, tuple[int, int]]:
        """Map a symbolic buffer extent's name to ``(parameter, axis)``.

        The emitter accepts a symbolic extent only on the outermost axis of a
        global buffer, so a launch-grid variable can only be named by a buffer
        shape; the tensor at that parameter supplies its value at launch.
        """

        found: dict[str, tuple[int, int]] = {}
        for position, param in enumerate(func.params):
            buffer = func.buffer_map.get(param)
            if buffer is None:
                continue
            for axis, dim in enumerate(buffer.shape):
                if isinstance(dim, tirx.IntImm):
                    continue
                found[str(dim.name)] = (position, axis)
        return found

    @staticmethod
    def _symbolic_extents(func: tirx.PrimFunc) -> list[tuple[int, int]]:
        """``(parameter, axis)`` of each symbolic global extent, once per name.

        The emitter binds one trailing kernel parameter per distinct extent
        name in this order, and the launch appends the values after the
        declared parameters.
        """

        found: list[tuple[int, int]] = []
        names: set[str] = set()
        for position, param in enumerate(func.params):
            buffer = func.buffer_map.get(param)
            if buffer is None:
                continue
            for axis, dim in enumerate(buffer.shape):
                if isinstance(dim, tirx.IntImm):
                    continue
                name = str(dim.name)
                if name in names:
                    continue
                names.add(name)
                found.append((position, axis))
        return found

    @staticmethod
    def _expr_vars(expr: Any) -> list[Any]:
        """The distinct ``Var`` nodes of *expr*."""

        found: list[Any] = []

        def collect(node: Any) -> None:
            if not isinstance(node, tirx.Var):
                return
            if all(not node.same_as(previous) for previous in found):
                found.append(node)

        tirx.stmt_functor.post_order_visit(expr, collect)
        return found

    def _check_grid_resolvable(self) -> None:
        """Reject a symbolic grid axis that no call tensor can resolve.

        Raising here keeps the failure at compile time, where the user can see
        which axis is at fault, instead of at the first launch.
        """

        for extent in self.grid:
            if isinstance(extent, int):
                continue
            for var in self._expr_vars(extent):
                if str(var.name) not in self._grid_vars:
                    raise ValueError(
                        f"the txda backend cannot resolve launch-grid extent {extent!r}: "
                        f"no buffer parameter has a shape named {var.name!r}. Give "
                        "T.Kernel a constant block count, or size the grid from a "
                        "T.dynamic buffer extent."
                    )

    @staticmethod
    def _current_device() -> int:
        try:
            import torch_txda  # noqa: F401

            return int(torch.txda.current_device())
        except Exception:
            return 0

    def _compile_fallback(self) -> KernelArtifact:
        """Recompile an artifact miss with the full device pipeline.

        The in-process artifact is a bypass for the common case; when it is
        unavailable the adapter recompiles. The barrier pass is mandatory here
        because the lowering no longer places the channel-norm/gather-scatter
        barriers itself, so the fallback must use exactly the codegen list.
        """

        return compile_kernel_artifact(self.mlir_text, "kernel", passes=device_passes())

    def _output_shape(self, index: int) -> list[int]:
        """Resolve one output parameter's shape, or report why it is dynamic."""

        param = self.params[index]
        shape = []
        for dim in param.shape:
            if isinstance(dim, int):
                shape.append(dim)
                continue
            raise ValueError(
                f"the txda adapter cannot allocate output parameter {index} at run time: "
                f"dimension {dim} is symbolic. The TX81 emitter requires static shapes; "
                "pass the output buffer explicitly instead of using out_idx."
            )
        return shape

    def _allocate_output(self, index: int, device: int) -> torch.Tensor:
        param = self.params[index]
        return torch.empty(
            self._output_shape(index),
            dtype=param.torch_dtype(),
            device=torch.device("txda", device),
        )

    def _convert_torch_func(self) -> Callable:
        """Build the callable that launches the kernel.

        Outputs (``result_idx``) may be omitted by the caller: they are
        allocated here and returned. ``out=`` reuses a caller-provided buffer
        instead, which keeps the allocation out of a timing loop.
        """

        def kernel(*args: Any, out: Any = None, **kwargs: Any) -> Any:
            if kwargs:
                raise TypeError(f"unexpected keyword arguments {sorted(kwargs)}")
            device = self._current_device()
            stream = current_stream(device)

            if not self.result_idx:
                values = [arg.data_ptr() if isinstance(arg, torch.Tensor) else int(arg) for arg in args]
                values.extend(self._extent_values(args))
                self.module.launch(*values, grid=self._grid_at_launch(args), stream=stream, device=device)
                return None

            expected_inputs = len(self.params) - len(self.result_idx)
            if len(args) != expected_inputs:
                raise ValueError(f"kernel expects {expected_inputs} inputs, got {len(args)}")

            # Assemble the full positional list in parameter order: an output
            # parameter may come before an input in the signature.
            tensors: list[Any] = [None] * len(self.params)
            provided = iter(args)
            for index in range(len(self.params)):
                if index not in self.result_idx:
                    tensors[index] = next(provided)

            if out is None:
                outputs = [self._allocate_output(index, device) for index in self.result_idx]
            else:
                outputs = list(out) if isinstance(out, (list, tuple)) else [out]
                if len(outputs) != len(self.result_idx):
                    raise ValueError(f"out= expects {len(self.result_idx)} tensors, got {len(outputs)}")
                for output, index in zip(outputs, self.result_idx):
                    expected = self._output_shape(index)
                    if list(output.shape) != expected:
                        raise ValueError(f"out= tensor for parameter {index} has shape {list(output.shape)}, expected {expected}")
                    if output.dtype != self.params[index].torch_dtype():
                        raise ValueError(
                            f"out= tensor for parameter {index} has dtype {output.dtype}, expected {self.params[index].torch_dtype()}"
                        )
            for output, index in zip(outputs, self.result_idx):
                tensors[index] = output

            values = [tensor.data_ptr() if isinstance(tensor, torch.Tensor) else int(tensor) for tensor in tensors]
            values.extend(self._extent_values(tensors))
            self.module.launch(*values, grid=self._grid_at_launch(tensors), stream=stream, device=device)
            return outputs[0] if len(outputs) == 1 else outputs

        return kernel

    def _extent_values(self, tensors: list[Any]) -> list[int]:
        """Launch values of the trailing extent parameters, in bound order."""

        values = []
        for position, axis in self.symbolic_extents:
            values.append(self._tensor_extent(tensors, position, axis))
        return values

    @staticmethod
    def _tensor_extent(tensors: list[Any], position: int, axis: int) -> int:
        tensor = tensors[position] if position < len(tensors) else None
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"the txda backend needs the tensor at parameter {position} to resolve a dynamic extent on axis {axis}")
        return int(tensor.shape[axis])

    def _extent_value_map(self, tensors: list[Any]) -> dict[str, int]:
        """Values of the symbolic buffer extents, keyed by name, for the grid."""

        values: dict[str, int] = {}
        for name, (position, axis) in self._grid_vars.items():
            values[name] = self._tensor_extent(tensors, position, axis)
        return values

    def _grid_at_launch(self, tensors: list[Any]) -> tuple[int, int, int]:
        """Resolve a symbolic grid axis from the call tensors.

        A block count is usually ``ceil(extent / tile)``, so the axis keeps its
        expression until launch: the buffer extents become constants and the
        expression is folded.
        """

        values = self._extent_value_map(tensors)
        resolved = []
        for extent in self.grid:
            if isinstance(extent, int):
                resolved.append(extent)
                continue
            substitutions = {var: tirx.IntImm(var.dtype, values[str(var.name)]) for var in self._expr_vars(extent)}
            folded = tvm.arith.Analyzer().simplify(tirx.stmt_functor.substitute(extent, substitutions))
            if not isinstance(folded, tirx.IntImm):
                raise ValueError(f"the txda backend could not fold launch-grid extent {extent!r} to a constant, got {folded!r}")
            resolved.append(int(folded.value))
        return tuple(resolved)

    def get_kernel_source(self, kernel_only: bool = True) -> str:
        return self.mlir_text

    @staticmethod
    def _cached_text(source: CachedTextSource | str | None) -> str:
        if source is None:
            return ""
        if isinstance(source, str):
            return source
        if source.text is not None:
            return source.text
        if source.path and Path(source.path).is_file():
            return Path(source.path).read_text()
        return ""

    @classmethod
    def from_database(
        cls,
        params: list[KernelParam],
        result_idx: list[int] | int | None,
        target: str | dict[str, object] | Target,
        func_or_mod: tirx.PrimFunc | tvm.IRModule,
        host_kernel_source: CachedTextSource | None = None,
        device_kernel_source: CachedTextSource | None = None,
        kernel_lib_path: str | None = None,
        verbose: bool = False,
        pass_configs: dict[str, Any] | None = None,
        compile_flags: list[str] | None = None,
    ):
        """Load a cached TX81 ELF and its intermediates without recompiling."""

        if not kernel_lib_path:
            raise FileNotFoundError("TX81 cache entry has no kernel library path")
        elf_path = Path(kernel_lib_path)
        if not elf_path.is_file():
            raise FileNotFoundError(f"TX81 cache entry has no kernel library: {kernel_lib_path}")
        intermediates = {}
        for name in ("tx81.mlir", "llvm.mlir", "kernel.ll"):
            path = elf_path.parent / name
            if path.is_file():
                intermediates[name] = path.read_text()
        return cls(
            params=params,
            result_idx=result_idx,
            target=target,
            func_or_mod=func_or_mod,
            verbose=verbose,
            pass_configs=pass_configs,
            compile_flags=compile_flags,
            kernel_artifact=KernelArtifact(elf=elf_path.read_bytes(), intermediates=intermediates),
            mlir_text=cls._cached_text(device_kernel_source),
        )
