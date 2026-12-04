# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""TX81 device codegen: TIRX to ``xta`` MLIR to a RISC-V ELF."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from tvm import IRModule
from tvm.target import Target

if TYPE_CHECKING:
    from .compile import KernelArtifact

# The compiled artifact is handed to the txda JIT adapter in the same process.
# The persistent copy is written by the TX81 kernel cache, not into the TIR
# module. The emitted MLIR function and the linked ELF entry are always named
# "kernel", so the in-process handoff uses that key.
_ARTIFACTS: dict[str, object] = {}
ARTIFACT_KEY = "kernel"


def _debug_logging_enabled() -> bool:
    """Return whether the TileLang log level is DEBUG.

    The barrier pass prints its hazard report only at DEBUG. The pass list is
    the only channel into the MLIR pipeline, so the level is resolved here
    rather than read inside the pass (the debug print APIs are compiled out of
    the Release LLVM).
    """

    return logging.getLogger("tilelang").isEnabledFor(logging.DEBUG)


def device_passes(async_mode: bool | None = None, prepacked: list[int] | None = None) -> tuple[str, ...]:
    """Return the single TX81 device pass list for JIT dialect lowering.

    This is the **only** pass list the TX81 JIT may use. Both the in-process
    ``run_mlir_pipeline`` path and the optional ``TSM_OPT`` CLI fallback must
    consume these exact ``tsm-opt`` argv strings so optimization stays
    identical. Callers must not assemble a parallel pass list by hand.

    The barrier pass runs on the tx81 IR so it sees the lowering-internal
    channel norm, dechannel, and gather-scatter ops. It inserts only the
    barriers that the hardware ordering does not cover.

    The barrier pass and the gather-scatter lowering must agree on the async
    mode, so both options are derived from one flag here. The barrier report
    is diagnostic only: it is enabled when TileLang logging is at DEBUG
    (``tilelang.set_log_level("DEBUG")``) and stays silent otherwise.
    """

    if async_mode is None:
        # The async gather-scatter entry is the default: the synchronous
        # entry's full worker drain hurts performance. Set
        # TSM_ASYNC_GATHER_SCATTER=0 to fall back to the synchronous entry
        # when diagnosing a new problem.
        async_mode = os.environ.get("TSM_ASYNC_GATHER_SCATTER", "1") != "0"
    barrier_options = []
    tx81_to_llvm = "--tx81-to-llvm"
    if async_mode:
        barrier_options.append("gather-scatter-async=true")
        tx81_to_llvm += "=async-gather-scatter=true"
    if _debug_logging_enabled():
        barrier_options.append("debug=true")
    # Experimental barrier policy, keyed by TSM_BARRIER_MODE:
    #   full        - every rule (default)
    #   no-producer - skip the GEMM -> gap-op read wait (A)
    #   minimal     - treat gap ops as ordinary data ops (B/C)
    barrier_mode = os.environ.get("TSM_BARRIER_MODE", "full")
    if barrier_mode == "no-producer":
        barrier_options.append("skip-producer-sync=true")
    elif barrier_mode == "skip-norm-gemm":
        barrier_options.append("skip-gap-sync-before-ne=true")
    elif barrier_mode == "skip-gap-before-dma":
        barrier_options.append("skip-gap-sync-before-dma=true")
    elif barrier_mode == "minimal":
        barrier_options.append("minimal=true")
    elif barrier_mode != "full":
        raise ValueError(
            f"unknown TSM_BARRIER_MODE {barrier_mode!r}; use full, no-producer, skip-norm-gemm, skip-gap-before-dma, or minimal"
        )
    barrier = "--tx81-insert-barrier"
    if barrier_options:
        # MLIR pass options are space separated inside the value.
        barrier += "=" + " ".join(barrier_options)
    assert ("gather-scatter-async=true" in barrier) == ("async-gather-scatter=true" in tx81_to_llvm), (
        "the barrier and gather-scatter async modes must match"
    )
    # A strided tile copy uses one 4-D DMA descriptor. Set
    # TSM_STRIDED_DMA_ROWS=1 to compare against one 1-D DMA per outer row.
    lower_options = []
    if os.environ.get("TSM_STRIDED_DMA_ROWS", "0") != "0":
        lower_options.append("strided-dma-rows=true")
    if os.environ.get("TSM_INT8_ROUND_NEAREST", "0") != "0":
        # Quantization needs round-to-nearest-even for its f32 -> int8 store.
        lower_options.append("int8-round-nearest=true")
    lower = "--xta-to-tx81"
    if lower_options:
        lower += "=" + " ".join(lower_options)
    allocate = "--xta-spm-allocate"
    if prepacked:
        # The allocator stamps `xta.layout = channel_blocked` on these
        # parameters so the rest of the pipeline sees pre-packed inputs.
        indices = ",".join(str(index) for index in prepacked)
        allocate += f"=prepacked={indices}"
    return (
        allocate,
        lower,
        barrier,
        tx81_to_llvm,
    )


class _TX81SourceModule:
    """Minimal codegen module carrying the emitted MLIR source."""

    def __init__(self, source: str) -> None:
        self._source = source

    def inspect_source(self) -> str:
        return self._source


def _device_func(mod: IRModule):
    functions = list(mod.functions.items())
    if len(functions) != 1:
        raise ValueError(f"the TX81 backend compiles exactly one device function per module, got {len(functions)}")
    return functions[0][1]


def _prepacked_params(mod: IRModule) -> list[int]:
    """Which parameters, if any, arrive in the engine's blocked layout.

    The documented switch is ``pass_configs={"tl.tx81_prepacked_b": index}``;
    ``TSM_PREPACKED_PARAMS=0,1`` (or the older single ``TSM_PREPACKED_B``) is
    the prototype path used by the probes and tests.
    """

    func = _device_func(mod)
    configs = func.attrs.get("tilelang_pass_configs") if func.attrs else None
    if configs is not None:
        try:
            value = configs["tl.tx81_prepacked_b"]
        except (KeyError, TypeError):
            value = None
        if value is not None:
            return [int(value)]
    raw = os.environ.get("TSM_PREPACKED_PARAMS")
    if raw in (None, ""):
        raw = os.environ.get("TSM_PREPACKED_B")
    if raw in (None, "", "-1"):
        return []
    return [int(part) for part in raw.split(",") if part.strip()]


def emit_tx81(mod: IRModule, target: Target) -> _TX81SourceModule:
    """Emit the ``xta`` MLIR for the device function without compiling an ELF."""

    from .emit.emitter import emit_prim_func

    return _TX81SourceModule(emit_prim_func(_device_func(mod), prepacked_params=_prepacked_params(mod)))


def build_tx81(mod: IRModule, target: Target) -> _TX81SourceModule:
    """Emit ``xta`` for the device function and compile it to an ELF."""

    from .compile import compile_kernel_artifact
    from .emit.emitter import emit_prim_func

    prepacked = _prepacked_params(mod)
    text = emit_prim_func(_device_func(mod), prepacked_params=prepacked)
    _ARTIFACTS[ARTIFACT_KEY] = compile_kernel_artifact(text, "kernel", passes=device_passes(prepacked=prepacked))
    return _TX81SourceModule(text)


def take_artifact(name: str) -> KernelArtifact | None:
    """Consume the artifact compiled for *name*, if codegen ran in this process."""

    return _ARTIFACTS.pop(name, None)
