# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

import os

import pytest

import tilelang.language as T
from tilelang.tsingmicro.emit.emitter import EmitError, emit_prim_func


@T.prim_func
def copy_kernel(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        shared = T.alloc_shared((16,), T.float32)
        T.copy(A, shared)
        T.copy(shared, B)


@T.prim_func
def fill_kernel(
    A: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        T.fill(A, 1.0)


def _select_device() -> int | None:
    """Return the working logical device selected by the test runner."""
    if not os.environ.get("TXDA_VISIBLE_DEVICES"):
        return None
    try:
        import torch
        import torch_txda  # noqa: F401
    except Exception:
        return None
    if not torch.txda.is_available() or torch.txda.device_count() == 0:
        return None
    try:
        torch.txda.set_device(0)
        probe = torch.zeros(1, dtype=torch.float32, device="txda")
        torch.txda.synchronize()
        del probe
        return 0
    except Exception:
        return None


@pytest.fixture(scope="module")
def txda_device() -> int:
    device = _select_device()
    if device is None:
        pytest.skip("no usable TX81 device; set TXDA_VISIBLE_DEVICES (e.g. 26)")
    return device


def test_emitter_copy_kernel_on_device(txda_device: int):
    from tilelang.tsingmicro import TxdaModule, current_stream
    from tilelang.tsingmicro.compile import compile_kernel

    import torch

    text = emit_prim_func(copy_kernel)
    elf = compile_kernel(
        text,
        "kernel",
        passes=(
            "--xta-spm-allocate",
            "--xta-to-tx81",
            "--tx81-to-llvm",
        ),
    )
    module = TxdaModule(elf, "kernel", device=txda_device)
    src = torch.arange(16, dtype=torch.float32, device="txda")
    dst = torch.zeros(16, dtype=torch.float32, device="txda")
    module.launch(
        src.data_ptr(),
        dst.data_ptr(),
        stream=current_stream(txda_device),
        device=txda_device,
    )
    torch.txda.synchronize()
    assert torch.equal(src, dst)


def test_emitter_fill_kernel_on_device(txda_device: int):
    from tilelang.tsingmicro import TxdaModule, current_stream
    from tilelang.tsingmicro.compile import compile_kernel

    import torch

    text = emit_prim_func(fill_kernel)
    elf = compile_kernel(
        text,
        "kernel",
        passes=(
            "--xta-spm-allocate",
            "--xta-to-tx81",
            "--tx81-to-llvm",
        ),
    )
    module = TxdaModule(elf, "kernel", device=txda_device)
    dst = torch.zeros(16, dtype=torch.float32, device="txda")
    module.launch(
        dst.data_ptr(),
        stream=current_stream(txda_device),
        device=txda_device,
    )
    torch.txda.synchronize()
    assert torch.equal(dst, torch.ones(16, dtype=torch.float32, device="txda"))


@T.prim_func
def two_stage_kernel(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
):
    # The two shared buffers have disjoint lifetimes, so the allocator reuses
    # one SPM region for both (T5.2).
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        b = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        T.copy(a, B)
        T.copy(A, b)
        T.copy(b, B)


def test_emitter_reused_buffer_on_device(txda_device: int):
    import tilelang

    import torch

    dst = tilelang.compile(two_stage_kernel, target="tx81", execution_backend="txda")
    a = torch.arange(16, dtype=torch.float32, device="txda")
    b = torch.zeros(16, dtype=torch.float32, device="txda")
    dst(a, b)
    torch.txda.synchronize()
    assert torch.equal(b, a)


def test_isolated_emit_matches_in_process(monkeypatch):
    # TILELANG_TSM_ISOLATE=1 moves the native builder to a subprocess; the
    # emitted text must be identical (K29).
    in_process = emit_prim_func(copy_kernel)
    monkeypatch.setenv("TILELANG_TSM_ISOLATE", "1")
    isolated = emit_prim_func(copy_kernel)
    assert isolated == in_process


def test_isolated_emit_reports_worker_failure(monkeypatch):
    import subprocess

    def fail(*args, **kwargs):
        return subprocess.CompletedProcess(args=args, returncode=139, stdout="", stderr="segfault")

    monkeypatch.setenv("TILELANG_TSM_ISOLATE", "1")
    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(EmitError, match="isolated emitter failed"):
        emit_prim_func(copy_kernel)


def test_isolated_emit_times_out(monkeypatch):
    import subprocess

    def hang(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="worker", timeout=1)

    monkeypatch.setenv("TILELANG_TSM_ISOLATE", "1")
    monkeypatch.setattr(subprocess, "run", hang)
    with pytest.raises(EmitError, match="timed out"):
        emit_prim_func(copy_kernel)
