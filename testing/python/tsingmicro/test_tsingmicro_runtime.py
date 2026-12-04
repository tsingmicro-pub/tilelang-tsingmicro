# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

import os
from pathlib import Path

import pytest

import tilelang.language as T

MLIR_TESTS = Path(__file__).resolve().parents[2] / "tsingmicro"
KERNEL = MLIR_TESTS / "copy_kernel.mlir"
FILL_KERNEL = MLIR_TESTS / "fill_kernel.mlir"


def _compile(path: Path, name: str):
    from tilelang.tsingmicro.compile import compile_kernel

    return compile_kernel(path.read_text(), name)


def _select_device() -> int | None:
    """Return the working logical device selected by the test runner.

    The runner probes physical devices 26, 24, and 28 in separate processes and
    exposes the first working one through TXDA_VISIBLE_DEVICES. Keeping the
    process to one visible device avoids the TXDA allocator's multi-device
    allocate/free path.
    """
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


def test_compile_copy_kernel():
    elf = _compile(KERNEL, "copy")
    assert elf[:4] == b"\x7fELF"


def test_txda_copy_kernel(txda_device: int):
    from tilelang.tsingmicro import TxdaModule, current_stream

    import torch

    module = TxdaModule(_compile(KERNEL, "copy"), "copy", device=txda_device)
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


def test_txda_fill_kernel(txda_device: int):
    from tilelang.tsingmicro import TxdaModule, current_stream

    import torch

    module = TxdaModule(_compile(FILL_KERNEL, "fill"), "fill", device=txda_device)
    dst = torch.zeros(16, dtype=torch.float32, device="txda")
    module.launch(
        dst.data_ptr(),
        stream=current_stream(txda_device),
        device=txda_device,
    )
    torch.txda.synchronize()
    assert torch.equal(dst, torch.ones(16, dtype=torch.float32, device="txda"))


def test_xuantie_dir_picks_the_newest_version(tmp_path, monkeypatch):
    from tilelang.tsingmicro import compile as tx_compile

    # Lexicographic ordering puts V2.10.2 before V2.8.0; the version tuple
    # ordering must pick V2.10.2.
    for version in ("V2.8.0", "V2.10.2"):
        gcc = tmp_path / f"Xuantie-900-gcc-elf-newlib-x86_64-{version}" / "bin" / "riscv64-unknown-elf-gcc"
        gcc.parent.mkdir(parents=True)
        gcc.write_text("#!/bin/sh\nexit 0\n")
    monkeypatch.setenv("TX8_DEPS_ROOT", str(tmp_path))
    monkeypatch.delenv("TX81_XUANTIE_DIR", raising=False)
    assert tx_compile._xuantie_dir().name.endswith("V2.10.2")


def test_xuantie_dir_explicit_override(tmp_path, monkeypatch):
    from tilelang.tsingmicro import compile as tx_compile

    sdk = tmp_path / "sdk"
    (sdk / "bin").mkdir(parents=True)
    (sdk / "bin" / "riscv64-unknown-elf-gcc").write_text("")
    monkeypatch.setenv("TX81_XUANTIE_DIR", str(sdk))
    assert tx_compile._xuantie_dir() == sdk


def test_toolchain_run_times_out(tmp_path, monkeypatch):
    from tilelang.tsingmicro import compile as tx_compile

    script = tmp_path / "slow.sh"
    script.write_text("#!/bin/sh\nsleep 5\n")
    script.chmod(0o755)
    monkeypatch.setenv("TILELANG_TOOLCHAIN_TIMEOUT", "0.2")
    with pytest.raises(RuntimeError, match="timed out"):
        tx_compile._run([str(script)])


@T.prim_func
def toolchain_emit_kernel(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        shared = T.alloc_shared((16,), T.float32)
        T.copy(A, shared)
        T.copy(shared, B)


def test_emit_tx81_does_not_compile():
    from tilelang import tvm

    from tilelang.tsingmicro import codegen

    from tilelang.tsingmicro.backend import BACKEND

    codegen._ARTIFACTS.clear()
    source = codegen.emit_tx81(tvm.IRModule({"main": toolchain_emit_kernel}), None)
    assert "xta." in source.inspect_source()
    assert not codegen._ARTIFACTS
    # The "without compile" entry must not fall back to the compiling build.
    assert BACKEND.device_codegens["ext_dev"].build_without_compile is codegen.emit_tx81
