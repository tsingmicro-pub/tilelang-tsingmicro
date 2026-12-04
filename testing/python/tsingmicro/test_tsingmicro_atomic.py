# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

import os
import subprocess
from pathlib import Path

import pytest

import tilelang
import tilelang.language as T
import tilelang.tsingmicro.language as TX
from tilelang.tsingmicro.emit.emitter import emit_prim_func

ROOT = Path(__file__).resolve().parents[3]


@T.prim_func
def atomic_add_kernel(A: T.Tensor((16,), T.float32), C: T.Tensor((16,), T.float32)):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        T.atomic_add(C, a)


@T.prim_func
def atomic_max_kernel(A: T.Tensor((16,), T.float32), C: T.Tensor((16,), T.float32)):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        T.atomic_max(C, a)


@T.prim_func
def atomic_min_kernel(A: T.Tensor((16,), T.float32), C: T.Tensor((16,), T.float32)):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        T.atomic_min(C, a)


@T.prim_func
def atomic_add_16tiles_kernel(A: T.Tensor((16,), T.float32), C: T.Tensor((16,), T.float32)):
    with T.Kernel(16, threads=32):
        a = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        T.atomic_add(C, a)


def _atomic_mul_kernel(dtype, tiles=1):
    @T.prim_func
    def kernel(A: T.Tensor((16,), dtype), C: T.Tensor((16,), dtype)):
        with T.Kernel(tiles, threads=32):
            a = T.alloc_shared((16,), dtype)
            T.copy(A, a)
            TX.atomic_mul(C, a)

    return kernel


def _tsm_opt() -> Path | None:
    for candidate in (
        ROOT / "build-tsm-opt" / "bin" / "tsm-opt",
        ROOT / "tilelang" / "tsingmicro" / "build" / "bin" / "tsm-opt",
    ):
        if candidate.is_file():
            return candidate
    return None


def _lower(tmp_path: Path, kernel, *passes: str):
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt not built; run ./build_tsm_mlir.sh (full build)")
    source = tmp_path / f"{kernel.attrs['global_symbol']}.mlir"
    source.write_text(emit_prim_func(kernel))
    return subprocess.run([str(tool), str(source), *passes], capture_output=True, text=True)


def test_emit_atomic():
    assert "xta.atomic" in emit_prim_func(atomic_add_kernel)


def test_lower_atomic_sequence(tmp_path):
    text = _lower(tmp_path, atomic_add_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    for op in (
        "tx81.atomic_barrier_in",
        "tx81.rdma1d",
        "tx81.addvv",
        "tx81.wdma1d",
        "tx81.atomic_barrier_out",
    ):
        assert op in text.stdout


def test_lower_atomic_to_crt(tmp_path):
    text = _lower(
        tmp_path,
        atomic_max_kernel,
        "--xta-spm-allocate",
        "--xta-to-tx81",
        "--tx81-to-llvm",
    )
    assert text.returncode == 0, text.stderr
    assert "llvm.call @__AtomicBarrierIn" in text.stdout
    assert "llvm.call @__AtomicBarrierOut" in text.stdout
    assert "llvm.call @__MaxVV" in text.stdout


def test_lower_atomic_mul(tmp_path):
    text = _lower(tmp_path, _atomic_mul_kernel(T.float32), "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    for op in ("tx81.atomic_barrier_in", "tx81.mulvv", "tx81.atomic_barrier_out"):
        assert op in text.stdout

    lowered = _lower(
        tmp_path,
        _atomic_mul_kernel(T.float32),
        "--xta-spm-allocate",
        "--xta-to-tx81",
        "--tx81-to-llvm",
    )
    assert lowered.returncode == 0, lowered.stderr
    assert "llvm.call @__MulVV" in lowered.stdout


def _select_device() -> int | None:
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
        pytest.skip("no usable TX81 device; set TXDA_VISIBLE_DEVICES (e.g. 24)")
    return device


def _compile(kernel):
    return tilelang.compile(kernel, target="tx81", execution_backend="txda")


@pytest.mark.parametrize(
    ("kernel", "reference"),
    [
        (atomic_add_kernel, lambda init, a: init + a),
        (atomic_max_kernel, lambda init, a: torch_maximum(init, a)),
        (atomic_min_kernel, lambda init, a: torch_minimum(init, a)),
    ],
)
def test_atomic_device(txda_device: int, kernel, reference):
    import torch

    dst = _compile(kernel)
    a = torch.arange(16, dtype=torch.float32, device="txda")
    c = torch.full((16,), 10.0, dtype=torch.float32, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    assert torch.equal(c, reference(torch.full_like(a, 10.0), a))


def torch_maximum(a, b):
    import torch

    return torch.maximum(a, b)


def torch_minimum(a, b):
    import torch

    return torch.minimum(a, b)


def test_atomic_16tiles(txda_device: int):
    import torch

    dst = _compile(atomic_add_16tiles_kernel)
    a = torch.arange(16, dtype=torch.float32, device="txda")
    c = torch.zeros(16, dtype=torch.float32, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    assert torch.equal(c, a * 16.0)


@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16])
@pytest.mark.parametrize("tiles", [1, 16])
def test_atomic_mul_device(txda_device: int, dtype, tiles):
    import torch

    torch_dtype = getattr(torch, str(dtype))
    dst = _compile(_atomic_mul_kernel(dtype, tiles))
    a = (torch.arange(16, dtype=torch.float32, device="txda").remainder(3) + 1).to(torch_dtype)
    c = torch.full((16,), 1.0, dtype=torch_dtype, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    assert torch.equal(c, (a.float() ** tiles).to(torch_dtype))
