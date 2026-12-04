# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

import os
import subprocess
from pathlib import Path

import pytest

import tilelang
import tilelang.language as T
from tilelang.tsingmicro.emit.emitter import emit_prim_func

ROOT = Path(__file__).resolve().parents[3]


@T.prim_func
def cumsum_1d_kernel(
    A: T.Tensor((8,), T.float32),
    B: T.Tensor((8,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((8,), T.float32)
        T.copy(A, a)
        T.cumsum(a, dim=0)
        T.copy(a, B)


@T.prim_func
def cumsum_2d_out_kernel(
    A: T.Tensor((4, 8), T.float32),
    B: T.Tensor((4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        o = T.alloc_shared((4, 8), T.float32)
        T.copy(A, a)
        T.cumsum(a, o, dim=1)
        T.copy(o, B)


@T.prim_func
def cumsum_2d_inplace_kernel(
    A: T.Tensor((4, 8), T.float32),
    B: T.Tensor((4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        T.copy(A, a)
        T.cumsum(a, dim=1)
        T.copy(a, B)


@T.prim_func
def cumsum_rank3_kernel(
    A: T.Tensor((2, 3, 4), T.float32),
    B: T.Tensor((2, 3, 4), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 3, 4), T.float32)
        T.copy(A, a)
        T.cumsum(a, dim=2)
        T.copy(a, B)


@T.prim_func
def cumsum_first_axis_kernel(
    A: T.Tensor((4, 8), T.float32),
    B: T.Tensor((4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        T.copy(A, a)
        T.cumsum(a, dim=0)
        T.copy(a, B)


@T.prim_func
def cumsum_reverse_kernel(
    A: T.Tensor((8,), T.float32),
    B: T.Tensor((8,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((8,), T.float32)
        T.copy(A, a)
        T.cumsum(a, dim=0, reverse=True)
        T.copy(a, B)


def _narrow_cumsum_kernel(dtype):
    @T.prim_func
    def kernel(A: T.Tensor((4, 8), dtype), B: T.Tensor((4, 8), dtype)):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((4, 8), dtype)
            T.copy(A, a)
            T.cumsum(a, dim=1)
            T.copy(a, B)

    return kernel


def _reverse_cumsum_kernel(rows, dtype, cols=8):
    @T.prim_func
    def kernel(A: T.Tensor((rows, cols), dtype), B: T.Tensor((rows, cols), dtype)):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((rows, cols), dtype)
            T.copy(A, a)
            T.cumsum(a, dim=1, reverse=True)
            T.copy(a, B)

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


def test_emit_cumsum():
    text = emit_prim_func(cumsum_2d_out_kernel)
    assert "xta.cumsum" in text
    assert "axis = 1 : i32" in text


def test_lower_cumsum(tmp_path):
    text = _lower(tmp_path, cumsum_2d_out_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "tx81.cumsum" in text.stdout
    assert "tx81.addvv" in text.stdout


def test_lower_cumsum_to_crt(tmp_path):
    text = _lower(
        tmp_path,
        cumsum_1d_kernel,
        "--xta-spm-allocate",
        "--xta-to-tx81",
        "--tx81-to-llvm",
    )
    assert text.returncode == 0, text.stderr
    assert "llvm.call @__CumsumPad" in text.stdout


@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
def test_lower_narrow_cumsum(tmp_path, dtype):
    # K51: the CRT scan path is byte/format generic, so f16/bf16 lower too.
    completed = _lower(tmp_path, _narrow_cumsum_kernel(dtype), "--xta-spm-allocate", "--xta-to-tx81")
    assert completed.returncode == 0, completed.stderr
    assert "tx81.cumsum" in completed.stdout


def test_lower_cumsum_outer_axis(tmp_path):
    # K74: the CRT scans a non-innermost axis through the same op.
    text = _lower(tmp_path, cumsum_first_axis_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "tx81.cumsum" in text.stdout
    assert "axis = 0 : i32" in text.stdout


def test_lower_cumsum_reverse(tmp_path):
    text = _lower(tmp_path, cumsum_reverse_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "tx81.cumsum" in text.stdout
    assert "reverse = 1" in text.stdout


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


@pytest.mark.parametrize(
    ("kernel", "shape"),
    [
        (cumsum_1d_kernel, (8,)),
        (cumsum_2d_out_kernel, (4, 8)),
        (cumsum_2d_inplace_kernel, (4, 8)),
        (cumsum_rank3_kernel, (2, 3, 4)),
    ],
)
def test_cumsum_device(txda_device: int, kernel, shape):
    import torch

    dst = tilelang.compile(kernel, target="tx81", execution_backend="txda")
    count = 1
    for dim in shape:
        count *= dim
    a = torch.arange(count, dtype=torch.float32, device="txda").reshape(shape) - 3.0
    b = torch.full(shape, -1.0, dtype=torch.float32, device="txda")
    dst(a, b)
    torch.txda.synchronize()
    assert torch.equal(b, torch.cumsum(a, dim=-1))


@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
def test_cumsum_narrow_dtype_device(txda_device: int, dtype):
    import torch

    torch_dtype = getattr(torch, str(dtype))
    dst = tilelang.compile(_narrow_cumsum_kernel(dtype), target="tx81", execution_backend="txda")
    # Small integers are exact in f16/bf16, so the scan result is exact.
    a = torch.arange(32, dtype=torch.float32, device="txda").reshape(4, 8).sub(3.0).to(torch_dtype)
    b = torch.full((4, 8), -1.0, dtype=torch_dtype, device="txda")
    dst(a, b)
    torch.txda.synchronize()
    assert torch.equal(b, torch.cumsum(a, dim=1))


@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16])
@pytest.mark.parametrize("rows", [2, 4, 8])
def test_cumsum_reverse_device(txda_device: int, dtype, rows):
    import torch

    torch_dtype = getattr(torch, str(dtype))
    dst = tilelang.compile(_reverse_cumsum_kernel(rows, dtype), target="tx81", execution_backend="txda")
    a = (torch.arange(rows * 8, dtype=torch.float32, device="txda").reshape(rows, 8) - 5.0).to(torch_dtype)
    b = torch.full((rows, 8), -1.0, dtype=torch_dtype, device="txda")
    dst(a, b)
    torch.txda.synchronize()
    assert torch.equal(b, a.flip(-1).cumsum(-1).flip(-1))


@pytest.mark.parametrize(("rows", "cols"), [(1, 1), (2, 5), (8, 5), (2, 7), (8, 7), (4, 3)])
def test_cumsum_reverse_shapes_device(txda_device: int, rows, cols):
    import torch

    # Non-power-of-two and single-element rows exercise the final-step and
    # n == 1 branches of the mirrored scan.
    dst = tilelang.compile(_reverse_cumsum_kernel(rows, T.float32, cols), target="tx81", execution_backend="txda")
    a = torch.arange(rows * cols, dtype=torch.float32, device="txda").reshape(rows, cols) - 3.0
    b = torch.full((rows, cols), -1.0, dtype=torch.float32, device="txda")
    dst(a, b)
    torch.txda.synchronize()
    assert torch.equal(b, a.flip(-1).cumsum(-1).flip(-1))


def test_cumsum_1d_reverse_device(txda_device: int):
    import torch

    dst = tilelang.compile(cumsum_reverse_kernel, target="tx81", execution_backend="txda")
    a = torch.arange(8, dtype=torch.float32, device="txda") - 3.0
    b = torch.full((8,), -1.0, dtype=torch.float32, device="txda")
    dst(a, b)
    torch.txda.synchronize()
    assert torch.equal(b, a.flip(-1).cumsum(-1).flip(-1))


def _axis_cumsum_kernel(shape, axis, dtype, reverse):
    @T.prim_func
    def kernel(A: T.Tensor(shape, dtype), B: T.Tensor(shape, dtype)):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared(shape, dtype)
            T.copy(A, a)
            T.cumsum(a, dim=axis, reverse=reverse)
            T.copy(a, B)

    return kernel


@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16])
@pytest.mark.parametrize(
    ("shape", "axis"),
    [
        ((4, 8), 0),
        ((2, 3, 4), 0),
        ((2, 3, 4), 1),
        ((3, 5, 7), 1),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_cumsum_axis_device(txda_device: int, dtype, shape, axis, reverse):
    # K74: scan a non-innermost axis; small integers are exact in every dtype.
    import torch

    torch_dtype = getattr(torch, str(dtype))
    dst = tilelang.compile(_axis_cumsum_kernel(shape, axis, dtype, reverse), target="tx81", execution_backend="txda")
    count = 1
    for dim in shape:
        count *= dim
    # Every partial sum stays within +-15, which is exact in f16/bf16.
    a = (torch.arange(count, dtype=torch.float32).remainder(7).reshape(shape) - 3.0).to(torch_dtype).to("txda")
    b = torch.full(shape, -1.0, dtype=torch_dtype, device="txda")
    dst(a, b)
    torch.txda.synchronize()

    values = a.float().cpu()
    if reverse:
        values = torch.flip(values, [axis])
    expected = torch.cumsum(values, dim=axis)
    if reverse:
        expected = torch.flip(expected, [axis])
    assert torch.equal(b.float().cpu(), expected)
