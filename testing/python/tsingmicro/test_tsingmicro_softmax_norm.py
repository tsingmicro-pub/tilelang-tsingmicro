# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""End-to-end softmax and RMSNorm kernels on the TX81 device.

These exercise the transcendental/activation unary ops together with the
reduce and outer-broadcast paths (K18/K76/K77/K78).
"""

import os

import pytest

import tilelang
import tilelang.language as T

ROWS = 4


def softmax_kernel(rows, cols, dtype):
    @T.prim_func
    def kernel(A: T.Tensor((rows, cols), dtype), C: T.Tensor((rows, cols), dtype)):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((rows, cols), dtype)
            row_max = T.alloc_shared((rows,), dtype)
            row_sum = T.alloc_shared((rows,), dtype)
            T.copy(A, a)
            T.reduce_max(a, row_max, dim=1, clear=True)
            for i, j in T.Parallel(rows, cols):
                a[i, j] = T.exp(a[i, j] - row_max[i])
            T.reduce_sum(a, row_sum, dim=1, clear=True)
            for i, j in T.Parallel(rows, cols):
                a[i, j] = a[i, j] / row_sum[i]
            T.copy(a, C)

    return kernel


def rmsnorm_kernel(rows, cols, dtype):
    @T.prim_func
    def kernel(A: T.Tensor((rows, cols), dtype), C: T.Tensor((rows, cols), dtype)):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((rows, cols), dtype)
            sq = T.alloc_shared((rows, cols), dtype)
            rms = T.alloc_shared((rows,), dtype)
            inv = T.alloc_shared((rows,), dtype)
            T.copy(A, a)
            for i, j in T.Parallel(rows, cols):
                sq[i, j] = a[i, j] * a[i, j]
            T.reduce_sum(sq, rms, dim=1, clear=True)
            for i in T.Parallel(rows):
                inv[i] = T.rsqrt(rms[i] * (1.0 / cols) + 1e-5)
            for i, j in T.Parallel(rows, cols):
                a[i, j] = a[i, j] * inv[i]
            T.copy(a, C)

    return kernel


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
        pytest.skip("no usable TX81 device; set TXDA_VISIBLE_DEVICES (e.g., 26)")
    return device


def _compile(kernel):
    return tilelang.compile(kernel, target="tx81", execution_backend="txda")


@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16])
@pytest.mark.parametrize("cols", [128, 1024])
def test_softmax_device(txda_device: int, dtype, cols):
    import torch

    torch_dtype = getattr(torch, str(dtype))
    dst = _compile(softmax_kernel(ROWS, cols, dtype))
    torch.manual_seed(0)
    a = (torch.randn(ROWS, cols) * 2.0).to(torch_dtype).to("txda")
    c = torch.zeros((ROWS, cols), dtype=torch_dtype, device="txda")
    dst(a, c)
    torch.txda.synchronize()

    x = a.float().cpu()
    expected = torch.softmax(x, dim=1)
    actual = c.float().cpu()
    # The f32 path is limited by the CT divider (~10 mantissa bits).
    tolerance = {
        T.float32: (2e-3, 2e-3),
        T.float16: (5e-2, 2e-3),
        T.bfloat16: (6e-2, 2e-3),
    }[dtype]
    assert torch.allclose(actual, expected, rtol=tolerance[0], atol=tolerance[1])


@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16])
@pytest.mark.parametrize("cols", [128, 512])
def test_rmsnorm_device(txda_device: int, dtype, cols):
    import torch

    torch_dtype = getattr(torch, str(dtype))
    dst = _compile(rmsnorm_kernel(ROWS, cols, dtype))
    torch.manual_seed(0)
    a = (torch.randn(ROWS, cols) * 2.0).to(torch_dtype).to("txda")
    c = torch.zeros((ROWS, cols), dtype=torch_dtype, device="txda")
    dst(a, c)
    torch.txda.synchronize()

    x = a.float().cpu()
    expected = x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5)
    actual = c.float().cpu()
    tolerance = {
        T.float32: (1e-5, 1e-5),
        T.float16: (5e-3, 5e-3),
        T.bfloat16: (2e-2, 3e-2),
    }[dtype]
    assert torch.allclose(actual, expected, rtol=tolerance[0], atol=tolerance[1])
