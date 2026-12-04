"""TileOPs group/instance/fused/adaptive normalization served by the tsm target."""

import os

import pytest

tileops_tsm = pytest.importorskip("tileops_tsm")

try:
    tileops_tsm.register()
except Exception as exc:  # missing TileOPs checkout or toolchain
    pytest.skip(f"tsm target unavailable: {exc}", allow_module_level=True)

import torch  # noqa: E402
import torch_txda  # noqa: E402,F401  (registers the txda device module)
import torch.nn.functional as F  # noqa: E402

tileops = pytest.importorskip("tileops")

from tileops.norm import (  # noqa: E402
    AdaLayerNormFwdOp,
    AdaLayerNormZeroFwdOp,
    FusedAddLayerNormFwdOp,
    FusedAddRMSNormFwdOp,
    GroupNormFwdOp,
    InstanceNormFwdOp,
)

TOL = {torch.float16: 1e-2, torch.bfloat16: 2e-2, torch.float32: 1e-5}
FLOAT = [torch.float16, torch.bfloat16, torch.float32]
HALF = [torch.float16, torch.bfloat16]


@pytest.fixture(scope="module", autouse=True)
def txda_device() -> None:
    if not os.environ.get("TXDA_VISIBLE_DEVICES"):
        pytest.skip("set TXDA_VISIBLE_DEVICES (e.g. 24) to run TX81 device tests")
    if not torch.txda.is_available() or torch.txda.device_count() == 0:
        pytest.skip("no usable TX81 device")
    torch.txda.set_device(0)


def _close(name: str, got, ref, dtype: torch.dtype) -> None:
    torch.txda.synchronize()
    got = got.float().cpu()
    ref = ref.float().cpu()
    tol = TOL[dtype]
    torch.testing.assert_close(got, ref, rtol=tol, atol=tol, msg=lambda text: f"{name}: {text}")


@pytest.mark.parametrize("dtype", FLOAT)
@pytest.mark.parametrize("affine", [False, True])
def test_group_norm(dtype: torch.dtype, affine: bool) -> None:
    x = torch.randn(8, 128, 32, 32, dtype=dtype, device="txda")
    if affine:
        w = torch.randn(128, dtype=dtype, device="txda")
        b = torch.randn(128, dtype=dtype, device="txda")
        out = GroupNormFwdOp(num_groups=32)(x, w, b)
        ref = F.group_norm(x.float(), 32, w.float(), b.float(), 1e-5)
    else:
        out = GroupNormFwdOp(num_groups=32)(x)
        ref = F.group_norm(x.float(), 32, None, None, 1e-5)
    _close("groupnorm", out, ref, dtype)


@pytest.mark.parametrize("dtype", FLOAT)
def test_instance_norm(dtype: torch.dtype) -> None:
    x = torch.randn(8, 128, 32, 32, dtype=dtype, device="txda")
    w = torch.randn(128, dtype=dtype, device="txda")
    b = torch.randn(128, dtype=dtype, device="txda")
    out = InstanceNormFwdOp()(x, None, None, w, b)
    ref = F.instance_norm(x.float(), None, None, w.float(), b.float(), True, 0.1, 1e-5)
    _close("instancenorm", out, ref, dtype)


@pytest.mark.parametrize("dtype", HALF)
def test_fused_add_rms_norm(dtype: torch.dtype) -> None:
    x = torch.randn(2048, 4096, dtype=dtype, device="txda")
    residual = torch.randn(2048, 4096, dtype=dtype, device="txda")
    weight = torch.randn(4096, dtype=dtype, device="txda")
    summed = x.float() + residual.float()
    out, residual_out = FusedAddRMSNormFwdOp(eps=1e-6)(x, residual, weight)
    ref = summed * torch.rsqrt(summed.pow(2).mean(1, keepdim=True) + 1e-6) * weight.float()
    _close("fused-add rms output", out, ref, dtype)
    _close("fused-add rms residual", residual_out, summed, dtype)


@pytest.mark.parametrize("dtype", HALF)
def test_fused_add_layer_norm(dtype: torch.dtype) -> None:
    x = torch.randn(2048, 4096, dtype=dtype, device="txda")
    residual = torch.randn(2048, 4096, dtype=dtype, device="txda")
    weight = torch.randn(4096, dtype=dtype, device="txda")
    bias = torch.randn(4096, dtype=dtype, device="txda")
    summed = x.float() + residual.float()
    out, residual_out = FusedAddLayerNormFwdOp(eps=1e-6)(x, residual, weight, bias)
    ref = F.layer_norm(summed, (4096,), weight.float(), bias.float(), 1e-6)
    _close("fused-add layer output", out, ref, dtype)
    _close("fused-add layer residual", residual_out, summed, dtype)


@pytest.mark.parametrize("dtype", FLOAT)
@pytest.mark.parametrize("zero", [False, True])
def test_ada_layer_norm(dtype: torch.dtype, zero: bool) -> None:
    x = torch.randn(2048, 4096, dtype=dtype, device="txda")
    scale = torch.randn(2048, 4096, dtype=dtype, device="txda")
    shift = torch.randn(2048, 4096, dtype=dtype, device="txda")
    base = F.layer_norm(x.float(), (4096,), None, None, 1e-5)
    expected = scale.float() * base + shift.float()
    if zero:
        gate = torch.randn(2048, 4096, dtype=dtype, device="txda")
        out = AdaLayerNormZeroFwdOp()(x, scale, shift, gate)
        expected = gate.float() * expected
    else:
        out = AdaLayerNormFwdOp()(x, scale, shift)
    _close("ada layernorm", out, expected, dtype)
