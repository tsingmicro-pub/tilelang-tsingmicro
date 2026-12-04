"""TileOPs wave-1 ops served by the tsm target on the TX81 device.

The op classes, their signature checks and the result checks are TileOPs'; the kernels are
the TX81 TileLang ones registered by ``tileops_tsm``.  Every comparison uses TileOPs'
tolerance for the dtype (float16/bfloat16 1e-3/1.6e-2, float32 1e-5).
"""

import os

import pytest

tileops_tsm = pytest.importorskip("tileops_tsm")

try:
    tileops_tsm.register()
except Exception as exc:  # missing TileOPs checkout or toolchain
    pytest.skip(f"tsm target unavailable: {exc}", allow_module_level=True)

import torch  # noqa: E402
import torch_txda  # noqa: E402,F401  (registers the txda device module)

tileops = pytest.importorskip("tileops")

from tileops.elementwise import AddFwdOp, ReLUFwdOp  # noqa: E402
from tileops.norm import LayerNormFwdOp, RMSNormFwdOp  # noqa: E402

TOL = {
    torch.float16: (1e-3, 1e-3),
    torch.bfloat16: (1.6e-2, 1.6e-2),
    torch.float32: (1e-5, 1e-5),
}


def _select_device() -> None:
    if not os.environ.get("TXDA_VISIBLE_DEVICES"):
        pytest.skip("set TXDA_VISIBLE_DEVICES (e.g. 24) to run TX81 device tests")
    if not torch.txda.is_available() or torch.txda.device_count() == 0:
        pytest.skip("no usable TX81 device")
    torch.txda.set_device(0)


@pytest.fixture(scope="module", autouse=True)
def txda_device() -> None:
    _select_device()


def _assert_close(name: str, got: torch.Tensor, ref: torch.Tensor, dtype: torch.dtype) -> None:
    rtol, atol = TOL[dtype]
    torch.txda.synchronize()
    torch.testing.assert_close(got.cpu().float(), ref.cpu().float(), rtol=rtol, atol=atol, msg=lambda text: f"{name}: {text}")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_add_same_shape(dtype: torch.dtype) -> None:
    a = torch.randn(512, 4096, dtype=dtype, device="txda")
    b = torch.randn(512, 4096, dtype=dtype, device="txda")
    out = AddFwdOp()(a, b)
    _assert_close("add", out, a.float() + b.float(), dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_add_broadcast(dtype: torch.dtype) -> None:
    a = torch.randn(512, 4096, dtype=dtype, device="txda")
    b = torch.randn(4096, dtype=dtype, device="txda")
    out = AddFwdOp()(a, b)
    _assert_close("add broadcast", out, a.float() + b.float(), dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_relu(dtype: torch.dtype) -> None:
    x = torch.randn(2048, 4096, dtype=dtype, device="txda")
    out = ReLUFwdOp()(x)
    _assert_close("relu", out, torch.relu(x.float()), dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_relu_inplace_aliases_input(dtype: torch.dtype) -> None:
    x = torch.randn(2048, 4096, dtype=dtype, device="txda")
    expected = torch.relu(x.float())
    out = ReLUFwdOp(inplace=True)(x)
    assert out.data_ptr() == x.data_ptr(), "an in-place result aliases its input"
    _assert_close("relu inplace", x, expected, dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("one_row", [False, True])
def test_rms_norm(dtype: torch.dtype, one_row: bool) -> None:
    rows = 1 if one_row else 2048
    x = torch.randn(rows, 4096, dtype=dtype, device="txda")
    w = torch.randn(4096, dtype=dtype, device="txda")
    out = RMSNormFwdOp(normalized_shape=(4096,), eps=1e-6)(x, w)
    ref = x.float() * torch.rsqrt(x.float().pow(2).mean(1, keepdim=True) + 1e-6) * w.float()
    _assert_close("rmsnorm", out, ref, dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rms_norm_without_weight(dtype: torch.dtype) -> None:
    x = torch.randn(2048, 4096, dtype=dtype, device="txda")
    out = RMSNormFwdOp(normalized_shape=(4096,), eps=1e-6)(x)
    ref = x.float() * torch.rsqrt(x.float().pow(2).mean(1, keepdim=True) + 1e-6)
    _assert_close("rmsnorm no weight", out, ref, dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("affine", [False, True])
def test_layer_norm(dtype: torch.dtype, affine: bool) -> None:
    x = torch.randn(1024, 4096, dtype=dtype, device="txda")
    if affine:
        w = torch.randn(4096, dtype=dtype, device="txda")
        b = torch.randn(4096, dtype=dtype, device="txda")
        out = LayerNormFwdOp(normalized_shape=(4096,), eps=1e-5)(x, w, b)
        ref = torch.nn.functional.layer_norm(x.float(), (4096,), w.float(), b.float(), 1e-5)
    else:
        out = LayerNormFwdOp(normalized_shape=(4096,), eps=1e-5)(x)
        ref = torch.nn.functional.layer_norm(x.float(), (4096,), None, None, 1e-5)
    _assert_close("layernorm", out, ref, dtype)


def test_integer_elementwise_is_refused() -> None:
    a = torch.randint(0, 100, (64, 64), dtype=torch.int32, device="txda")
    b = torch.randint(0, 100, (64, 64), dtype=torch.int32, device="txda")
    with pytest.raises(Exception, match="tsm cannot serve AddFwdOp"):
        AddFwdOp()(a, b)
