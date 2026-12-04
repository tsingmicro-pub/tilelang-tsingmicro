"""TileOPs INT8 quantization and dequantization served by the tsm target.

The workload verification is exact: quantized codes must match ``torch.round`` half to
even, the scales must match ``amax / 127``, and a dequantized tensor must equal
``(q.float() * scale).to(out_dtype)`` bit for bit.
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

from tileops.quantization import (  # noqa: E402
    INT8DequantPerBlockFwdOp,
    INT8DequantPerChannelFwdOp,
    INT8DequantPerTensorFwdOp,
    INT8QuantPerChannelFwdOp,
    INT8QuantPerTensorFwdOp,
    INT8QuantPerTokenGroupFwdOp,
)

BLOCK = 128
FLOAT = [torch.float16, torch.bfloat16, torch.float32]


@pytest.fixture(scope="module", autouse=True)
def txda_device() -> None:
    if not os.environ.get("TXDA_VISIBLE_DEVICES"):
        pytest.skip("set TXDA_VISIBLE_DEVICES (e.g. 24) to run TX81 device tests")
    if not torch.txda.is_available() or torch.txda.device_count() == 0:
        pytest.skip("no usable TX81 device")
    torch.txda.set_device(0)


def _scale_of(amax: torch.Tensor) -> torch.Tensor:
    return torch.where(amax > 0, amax / 127, torch.ones_like(amax))


def _codes_of(xf: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return torch.round(xf / scale).clamp(-127, 127).to(torch.int8)


def _check_quant(name, got, ref, got_scale, ref_scale) -> None:
    assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8)), f"{name}: codes differ"
    torch.testing.assert_close(got_scale, ref_scale, rtol=1e-6, atol=0, msg=lambda text: f"{name} scale: {text}")


@pytest.mark.parametrize("dtype", FLOAT)
@pytest.mark.parametrize("shape", [(512, 1024), (300, 2880)])
def test_quant_per_tensor(dtype: torch.dtype, shape) -> None:
    x = torch.randn(shape, dtype=dtype, device="txda")
    q, scale = INT8QuantPerTensorFwdOp()(x)
    xf = x.float()
    ref_scale = _scale_of(xf.abs().amax()).reshape(1)
    _check_quant("quant/tensor", q, _codes_of(xf, ref_scale), scale, ref_scale)


@pytest.mark.parametrize("dtype", FLOAT)
def test_quant_per_channel(dtype: torch.dtype) -> None:
    w = torch.randn(512, 1024, dtype=dtype, device="txda")
    q, scale = INT8QuantPerChannelFwdOp()(w)
    wf = w.float()
    ref_scale = _scale_of(wf.abs().amax(1))
    _check_quant("quant/channel", q, _codes_of(wf, ref_scale[:, None]), scale, ref_scale)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("cols", [1024, 2880])
def test_quant_per_token_group(dtype: torch.dtype, cols: int) -> None:
    x = torch.randn(256, cols, dtype=dtype, device="txda")
    q, scale = INT8QuantPerTokenGroupFwdOp()(x)
    xf = x.float()
    blocks = -(-cols // BLOCK)
    padded = torch.zeros(256, blocks * BLOCK, device="txda")
    padded[:, :cols] = xf
    ref_scale = _scale_of(padded.view(256, blocks, BLOCK).abs().amax(-1))
    repeated = ref_scale.repeat_interleave(BLOCK, 1)[:, :cols]
    _check_quant("quant/block", q, _codes_of(xf, repeated), scale, ref_scale)


@pytest.mark.parametrize("out_dtype", FLOAT)
def test_dequant_per_tensor(out_dtype: torch.dtype) -> None:
    q = torch.randint(-127, 128, (512, 1024), dtype=torch.int8, device="txda")
    scale = torch.rand(1, device="txda") * 0.01 + 1e-4
    out = INT8DequantPerTensorFwdOp(out_dtype=out_dtype)(q, scale)
    assert torch.equal(out, (q.float() * scale).to(out_dtype))


@pytest.mark.parametrize("out_dtype", FLOAT)
def test_dequant_per_channel(out_dtype: torch.dtype) -> None:
    q = torch.randint(-127, 128, (512, 1024), dtype=torch.int8, device="txda")
    scale = torch.rand(512, device="txda") * 0.01 + 1e-4
    out = INT8DequantPerChannelFwdOp(out_dtype=out_dtype)(q, scale)
    assert torch.equal(out, (q.float() * scale[:, None]).to(out_dtype))


@pytest.mark.parametrize("out_dtype", FLOAT)
@pytest.mark.parametrize("cols", [1024, 2880])
def test_dequant_per_block(out_dtype: torch.dtype, cols: int) -> None:
    q = torch.randint(-127, 128, (256, cols), dtype=torch.int8, device="txda")
    blocks = -(-cols // BLOCK)
    scale = torch.rand(256, blocks, device="txda") * 0.01 + 1e-4
    out = INT8DequantPerBlockFwdOp(out_dtype=out_dtype)(q, scale)
    ref = (q.float() * scale.repeat_interleave(BLOCK, 1)[:, :cols]).to(out_dtype)
    assert torch.equal(out, ref)
