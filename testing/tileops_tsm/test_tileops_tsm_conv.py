"""1-D, 2-D and 3-D convolution served by the tsm target (im2col + tiled GEMM)."""

import os

import pytest

tileops_tsm = pytest.importorskip("tileops_tsm")

try:
    tileops_tsm.register()
except Exception as exc:  # missing TileOPs checkout or toolchain
    pytest.skip(f"tsm target unavailable: {exc}", allow_module_level=True)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torch_txda  # noqa: E402,F401  (registers the txda device module)

tileops = pytest.importorskip("tileops")

from tileops.convolution import Conv1dFwdOp, Conv2dFwdOp, Conv3dFwdOp  # noqa: E402

HALF = [torch.float16, torch.bfloat16]
TOL = {torch.float16: 2e-2, torch.bfloat16: 4e-2}


@pytest.fixture(scope="module", autouse=True)
def txda_device() -> None:
    if not os.environ.get("TXDA_VISIBLE_DEVICES"):
        pytest.skip("set TXDA_VISIBLE_DEVICES (e.g. 24) to run device tests")
    if not torch.txda.is_available() or torch.txda.device_count() == 0:
        pytest.skip("no usable device")
    torch.txda.set_device(0)


def _close(name, got, want, dtype, kernel, scale) -> None:
    torch.txda.synchronize()
    tol = TOL[dtype] * max(1.0, (kernel * scale) / 32.0)
    torch.testing.assert_close(got.float().cpu(), want.float().cpu(), rtol=tol, atol=tol, msg=lambda text: f"{name}: {text}")


_CONV1D = [
    # (C_in, L_in, C_out, k, stride, padding, dilation, groups, bias)
    pytest.param(1, 32, 4, 3, 1, 0, 1, 1, False, id="plain"),
    pytest.param(4, 64, 8, 3, 1, 1, 1, 1, True, id="pad-bias"),
    pytest.param(1, 64, 8, 5, 3, 2, 1, 1, False, id="stride"),
    pytest.param(8, 48, 8, 3, 1, 0, 1, 8, False, id="depthwise"),
    pytest.param(6, 40, 9, 3, 1, 2, 2, 3, True, id="dilated-grouped"),
]


@pytest.mark.parametrize("dtype", HALF)
@pytest.mark.parametrize(("c_in", "l_in", "c_out", "k", "stride", "padding", "dilation", "groups", "bias"), _CONV1D)
def test_conv1d(dtype, c_in, l_in, c_out, k, stride, padding, dilation, groups, bias) -> None:
    x = torch.randn((2, c_in, l_in), dtype=dtype, device="txda")
    w = torch.randn((c_out, c_in // groups, k), dtype=dtype, device="txda")
    b = torch.randn((c_out,), dtype=dtype, device="txda") if bias else None
    kwargs = {"stride": stride, "padding": padding, "dilation": dilation, "groups": groups}
    got = Conv1dFwdOp(**kwargs)(x, w, **({"bias": b} if bias else {}))
    want = F.conv1d(x.float(), w.float(), None if b is None else b.float(), **kwargs).to(dtype)
    _close("conv1d", got, want, dtype, k, c_in // groups)


_CONV2D = [
    # (C_in, H, W, C_out, kH, kW, stride, padding, dilation, groups, bias)
    pytest.param(3, 16, 16, 8, 3, 3, (1, 1), (1, 1), (1, 1), 1, False, id="plain-3x3"),
    pytest.param(4, 20, 20, 6, 3, 3, (2, 2), (1, 1), (1, 1), 1, True, id="stride2-bias"),
    pytest.param(4, 16, 16, 4, 5, 5, (1, 1), (2, 2), (1, 1), 1, False, id="kernel5"),
    pytest.param(8, 16, 16, 8, 3, 3, (1, 1), (1, 1), (1, 1), 8, False, id="depthwise"),
    pytest.param(4, 24, 24, 6, 3, 3, (1, 1), (2, 2), (2, 2), 2, False, id="dilated-grouped"),
    pytest.param(4, 16, 16, 8, 1, 1, (1, 1), (0, 0), (1, 1), 1, True, id="pointwise"),
]


@pytest.mark.parametrize("dtype", HALF)
@pytest.mark.parametrize(
    ("c_in", "h", "w", "c_out", "kh", "kw", "stride", "padding", "dilation", "groups", "bias"),
    _CONV2D,
)
def test_conv2d(dtype, c_in, h, w, c_out, kh, kw, stride, padding, dilation, groups, bias) -> None:
    x = torch.randn((1, c_in, h, w), dtype=dtype, device="txda")
    weight = torch.randn((c_out, c_in // groups, kh, kw), dtype=dtype, device="txda")
    b = torch.randn((c_out,), dtype=dtype, device="txda") if bias else None
    kwargs = {"stride": stride, "padding": padding, "dilation": dilation, "groups": groups}
    got = Conv2dFwdOp(**kwargs)(x, weight, **({"bias": b} if bias else {}))
    want = F.conv2d(x.float(), weight.float(), None if b is None else b.float(), **kwargs).to(dtype)
    _close("conv2d", got, want, dtype, kh * kw, c_in // groups)


@pytest.mark.parametrize("dtype", HALF)
@pytest.mark.parametrize(
    ("c_in", "d", "h", "w", "c_out", "k", "stride", "padding", "groups", "bias"),
    [
        pytest.param(2, 6, 8, 8, 4, 3, (1, 1, 1), (1, 1, 1), 1, False, id="plain"),
        pytest.param(4, 6, 8, 8, 6, 3, (2, 2, 2), (1, 1, 1), 1, True, id="stride2-bias"),
        pytest.param(4, 4, 8, 8, 4, 3, (1, 1, 1), (1, 1, 1), 4, False, id="depthwise"),
    ],
)
def test_conv3d(dtype, c_in, d, h, w, c_out, k, stride, padding, groups, bias) -> None:
    x = torch.randn((1, c_in, d, h, w), dtype=dtype, device="txda")
    weight = torch.randn((c_out, c_in // groups, k, k, k), dtype=dtype, device="txda")
    b = torch.randn((c_out,), dtype=dtype, device="txda") if bias else None
    kwargs = {"stride": stride, "padding": padding, "groups": groups}
    got = Conv3dFwdOp(**kwargs)(x, weight, **({"bias": b} if bias else {}))
    want = F.conv3d(x.float(), weight.float(), None if b is None else b.float(), **kwargs).to(dtype)
    _close("conv3d", got, want, dtype, k**3, c_in // groups)
