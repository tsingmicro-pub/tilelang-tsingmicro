"""RoPE and 2-D pooling served by the tsm target, built on the affine-index primitive."""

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

from workloads.rope import (  # noqa: E402
    llama31_frequency_tables,
    longrope_frequency_tables,
    ref_rope_neox,
    ref_rope_non_neox,
    ref_rope_neox_position_ids,
    rope_frequency_tables,
    yarn_frequency_tables,
)

from tileops.pool import (  # noqa: E402
    AdaptiveAvgPool2dFwdOp,
    AdaptiveMaxPool2dFwdOp,
    AdaptiveMaxPool2dIndicesFwdOp,
    AvgPool1dFwdOp,
    AvgPool2dFwdOp,
    AvgPool3dFwdOp,
    MaxPool1dFwdOp,
    MaxPool1dIndicesFwdOp,
    MaxPool2dFwdOp,
    MaxPool2dIndicesFwdOp,
    MaxPool3dFwdOp,
    MaxPool3dIndicesFwdOp,
    MeanPoolingFwdOp,
)
from tileops.rope import (  # noqa: E402
    LongRoPEFwdOp,
    RoPEFwdOp,
    RoPELlama31FwdOp,
    RoPENeoxPositionIdsFwdOp,
    YaRNFwdOp,
)
from tileops.elementwise import AlibiFwdOp  # noqa: E402

TOL = {torch.float16: 1e-3, torch.bfloat16: 1.6e-2, torch.float32: 1e-5}
AVG_TOL = {torch.float16: 1e-2, torch.bfloat16: 2e-2, torch.float32: 1e-5}


@pytest.fixture(scope="module", autouse=True)
def txda_device() -> None:
    if not os.environ.get("TXDA_VISIBLE_DEVICES"):
        pytest.skip("set TXDA_VISIBLE_DEVICES (e.g. 12) to run TX81 device tests")
    if not torch.txda.is_available() or torch.txda.device_count() == 0:
        pytest.skip("no usable TX81 device")
    torch.txda.set_device(0)


_ROPE_CASES = [
    pytest.param("neox", "1d", 2048, 64, torch.float16, id="neox-1d-2k"),
    pytest.param("neox", "1d", 4096, 128, torch.bfloat16, id="neox-1d-4k"),
    pytest.param("neox", "2d", 2048, 128, torch.float16, id="neox-2d-2k"),
    pytest.param("interleaved", "1d", 2048, 64, torch.float16, id="interleaved-1d-2k"),
    pytest.param("interleaved", "2d", 2048, 128, torch.bfloat16, id="interleaved-2d-2k"),
    pytest.param("interleaved", "1d", 5120, 128, torch.float32, id="interleaved-1d-5k"),
]


@pytest.mark.parametrize(("layout", "input_layout", "seq", "dim", "dtype"), _ROPE_CASES)
def test_rope(layout, input_layout, seq, dim, dtype) -> None:
    if input_layout == "1d":
        x = torch.randn(seq, dim, dtype=dtype, device="txda")
    else:
        x = torch.randn(2, seq, 32, dim, dtype=dtype, device="txda")
    out = RoPEFwdOp(rope_layout=layout, input_layout=input_layout)(x)
    torch.txda.synchronize()

    cos, sin = rope_frequency_tables(dim, seq, dtype=dtype, device="txda")
    expected = ref_rope_neox(x, cos, sin) if layout == "neox" else ref_rope_non_neox(x, cos, sin)
    got = out.float().cpu()
    reference = expected.float().cpu()
    tol = TOL[dtype]
    torch.testing.assert_close(got, reference, rtol=tol, atol=tol, msg=lambda text: f"rope {layout}: {text}")


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("window", "stride", "padding"),
    [
        ((3, 3), (2, 2), (1, 1)),
        ((5, 5), (2, 2), (2, 2)),
        ((2, 2), (2, 2), (0, 0)),
    ],
)
def test_max_pool2d(dtype, window, stride, padding) -> None:
    x = torch.randn(2, 4, 32, 48, dtype=dtype, device="txda")
    out = MaxPool2dFwdOp(kernel_size=window, stride=stride, padding=padding)(x)
    torch.txda.synchronize()
    # Max pooling selects values, so it matches exactly.
    assert torch.equal(out.float().cpu(), F.max_pool2d(x.float(), window, stride, padding).cpu())


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("window", "stride", "padding"),
    [
        ((3, 3), (2, 2), (1, 1)),
        ((5, 5), (2, 2), (2, 2)),
    ],
)
def test_avg_pool2d(dtype, window, stride, padding) -> None:
    x = torch.randn(2, 4, 32, 48, dtype=dtype, device="txda")
    out = AvgPool2dFwdOp(kernel_size=window, stride=stride, padding=padding)(x)
    torch.txda.synchronize()
    reference = F.avg_pool2d(x.float(), window, stride, padding)
    tol = AVG_TOL[dtype]
    torch.testing.assert_close(
        out.float().cpu(),
        reference.cpu(),
        rtol=tol,
        atol=tol,
        msg=lambda text: f"avg pool: {text}",
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("window", "stride", "padding"),
    [
        pytest.param(3, 2, 1, id="k3-s2-p1"),
        pytest.param(3, 3, 0, id="k3-s3-p0"),
        pytest.param(2, 1, 0, id="k2-s1-p0"),
    ],
)
def test_max_pool1d(dtype, window, stride, padding) -> None:
    x = torch.randn(4, 8, 128, dtype=dtype, device="txda")
    out = MaxPool1dFwdOp(kernel_size=window, stride=stride, padding=padding)(x)
    torch.txda.synchronize()
    assert torch.equal(out.float().cpu(), F.max_pool1d(x.float(), window, stride, padding).cpu())


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("window", "stride", "padding"),
    [
        pytest.param(3, 2, 1, id="k3-s2-p1"),
        pytest.param(3, 3, 0, id="k3-s3-p0"),
    ],
)
def test_avg_pool1d(dtype, window, stride, padding) -> None:
    x = torch.randn(4, 8, 128, dtype=dtype, device="txda")
    out = AvgPool1dFwdOp(kernel_size=window, stride=stride, padding=padding)(x)
    torch.txda.synchronize()
    reference = F.avg_pool1d(x.float(), window, stride, padding)
    tol = AVG_TOL[dtype]
    torch.testing.assert_close(
        out.float().cpu(),
        reference.cpu(),
        rtol=tol,
        atol=tol,
        msg=lambda text: f"avg pool 1d: {text}",
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_max_pool2d_indices(dtype) -> None:
    x = torch.randn(2, 4, 32, 48, dtype=dtype, device="txda")
    # Ties must report the first maximum in row-major window order, as torch does.
    x[0, 0, 3, 5] = 9.0
    x[0, 0, 4, 6] = 9.0
    out, indices = MaxPool2dIndicesFwdOp(kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))(x)
    torch.txda.synchronize()
    ref_out, ref_idx = F.max_pool2d(x.float(), 3, 2, 1, return_indices=True)
    assert indices.dtype == torch.int64
    assert torch.equal(out.float().cpu(), ref_out.cpu())
    assert torch.equal(indices.cpu(), ref_idx.cpu())


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_max_pool1d_indices(dtype) -> None:
    x = torch.randn(4, 8, 128, dtype=dtype, device="txda")
    x[0, 0, 7] = 9.0
    x[0, 0, 8] = 9.0
    out, indices = MaxPool1dIndicesFwdOp(kernel_size=3, stride=2, padding=1)(x)
    torch.txda.synchronize()
    ref_out, ref_idx = F.max_pool1d(x.float(), 3, 2, 1, return_indices=True)
    assert torch.equal(out.float().cpu(), ref_out.cpu())
    assert torch.equal(indices.cpu(), ref_idx.cpu())


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_max_pool_ceil_and_dilation(dtype) -> None:
    x = torch.randn(2, 4, 32, 48, dtype=dtype, device="txda")
    out = MaxPool2dFwdOp(kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), ceil_mode=True)(x)
    torch.txda.synchronize()
    assert torch.equal(out.float().cpu(), F.max_pool2d(x.float(), 3, 2, 1, ceil_mode=True).cpu())

    y = torch.randn(2, 4, 64, dtype=dtype, device="txda")
    out = MaxPool1dFwdOp(kernel_size=5, stride=2, padding=2, dilation=2)(y)
    torch.txda.synchronize()
    assert torch.equal(out.float().cpu(), F.max_pool1d(y.float(), 5, 2, 2, dilation=2).cpu())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_avg_pool_divisor_rules(dtype) -> None:
    x = torch.randn(2, 4, 2048, dtype=dtype, device="txda")
    # Ceil mode with the padding excluded from the divisor, and the default rule.
    got = AvgPool1dFwdOp(kernel_size=4, stride=2, padding=1, ceil_mode=True, count_include_pad=False)(x)
    torch.txda.synchronize()
    reference = F.avg_pool1d(x.float(), 4, 2, 1, ceil_mode=True, count_include_pad=False)
    tol = AVG_TOL[dtype]
    torch.testing.assert_close(
        got.float().cpu(),
        reference.cpu(),
        rtol=tol,
        atol=tol,
        msg=lambda text: f"avg pool ceil: {text}",
    )

    y = torch.randn(2, 4, 56, 56, dtype=dtype, device="txda")
    got = AvgPool2dFwdOp(kernel_size=(5, 5), stride=(2, 2), padding=(2, 2))(y)
    torch.txda.synchronize()
    reference = F.avg_pool2d(y.float(), 5, 2, 2)
    torch.testing.assert_close(
        got.float().cpu(),
        reference.cpu(),
        rtol=tol,
        atol=tol,
        msg=lambda text: f"avg pool 5x5: {text}",
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("window", "stride", "padding"),
    [
        pytest.param((2, 2, 2), (2, 2, 2), (0, 0, 0), id="k2-s2"),
        pytest.param((3, 3, 3), (2, 2, 2), (1, 1, 1), id="k3-s2-p1"),
        pytest.param((1, 2, 2), (1, 2, 2), (0, 0, 0), id="k1x2x2"),
    ],
)
def test_max_pool3d(dtype, window, stride, padding) -> None:
    x = torch.randn(2, 4, 6, 12, 14, dtype=dtype, device="txda")
    out = MaxPool3dFwdOp(kernel_size=window, stride=stride, padding=padding)(x)
    torch.txda.synchronize()
    assert torch.equal(out.float().cpu(), F.max_pool3d(x.float(), window, stride, padding).cpu())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_max_pool3d_indices(dtype) -> None:
    x = torch.randn(2, 2, 6, 12, 14, dtype=dtype, device="txda")
    x[0, 0, 1, 2, 3] = 9.0
    x[0, 0, 2, 3, 4] = 9.0
    out, indices = MaxPool3dIndicesFwdOp(kernel_size=(2, 2, 2), stride=(2, 2, 2))(x)
    torch.txda.synchronize()
    ref_out, ref_idx = F.max_pool3d(x.float(), 2, 2, return_indices=True)
    assert torch.equal(out.float().cpu(), ref_out.cpu())
    assert torch.equal(indices.cpu(), ref_idx.cpu())


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("window", "stride", "padding"),
    [
        pytest.param((2, 2, 2), (2, 2, 2), (0, 0, 0), id="k2-s2"),
        pytest.param((3, 3, 3), (2, 2, 2), (1, 1, 1), id="k3-s2-p1"),
    ],
)
def test_avg_pool3d(dtype, window, stride, padding) -> None:
    x = torch.randn(2, 4, 6, 12, 14, dtype=dtype, device="txda")
    out = AvgPool3dFwdOp(kernel_size=window, stride=stride, padding=padding)(x)
    torch.txda.synchronize()
    reference = F.avg_pool3d(x.float(), window, stride, padding)
    tol = AVG_TOL[dtype]
    torch.testing.assert_close(
        out.float().cpu(),
        reference.cpu(),
        rtol=tol,
        atol=tol,
        msg=lambda text: f"avg pool 3d: {text}",
    )


def test_avg_pool3d_excludes_padding() -> None:
    x = torch.randn(1, 2, 6, 10, 10, dtype=torch.float32, device="txda")
    out = AvgPool3dFwdOp(kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1), count_include_pad=False)(x)
    torch.txda.synchronize()
    reference = F.avg_pool3d(x, 3, 2, 1, count_include_pad=False)
    torch.testing.assert_close(
        out.cpu(),
        reference.cpu(),
        rtol=1e-5,
        atol=1e-5,
        msg=lambda text: f"avg pool 3d pad count: {text}",
    )


ADAPTIVE_CASES = [
    pytest.param((2, 4, 56, 56), (6, 6), id="spp-6x6"),
    pytest.param((2, 4, 7, 7), (1, 1), id="global-1x1"),
    pytest.param((1, 2, 55, 57), (7, 7), id="nondiv-7x7"),
    pytest.param((1, 3, 32, 40), (5, 8), id="upsample-ish"),
]


@pytest.mark.parametrize(("shape", "output_size"), ADAPTIVE_CASES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_adaptive_avg_pool2d(shape, output_size, dtype) -> None:
    x = torch.randn(*shape, dtype=dtype, device="txda")
    out = AdaptiveAvgPool2dFwdOp(output_size=list(output_size))(x)
    torch.txda.synchronize()
    reference = F.adaptive_avg_pool2d(x.float(), output_size)
    tol = AVG_TOL[dtype]
    torch.testing.assert_close(
        out.float().cpu(),
        reference.cpu(),
        rtol=tol,
        atol=tol,
        msg=lambda text: f"adaptive avg: {text}",
    )


@pytest.mark.parametrize(("shape", "output_size"), ADAPTIVE_CASES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_adaptive_max_pool2d(shape, output_size, dtype) -> None:
    x = torch.randn(*shape, dtype=dtype, device="txda")
    out = AdaptiveMaxPool2dFwdOp(output_size=list(output_size))(x)
    torch.txda.synchronize()
    assert torch.equal(out.float().cpu(), F.adaptive_max_pool2d(x.float(), output_size).cpu())


@pytest.mark.parametrize(("shape", "output_size"), ADAPTIVE_CASES)
def test_adaptive_max_pool2d_indices(shape, output_size) -> None:
    x = torch.randn(*shape, dtype=torch.float16, device="txda")
    x[0, 0, 1, 1] = 9.0
    x[0, 0, 2, 2] = 9.0
    out, indices = AdaptiveMaxPool2dIndicesFwdOp(output_size=list(output_size))(x)
    torch.txda.synchronize()
    ref_out, ref_idx = F.adaptive_max_pool2d(x.float(), output_size, return_indices=True)
    assert torch.equal(out.float().cpu(), ref_out.cpu())
    assert torch.equal(indices.cpu(), ref_idx.cpu())


def _mean_pooling_reference(x: torch.Tensor, slices) -> torch.Tensor:
    return torch.stack([x.float()[:, start:end].mean(1) for start, end in slices], dim=1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_mean_pooling_uniform(dtype) -> None:
    x = torch.randn(2, 2048, 8, 16, dtype=dtype, device="txda")
    out = MeanPoolingFwdOp(chunk_size=64, accum_dtype=torch.float32)(x)
    torch.txda.synchronize()
    slices = [(start, min(start + 64, 2048)) for start in range(0, 2048, 64)]
    reference = _mean_pooling_reference(x, slices).to(dtype)
    tol = AVG_TOL[dtype]
    torch.testing.assert_close(
        out.float().cpu(),
        reference.float().cpu(),
        rtol=tol,
        atol=tol,
        msg=lambda text: f"mean pooling: {text}",
    )


def test_mean_pooling_ragged() -> None:
    torch.manual_seed(0)
    seq_lens = [100, 200, 300, 400]
    chunk = 32
    total = sum(seq_lens)
    x = torch.randn(1, total, 8, 16, dtype=torch.float16, device="txda")
    bounds = [0]
    for length in seq_lens:
        bounds.append(bounds[-1] + length)
    chunk_indices = []
    for sequence, length in enumerate(seq_lens):
        for part in range(-(-length // chunk)):
            chunk_indices.append((sequence, part))
    slices = []
    for sequence, part in chunk_indices:
        start = bounds[sequence] + part * chunk
        slices.append((start, min(bounds[sequence] + (part + 1) * chunk, bounds[sequence + 1])))
    out = MeanPoolingFwdOp(chunk_size=chunk, accum_dtype=torch.float32)(
        x,
        torch.tensor(bounds, dtype=torch.int32, device="txda"),
        torch.tensor(chunk_indices, dtype=torch.int32, device="txda"),
    )
    torch.txda.synchronize()
    reference = _mean_pooling_reference(x, slices).to(torch.float16)
    torch.testing.assert_close(
        out.float().cpu(),
        reference.float().cpu(),
        rtol=1e-2,
        atol=1e-2,
        msg=lambda text: f"mean pooling ragged: {text}",
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_rope_scaled_variants(dtype: torch.dtype) -> None:
    # The scaled tables are built by the backend, so compare against the same
    # reference the workloads use.
    seq, dim = 1024, 128
    x = torch.randn(seq, dim, dtype=dtype, device="txda")
    cases = [
        (
            RoPELlama31FwdOp(),
            llama31_frequency_tables(dim, seq, dtype=dtype, device="txda"),
        ),
        (YaRNFwdOp(), yarn_frequency_tables(dim, seq, dtype=dtype, device="txda")),
        (LongRoPEFwdOp(), longrope_frequency_tables(dim, seq, dtype=dtype, device="txda")),
    ]
    for op, (cos, sin) in cases:
        out = op(x)
        torch.txda.synchronize()
        want = ref_rope_neox(x, cos, sin)
        torch.testing.assert_close(out.float().cpu(), want.float().cpu(), rtol=TOL[dtype], atol=TOL[dtype])


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_rope_position_ids(dtype: torch.dtype) -> None:
    tokens, heads, dim, max_position = 64, 4, 128, 4096
    x = torch.randn(tokens, heads, dim, dtype=dtype, device="txda")
    positions = torch.randint(0, max_position, (tokens,), dtype=torch.int32, device="txda")
    out = RoPENeoxPositionIdsFwdOp(max_position=max_position)(x, positions)
    torch.txda.synchronize()
    cos, sin = rope_frequency_tables(dim, max_position, dtype=dtype, device="txda")
    want = ref_rope_neox_position_ids(x, cos, sin, positions.to(torch.long))
    torch.testing.assert_close(out.float().cpu(), want.float().cpu(), rtol=TOL[dtype], atol=TOL[dtype])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_alibi(dtype: torch.dtype) -> None:
    seq_len, num_heads = 256, 8
    out = AlibiFwdOp(seq_len=seq_len, num_heads=num_heads, out_dtype=dtype)()
    torch.txda.synchronize()
    positions = torch.arange(seq_len, dtype=torch.float32, device=out.device)
    dist = (positions.unsqueeze(1) - positions.unsqueeze(0)).abs()
    slopes = torch.pow(
        2.0,
        -8.0 * torch.arange(1, num_heads + 1, dtype=torch.float32, device=out.device) / num_heads,
    )
    want = torch.stack([(-slopes[h] * dist).to(dtype) for h in range(num_heads)])
    assert out.cpu().equal(want.cpu())
