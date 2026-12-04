"""TileOPs softmax and reduction ops served by the tsm target on the TX81 device.

Each case is one manifest-shaped call checked against the reference TileOPs' workload uses:
the reduction is computed in f32 and cast to the output dtype.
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

from tileops import reduction as R  # noqa: E402

TOL = {
    torch.float16: (1e-3, 1e-3),
    torch.bfloat16: (1.6e-2, 1.6e-2),
    torch.float32: (1e-4, 1e-5),
}
REDUCE_TOL = {torch.float16: 1e-2, torch.bfloat16: 1e-2, torch.float32: 1e-4}


@pytest.fixture(scope="module", autouse=True)
def txda_device() -> None:
    if not os.environ.get("TXDA_VISIBLE_DEVICES"):
        pytest.skip("set TXDA_VISIBLE_DEVICES (e.g. 24) to run TX81 device tests")
    if not torch.txda.is_available() or torch.txda.device_count() == 0:
        pytest.skip("no usable TX81 device")
    torch.txda.set_device(0)


def _close(name: str, got, ref, dtype: torch.dtype, tol=None) -> None:
    if isinstance(got, tuple):
        assert isinstance(ref, tuple) and len(got) == len(ref)
        for index, (value, target) in enumerate(zip(got, ref, strict=True)):
            _close(f"{name}[{index}]", value, target, dtype, tol)
        return
    torch.txda.synchronize()
    got = got.float().cpu()
    ref = ref.float().cpu()
    if tol is None:
        rtol, atol = TOL[dtype]
    else:
        rtol = atol = tol
    torch.testing.assert_close(got, ref, rtol=rtol, atol=atol, msg=lambda text: f"{name}: {text}")


_LAST = [
    pytest.param((32, 32, 4096), -1, id="attn-weights"),
    pytest.param((32768, 2048), -1, id="throughput-2k"),
    pytest.param((4, 102400), -1, id="lm-head-streaming"),
    pytest.param((1, 151936), -1, id="single-row-streaming"),
    pytest.param((64, 4096), 0, id="dim0"),
    pytest.param((8, 64, 128), 1, id="dim1-3d"),
]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(("shape", "dim"), _LAST)
def test_softmax(dtype: torch.dtype, shape, dim) -> None:
    x = torch.randn(shape, dtype=dtype, device="txda")
    out = R.SoftmaxFwdOp(dim=dim)(x)
    _close(f"softmax {shape} dim={dim}", out, torch.softmax(x.float(), dim), dtype)


def test_softmax_dtype_override() -> None:
    x = torch.randn(32, 32, 4096, dtype=torch.bfloat16, device="txda")
    out = R.SoftmaxFwdOp(dim=-1, dtype=torch.float32)(x)
    _close("softmax dtype=f32", out, torch.softmax(x.float(), -1), torch.float32)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(32, 32, 4096), (4, 102400)])
def test_log_softmax(dtype: torch.dtype, shape) -> None:
    x = torch.randn(shape, dtype=dtype, device="txda")
    out = R.LogSoftmaxFwdOp(dim=-1)(x)
    _close(f"log_softmax {shape}", out, torch.log_softmax(x.float(), -1), dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("keepdim", [False, True])
def test_logsumexp(dtype: torch.dtype, keepdim: bool) -> None:
    x = torch.randn(128, 4096, dtype=dtype, device="txda")
    out = R.LogSumExpFwdOp(dim=-1, keepdim=keepdim)(x)
    _close(
        f"logsumexp keepdim={keepdim}",
        out,
        torch.logsumexp(x.float(), -1, keepdim=keepdim),
        dtype,
    )


@pytest.mark.parametrize("keepdim", [False, True])
def test_logsumexp_multi_axis(keepdim: bool) -> None:
    x = torch.randn(4, 128, 4096, dtype=torch.float16, device="txda")
    out = R.LogSumExpFwdOp(dim=[0, 2], keepdim=keepdim)(x)
    _close(
        f"logsumexp multi keepdim={keepdim}",
        out,
        torch.logsumexp(x.float(), [0, 2], keepdim=keepdim),
        torch.float16,
    )


_REDUCERS = [
    pytest.param("SumFwdOp", lambda w, **k: w.sum(**k), id="sum"),
    pytest.param("MeanFwdOp", lambda w, **k: w.mean(**k), id="mean"),
    pytest.param("AmaxFwdOp", lambda w, **k: w.amax(**k), id="amax"),
    pytest.param("AminFwdOp", lambda w, **k: w.amin(**k), id="amin"),
    pytest.param("VarFwdOp", lambda w, **k: w.var(correction=1, **k), id="var"),
    pytest.param("StdFwdOp", lambda w, **k: w.std(correction=1, **k), id="std"),
    pytest.param("ProdFwdOp", lambda w, **k: w.prod(**k), id="prod"),
]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(("op_name", "reference"), _REDUCERS)
def test_reduce_last_axis(dtype: torch.dtype, op_name: str, reference) -> None:
    # A product over 4096 Gaussian magnitudes underflows; the workload keeps its values
    # near one, and so does this case.
    if op_name == "ProdFwdOp":
        x = torch.rand(2048, 4096, dtype=torch.float32, device="txda") * 0.02 + 0.99
        x = x.to(dtype)
    else:
        x = torch.randn(2048, 4096, dtype=dtype, device="txda")
    out = getattr(R, op_name)(dim=-1)(x)
    _close(op_name, out, reference(x.float(), dim=-1), dtype, REDUCE_TOL[dtype])


@pytest.mark.parametrize("op_name", ["SumFwdOp", "VarFwdOp", "AmaxFwdOp"])
def test_reduce_multi_axis(op_name: str) -> None:
    x = torch.randn(4, 128, 4096, dtype=torch.float16, device="txda")
    out = getattr(R, op_name)(dim=[0, 2])(x)
    reference = {
        "SumFwdOp": lambda w: w.sum(dim=[0, 2]),
        "VarFwdOp": lambda w: w.var(dim=[0, 2], correction=1),
        "AmaxFwdOp": lambda w: w.amax(dim=[0, 2]),
    }[op_name]
    _close(f"{op_name} multi", out, reference(x.float()), torch.float16, 1e-2)


def test_var_mean_and_keepdim() -> None:
    x = torch.randn(2048, 4096, dtype=torch.float16, device="txda")
    var, mean = R.VarMeanFwdOp(dim=-1)(x)
    expected_var, expected_mean = torch.var_mean(x.float(), -1, correction=1)
    _close("var_mean var", var, expected_var, torch.float16, 1e-2)
    _close("var_mean mean", mean, expected_mean, torch.float16, 1e-2)

    out = R.SumFwdOp(dim=-1, keepdim=True)(x)
    _close("sum keepdim", out, x.float().sum(-1, keepdim=True), torch.float16, 1e-2)


def test_sum_dtype_override() -> None:
    x = torch.randn(2048, 4096, dtype=torch.float16, device="txda")
    out = R.SumFwdOp(dim=-1, dtype=torch.float32)(x)
    _close("sum dtype=f32", out, x.float().sum(-1), torch.float32, 1e-4)


@pytest.mark.parametrize(
    ("order", "reference"),
    [
        (1, lambda w: w.abs().sum(-1)),
        (2, lambda w: w.pow(2).sum(-1).sqrt()),
        (float("inf"), lambda w: w.abs().amax(-1)),
    ],
)
def test_vector_norm(order, reference) -> None:
    x = torch.randn(2048, 4096, dtype=torch.float16, device="txda")
    out = R.VectorNormFwdOp(ord=order, dim=-1)(x)
    _close(f"vector_norm ord={order}", out, reference(x.float()), torch.float16, 1e-2)


@pytest.mark.parametrize("shape", [(2048, 4096), (64, 32768)])
def test_cumsum_last_axis(shape) -> None:
    x = torch.randn(shape, dtype=torch.float16, device="txda")
    out = R.CumsumFwdOp(dim=-1)(x)
    _close(f"cumsum {shape}", out, torch.cumsum(x.float(), -1), torch.float16, 1e-2)


@pytest.mark.parametrize(
    ("shape", "dim", "dtype"),
    [
        ((64, 512), -1, torch.float16),
        ((32, 1024), -1, torch.bfloat16),
        ((8, 16, 64), [0, 2], torch.float32),
    ],
)
def test_count_nonzero(shape, dim, dtype) -> None:
    from tileops.reduction import CountNonzeroFwdOp

    x = torch.randn(shape, dtype=dtype, device="txda")
    x = x.masked_fill(torch.rand(shape, device="txda") < 0.5, 0.0)
    got = CountNonzeroFwdOp(dim=dim)(x)
    torch.txda.synchronize()
    want = torch.count_nonzero(x, dim=dim).to(torch.int64)
    assert got.cpu().equal(want.cpu())
