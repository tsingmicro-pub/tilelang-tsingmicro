"""TileOPs elementwise ops served by the tsm target, one reference per op.

The input generator is part of the case so the domain each op needs (positive values for
logarithms, squares for roots) is stated beside it.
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
import torch.nn.functional as F  # noqa: E402

tileops = pytest.importorskip("tileops")

from tileops import elementwise as E  # noqa: E402

TOL = {torch.float16: 1e-3, torch.bfloat16: 1.6e-2, torch.float32: 1e-5}
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
SHAPE = (128, 1024)


@pytest.fixture(scope="module", autouse=True)
def txda_device() -> None:
    if not os.environ.get("TXDA_VISIBLE_DEVICES"):
        pytest.skip("set TXDA_VISIBLE_DEVICES (e.g. 24) to run TX81 device tests")
    if not torch.txda.is_available() or torch.txda.device_count() == 0:
        pytest.skip("no usable TX81 device")
    torch.txda.set_device(0)


def _close(name: str, got, ref, dtype: torch.dtype, tol: float | None = None) -> None:
    torch.txda.synchronize()
    got = got.float().cpu()
    ref = ref.float().cpu()
    tol = TOL[dtype] if tol is None else tol
    torch.testing.assert_close(got, ref, rtol=tol, atol=tol, msg=lambda text: f"{name}: {text}")


def _values(dtype: torch.dtype, positive: bool = False) -> torch.Tensor:
    if positive:
        return torch.rand(SHAPE, dtype=torch.float32, device="txda") + 0.5
    return torch.randn(SHAPE, dtype=torch.float32, device="txda")


_UNARY = [
    ("AbsFwdOp", lambda x: x.abs(), False),
    ("NegFwdOp", lambda x: -x, False),
    ("SqrtFwdOp", lambda x: x.sqrt(), True),
    ("RsqrtFwdOp", lambda x: x.rsqrt(), True),
    ("ReciprocalFwdOp", lambda x: 1.0 / x, True),
    ("ExpFwdOp", lambda x: x.exp(), False),
    ("Expm1FwdOp", lambda x: x.expm1(), False),
    ("LogFwdOp", lambda x: x.log(), True),
    ("Log1pFwdOp", lambda x: x.log1p(), True),
    ("TanhFwdOp", lambda x: x.tanh(), False),
    ("SigmoidFwdOp", lambda x: x.sigmoid(), False),
    ("SiLUFwdOp", lambda x: F.silu(x), False),
    ("ReLUFwdOp", lambda x: F.relu(x), False),
    ("LeakyReLUFwdOp", lambda x: F.leaky_relu(x, 0.01), False),
    ("ELUFwdOp", lambda x: F.elu(x, 1.0), False),
    ("SELUFwdOp", lambda x: F.selu(x), False),
    ("HardsigmoidFwdOp", lambda x: F.hardsigmoid(x), False),
    ("HardswishFwdOp", lambda x: F.hardswish(x), False),
    ("HardtanhFwdOp", lambda x: F.hardtanh(x), False),
    ("MishFwdOp", lambda x: F.mish(x), False),
    ("SoftplusFwdOp", lambda x: F.softplus(x, beta=1.0), False),
    ("FloorFwdOp", lambda x: x.floor(), False),
    ("CeilFwdOp", lambda x: x.ceil(), False),
    ("TruncFwdOp", lambda x: x.trunc(), False),
    ("RoundFwdOp", lambda x: x.round(), False),
    ("SinFwdOp", lambda x: x.sin(), False),
    ("CosFwdOp", lambda x: x.cos(), False),
    ("ErfFwdOp", lambda x: x.erf(), False),
    ("GELUFwdOp", lambda x: F.gelu(x, approximate="tanh"), False),
]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("op_name", "reference", "positive"), _UNARY)
def test_unary(dtype: torch.dtype, op_name: str, reference, positive: bool) -> None:
    params = {}
    if op_name == "GELUFwdOp":
        params["approximate"] = "tanh"
    x = _values(dtype, positive).to(dtype)
    out = getattr(E, op_name)(**params)(x)
    _close(op_name, out, reference(x.float()), dtype)


_BINARY = [
    ("AddFwdOp", lambda a, b: a + b, False),
    ("SubFwdOp", lambda a, b: a - b, False),
    ("MulFwdOp", lambda a, b: a * b, False),
    ("DivFwdOp", lambda a, b: a / b, True),
    ("MaximumFwdOp", lambda a, b: torch.maximum(a, b), False),
    ("MinimumFwdOp", lambda a, b: torch.minimum(a, b), False),
    ("PowFwdOp", lambda a, b: a.pow(b), True),
    ("LerpScalarFwdOp", lambda a, b: torch.lerp(a, b, 0.5), False),
]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("op_name", "reference", "positive"), _BINARY)
def test_binary(dtype: torch.dtype, op_name: str, reference, positive: bool) -> None:
    a = _values(dtype, positive).to(dtype)
    b = _values(dtype, positive).to(dtype)
    out = getattr(E, op_name)()(a, b)
    _close(op_name, out, reference(a.float(), b.float()), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_binary_broadcast(dtype: torch.dtype) -> None:
    a = torch.randn(SHAPE, dtype=dtype, device="txda")
    b = torch.randn(SHAPE[1], dtype=dtype, device="txda")
    _close("add broadcast", E.AddFwdOp()(a, b), a.float() + b.float(), dtype)
    _close("div broadcast", E.DivFwdOp()(a, b.abs() + 0.5), a.float() / (b.abs() + 0.5).float(), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bounds", [True, False])
def test_clamp(dtype: torch.dtype, bounds: bool) -> None:
    x = torch.randn(SHAPE, dtype=dtype, device="txda")
    if bounds:
        low = torch.full(SHAPE, -0.5, dtype=dtype, device="txda")
        high = torch.full(SHAPE, 0.5, dtype=dtype, device="txda")
        out = E.ClampTensorFwdOp()(x, low, high)
        ref = torch.clamp(x.float(), min=-0.5, max=0.5)
    else:
        out = E.ClampScalarFwdOp(min=-0.5, max=0.5)(x)
        ref = torch.clamp(x.float(), min=-0.5, max=0.5)
    _close("clamp", out, ref, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_lerp_tensor(dtype: torch.dtype) -> None:
    a = torch.randn(SHAPE, dtype=dtype, device="txda")
    b = torch.randn(SHAPE, dtype=dtype, device="txda")
    w = torch.rand(SHAPE, dtype=dtype, device="txda")
    out = E.LerpTensorFwdOp()(a, b, w)
    # TileOPs' lerp verification allows 5e-3 for float16: the native multiply/add
    # rounds separately, so one output ULP can differ.
    tolerance = 5e-3 if dtype == torch.float16 else None
    _close("lerp tensor", out, torch.lerp(a.float(), b.float(), w.float()), dtype, tolerance)


# ---------------------------------------------------------------------------
# Comparisons and select: a bool result or a bool mask, stored as one byte.


_COMPARE = [
    ("EqFwdOp", torch.eq),
    ("NeFwdOp", torch.ne),
    ("LtFwdOp", torch.lt),
    ("LeFwdOp", torch.le),
    ("GtFwdOp", torch.gt),
    ("GeFwdOp", torch.ge),
]


def _same_bool(name: str, got, want) -> None:
    torch.txda.synchronize()
    assert got.dtype == torch.bool, f"{name}: expected bool, got {got.dtype}"
    assert got.shape == want.shape, f"{name}: {got.shape} != {want.shape}"
    assert got.cpu().equal(want.cpu()), f"{name}: {int((got.cpu() != want.cpu()).sum())} lanes differ"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("op_name", "reference"), _COMPARE)
def test_compare(dtype: torch.dtype, op_name: str, reference) -> None:
    a = _values(dtype).to(dtype)
    b = _values(dtype).to(dtype)
    _same_bool(op_name, getattr(E, op_name)()(a, b), reference(a, b))


@pytest.mark.parametrize("dtype", DTYPES)
def test_compare_nonfinite(dtype: torch.dtype) -> None:
    edge = torch.tensor(
        [float("-inf"), -1.0, -0.0, 0.0, 1.0, float("inf"), float("nan")],
        dtype=dtype,
        device="txda",
    )
    a = edge.repeat_interleave(edge.numel())
    b = edge.repeat(edge.numel())
    for op_name, reference in _COMPARE:
        _same_bool(op_name, getattr(E, op_name)()(a, b), reference(a, b))


@pytest.mark.parametrize("dtype", DTYPES)
def test_compare_broadcast(dtype: torch.dtype) -> None:
    a = torch.randn(SHAPE, dtype=dtype, device="txda")
    b = torch.randn(SHAPE[1], dtype=dtype, device="txda")
    _same_bool("gt broadcast", E.GtFwdOp()(a, b), torch.gt(a, b))
    _same_bool("le broadcast", E.LeFwdOp()(a, b), torch.le(a, b))


@pytest.mark.parametrize("dtype", DTYPES)
def test_where(dtype: torch.dtype) -> None:
    a = _values(dtype).to(dtype)
    b = _values(dtype).to(dtype)
    mask = torch.rand(SHAPE, device="txda") > 0.5
    out = E.WhereFwdOp()(mask, a, b)
    torch.txda.synchronize()
    assert out.cpu().equal(torch.where(mask, a, b).cpu())


@pytest.mark.parametrize("dtype", DTYPES)
def test_where_broadcast_mask(dtype: torch.dtype) -> None:
    a = _values(dtype).to(dtype)
    b = _values(dtype).to(dtype)
    mask = torch.rand(SHAPE[1], device="txda") > 0.5
    out = E.WhereFwdOp()(mask, a, b)
    torch.txda.synchronize()
    assert out.cpu().equal(torch.where(mask, a, b).cpu())


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("value", [-3.5, 0.0, 2.25])
def test_masked_fill_scalar(dtype: torch.dtype, value: float) -> None:
    x = _values(dtype).to(dtype)
    mask = torch.rand(SHAPE, device="txda") > 0.5
    out = E.MaskedFillScalarFwdOp(value=value)(x, mask)
    torch.txda.synchronize()
    assert out.cpu().equal(x.masked_fill(mask, value).cpu())


# ---------------------------------------------------------------------------
# Broadcast completion: middle axes, squeezed unit axes and multi-axis suffixes.


@pytest.mark.parametrize("dtype", DTYPES)
def test_binary_middle_broadcast(dtype: torch.dtype) -> None:
    # [256, 1, 1] is active on axis 1 of [16, 256, 56, 56]: the host turns it
    # into one value per output row.
    a = torch.randn((16, 256, 56, 56), dtype=dtype, device="txda")
    b = torch.randn((256, 1, 1), dtype=dtype, device="txda")
    _close("add middle", E.AddFwdOp()(a, b), (a.float() + b.float()).to(dtype).float(), dtype)
    _same_bool("gt middle", E.GtFwdOp()(a, b), torch.gt(a, b))


@pytest.mark.parametrize("dtype", DTYPES)
def test_binary_squeezed_inner(dtype: torch.dtype) -> None:
    # The unit leading axis is squeezed before staging.
    a = torch.randn((1024, 4096), dtype=dtype, device="txda")
    b = torch.randn((1, 4096), dtype=dtype, device="txda")
    _close("add squeezed inner", E.AddFwdOp()(a, b), (a.float() + b.float()).to(dtype).float(), dtype)
    _same_bool("gt squeezed inner", E.GtFwdOp()(a, b), torch.gt(a, b))


@pytest.mark.parametrize("dtype", DTYPES)
def test_select_multi_axis_suffix(dtype: torch.dtype) -> None:
    # A [512, 512] mask is a two-axis suffix of the [8, 16, 512, 512] output.
    mask = torch.rand((512, 512), device="txda") > 0.5
    a = torch.randn((8, 16, 512, 512), dtype=dtype, device="txda")
    b = torch.randn((8, 16, 512, 512), dtype=dtype, device="txda")
    torch.txda.synchronize()
    assert E.WhereFwdOp()(mask, a, b).cpu().equal(torch.where(mask, a, b).cpu())
    assert E.MaskedFillScalarFwdOp(value=1.5)(a, mask).cpu().equal(a.masked_fill(mask, 1.5).cpu())


@pytest.mark.parametrize("dtype", DTYPES)
def test_axes_broadcast_binary(dtype: torch.dtype) -> None:
    # [2, 1, 1, 5] is active on axis 0 and the last axis; each block pins the
    # axis-0 coordinate to a grid axis and reads an inner mask slice.
    a = torch.randn((2, 3, 4, 5), dtype=dtype, device="txda")
    b = torch.randn((2, 1, 1, 5), dtype=dtype, device="txda")
    _close("add axes", E.AddFwdOp()(a, b), (a.float() + b.float()).to(dtype).float(), dtype)
    _same_bool("gt axes", E.GtFwdOp()(a, b), torch.gt(a, b))


@pytest.mark.parametrize("dtype", DTYPES)
def test_axes_broadcast_select(dtype: torch.dtype) -> None:
    a = torch.randn((8, 16, 512, 512), dtype=dtype, device="txda")
    b = torch.randn((8, 16, 512, 512), dtype=dtype, device="txda")
    mask = torch.rand((8, 1, 1, 512), device="txda") > 0.5
    torch.txda.synchronize()
    assert E.WhereFwdOp()(mask, a, b).cpu().equal(torch.where(mask, a, b).cpu())
    assert E.MaskedFillScalarFwdOp(value=-1.5)(a, mask).cpu().equal(a.masked_fill(mask, -1.5).cpu())


@pytest.mark.parametrize("dtype", DTYPES)
def test_sign(dtype: torch.dtype) -> None:
    x = (torch.randn(SHAPE, dtype=torch.float32, device="txda") * 3).to(dtype)
    out = E.SignFwdOp()(x)
    torch.txda.synchronize()
    assert out.cpu().equal(torch.sign(x).cpu())


@pytest.mark.parametrize("dtype", DTYPES)
def test_rounding_edges(dtype: torch.dtype) -> None:
    x = torch.tensor(
        [float("nan"), float("inf"), float("-inf"), 1e10, -1e10, 3.5, -3.5, 2.5, 1.5, 0.5, -0.5],
        dtype=dtype,
        device="txda",
    )
    for op_name, reference in (
        ("FloorFwdOp", torch.floor),
        ("CeilFwdOp", torch.ceil),
        ("TruncFwdOp", torch.trunc),
        ("RoundFwdOp", torch.round),
    ):
        got = getattr(E, op_name)()(x).cpu()
        want = reference(x).cpu()
        assert ((got == want) | (got.isnan() & want.isnan())).all(), f"{op_name} edge mismatch"


_PREDICATES = [
    ("IsnanFwdOp", torch.isnan),
    ("IsinfFwdOp", torch.isinf),
    ("IsfiniteFwdOp", torch.isfinite),
]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("op_name", "reference"), _PREDICATES)
def test_predicates(dtype: torch.dtype, op_name: str, reference) -> None:
    x = torch.randn(SHAPE, dtype=torch.float32, device="txda").to(dtype)
    flat = x.view(-1)
    quarter = flat.numel() // 4
    flat[:quarter] = float("nan")
    flat[quarter : 2 * quarter] = float("inf")
    flat[2 * quarter : 3 * quarter] = float("-inf")
    _same_bool(op_name, getattr(E, op_name)()(x), reference(x))


@pytest.mark.parametrize("dtype", DTYPES)
def test_nan_to_num(dtype: torch.dtype) -> None:
    x = torch.randn(SHAPE, dtype=torch.float32, device="txda").to(dtype)
    flat = x.view(-1)
    quarter = flat.numel() // 4
    flat[:quarter] = float("nan")
    flat[quarter : 2 * quarter] = float("inf")
    flat[2 * quarter : 3 * quarter] = float("-inf")
    out = E.NanToNumFwdOp()(x)
    torch.txda.synchronize()
    want = torch.nan_to_num(x, 0.0)
    assert (out.cpu() == want.cpu()).all(), "nan_to_num differs from torch"


@pytest.mark.parametrize("dtype", DTYPES)
def test_select_nonfinite(dtype: torch.dtype) -> None:
    # A real select keeps NaN/inf in the selected lane and never reads the
    # unselected one, so the arithmetic-blend caveat is gone.
    x = torch.randn(SHAPE, dtype=torch.float32, device="txda").to(dtype)
    flat = x.view(-1)
    quarter = flat.numel() // 4
    flat[:quarter] = float("nan")
    flat[quarter : 2 * quarter] = float("inf")
    flat[2 * quarter : 3 * quarter] = float("-inf")
    y = torch.randn(SHAPE, dtype=dtype, device="txda")
    mask = torch.rand(SHAPE, device="txda") > 0.5
    got = E.WhereFwdOp()(mask, x, y).cpu()
    want = torch.where(mask, x, y).cpu()
    assert ((got == want) | (got.isnan() & want.isnan())).all()
    got = E.MaskedFillScalarFwdOp(value=1.5)(x, mask).cpu()
    want = x.masked_fill(mask, 1.5).cpu()
    assert ((got == want) | (got.isnan() & want.isnan())).all()
