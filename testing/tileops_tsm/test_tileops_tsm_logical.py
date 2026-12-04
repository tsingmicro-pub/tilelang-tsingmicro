"""Boolean TileOPs operators served by the tsm target (bool inputs only)."""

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

from tileops.reduction import AllFwdOp, AnyFwdOp  # noqa: E402
from tileops.elementwise import LogicalAndFwdOp, LogicalNotFwdOp, LogicalOrFwdOp  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def txda_device() -> None:
    if not os.environ.get("TXDA_VISIBLE_DEVICES"):
        pytest.skip("set TXDA_VISIBLE_DEVICES (e.g. 12) to run TX81 device tests")
    if not torch.txda.is_available() or torch.txda.device_count() == 0:
        pytest.skip("no usable TX81 device")
    torch.txda.set_device(0)


def _mask(shape) -> torch.Tensor:
    return torch.rand(shape, device="txda") > 0.5


def _equal(name: str, got, ref) -> None:
    torch.txda.synchronize()
    assert got.dtype == torch.bool and got.shape == ref.shape, f"{name}: {got.dtype} {got.shape}"
    assert torch.equal(got.cpu(), ref.cpu()), f"{name}: values differ"


def test_logical_not() -> None:
    x = _mask((512, 1024))
    _equal("logical_not", LogicalNotFwdOp()(x), torch.logical_not(x))


@pytest.mark.parametrize("name", ["and", "or"])
def test_logical_binary_broadcast(name: str) -> None:
    op = LogicalAndFwdOp if name == "and" else LogicalOrFwdOp
    reference = torch.logical_and if name == "and" else torch.logical_or
    a = _mask((512, 1024))
    b = _mask((512, 1024))
    _equal(f"{name} same", op()(a, b), reference(a, b))
    inner = _mask((1024,))
    _equal(f"{name} inner", op()(a, inner), reference(a, inner))
    outer = _mask((512, 1))
    _equal(f"{name} outer", op()(a, outer), reference(a, outer))


@pytest.mark.parametrize("name", ["all", "any"])
@pytest.mark.parametrize(
    ("shape", "dim", "keepdim"),
    [
        pytest.param((32, 4096), -1, False, id="last"),
        pytest.param((32, 4096), 0, False, id="dim0"),
        pytest.param((32, 4096), -1, True, id="keepdim"),
        pytest.param((4, 8, 16), [0, 2], False, id="multi"),
        pytest.param((32, 4096), None, False, id="all-axes"),
    ],
)
def test_all_any(name: str, shape, dim, keepdim) -> None:
    op = AllFwdOp if name == "all" else AnyFwdOp
    reference = torch.all if name == "all" else torch.any
    x = _mask(shape)
    if dim is None:
        expected = reference(x)
    else:
        expected = reference(x, dim=dim, keepdim=keepdim)
    _equal(f"{name} {shape} dim={dim} keepdim={keepdim}", op(dim=dim, keepdim=keepdim)(x), expected)


def test_numeric_logical_is_refused() -> None:
    x = torch.randn(64, 64, device="txda")
    with pytest.raises(Exception, match="tsm cannot serve LogicalNotFwdOp"):
        LogicalNotFwdOp()(x)
    with pytest.raises(Exception, match="tsm cannot serve AllFwdOp"):
        AllFwdOp(dim=-1)(x)
