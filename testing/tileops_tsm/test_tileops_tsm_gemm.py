"""TileOPs dense and batched GEMM served by the tsm target on TX81."""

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

from tileops.gemm import BMMFwdOp, GEMMFwdOp  # noqa: E402

HALF = [torch.float16, torch.bfloat16]


@pytest.fixture(scope="module", autouse=True)
def txda_device() -> None:
    if not os.environ.get("TXDA_VISIBLE_DEVICES"):
        pytest.skip("set TXDA_VISIBLE_DEVICES (e.g. 24) to run TX81 device tests")
    if not torch.txda.is_available() or torch.txda.device_count() == 0:
        pytest.skip("no usable TX81 device")
    torch.txda.set_device(0)


def _close(name: str, got, ref, dtype: torch.dtype, k: int) -> None:
    torch.txda.synchronize()
    got = got.float().cpu()
    ref = ref.float().cpu()
    # TileOPs' summation-order bound for a 16-bit product summed over k terms.
    tol = 1e-3 if dtype == torch.float16 else 1.6e-2
    atol = tol * max(1.0, k / 2048.0)
    torch.testing.assert_close(got, ref, rtol=tol, atol=atol, msg=lambda text: f"{name}: {text}")


@pytest.mark.parametrize("dtype", HALF)
@pytest.mark.parametrize("trans_a", [False, True])
@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_gemm_transposes(dtype: torch.dtype, trans_a: bool, trans_b: bool, bias: bool) -> None:
    m = n = k = 512
    a = torch.randn((k, m) if trans_a else (m, k), dtype=dtype, device="txda")
    b = torch.randn((n, k) if trans_b else (k, n), dtype=dtype, device="txda")
    args = [a, b]
    bias_tensor = None
    if bias:
        bias_tensor = torch.randn(n, dtype=dtype, device="txda")
        args.append(bias_tensor)
    out = GEMMFwdOp(trans_a=trans_a, trans_b=trans_b)(*args)
    af = a.float().T if trans_a else a.float()
    bf = b.float().T if trans_b else b.float()
    ref = af @ bf
    if bias_tensor is not None:
        ref = ref + bias_tensor.float()
    _close(f"gemm ta={trans_a} tb={trans_b} bias={bias}", out, ref, dtype, k)


@pytest.mark.parametrize("dtype", HALF)
def test_gemm_square_1k(dtype: torch.dtype) -> None:
    m = n = k = 1024
    a = torch.randn(m, k, dtype=dtype, device="txda")
    b = torch.randn(k, n, dtype=dtype, device="txda")
    out = GEMMFwdOp(trans_b=False)(a, b)
    _close("gemm 1024^3", out, a.float() @ b.float(), dtype, k)


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [(128, 2112, 7168), (4096, 2112, 7168)],
)
def test_gemm_decode_prefill_shapes(m: int, n: int, k: int) -> None:
    dtype = torch.bfloat16
    a = torch.randn(m, k, dtype=dtype, device="txda")
    b = torch.randn(n, k, dtype=dtype, device="txda")  # trans_b default true
    out = GEMMFwdOp()(a, b)
    _close(f"gemm {m}x{n}x{k}", out, a.float() @ b.float().T, dtype, k)


@pytest.mark.parametrize("dtype", HALF)
@pytest.mark.parametrize(
    ("batch", "m", "n", "k"),
    [(8, 128, 128, 128), (32, 256, 256, 256), (16, 512, 512, 512)],
)
def test_bmm(dtype: torch.dtype, batch: int, m: int, n: int, k: int) -> None:
    a = torch.randn(batch, m, k, dtype=dtype, device="txda")
    b = torch.randn(batch, k, n, dtype=dtype, device="txda")
    out = BMMFwdOp()(a, b)
    _close(f"bmm {batch}x{m}x{n}x{k}", out, torch.bmm(a.float(), b.float()), dtype, k)
