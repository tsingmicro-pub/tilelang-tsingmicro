"""Fused-gated, PReLU and sinusoidal operators served by the tsm target."""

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

from tileops.elementwise import (  # noqa: E402
    GELUAndMulFwdOp,
    PReLUFwdOp,
    SiLUAndMulFwdOp,
    SinusoidalFwdOp,
)

TOL = {torch.float16: 1e-2, torch.bfloat16: 1.6e-2, torch.float32: 1e-5}
FLOAT = [torch.float16, torch.bfloat16, torch.float32]


@pytest.fixture(scope="module", autouse=True)
def txda_device() -> None:
    if not os.environ.get("TXDA_VISIBLE_DEVICES"):
        pytest.skip("set TXDA_VISIBLE_DEVICES (e.g. 24) to run TX81 device tests")
    if not torch.txda.is_available() or torch.txda.device_count() == 0:
        pytest.skip("no usable TX81 device")
    torch.txda.set_device(0)


def _close(name: str, got, ref, dtype: torch.dtype, tol=None) -> None:
    torch.txda.synchronize()
    got = got.float().cpu()
    ref = ref.float().cpu()
    bound = TOL[dtype] if tol is None else tol
    torch.testing.assert_close(got, ref, rtol=bound, atol=bound, msg=lambda text: f"{name}: {text}")


@pytest.mark.parametrize("dtype", FLOAT)
@pytest.mark.parametrize("gate", ["silu", "gelu-tanh"])
def test_fused_gated(dtype: torch.dtype, gate: str) -> None:
    rows, cols = 256, 1024
    x = torch.randn(rows, 2 * cols, dtype=dtype, device="txda")
    xf = x.float()
    if gate == "silu":
        out = SiLUAndMulFwdOp()(x)
        expected = F.silu(xf[:, :cols]) * xf[:, cols:]
    else:
        out = GELUAndMulFwdOp(approximate="tanh")(x)
        expected = F.gelu(xf[:, :cols], approximate="tanh") * xf[:, cols:]
    _close(f"gated {gate}", out, expected, dtype)


def test_fused_gated_exact_gelu_is_refused() -> None:
    x = torch.randn(4, 8, dtype=torch.float16, device="txda")
    with pytest.raises(Exception, match="tsm cannot serve GELUAndMulFwdOp"):
        GELUAndMulFwdOp(approximate="none")(x)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_prelu_channel_weight(dtype: torch.dtype) -> None:
    x = torch.randn(16, 256, 56, 56, dtype=dtype, device="txda")
    w = torch.randn(256, dtype=dtype, device="txda")
    out = PReLUFwdOp()(x, w)
    _close("prelu channel", out, F.prelu(x.float(), w.float()), dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_prelu_scalar_and_last_axis(dtype: torch.dtype) -> None:
    x = torch.randn(64, 128, dtype=dtype, device="txda")
    scalar = torch.randn(1, dtype=dtype, device="txda")
    _close("prelu scalar", PReLUFwdOp()(x, scalar), F.prelu(x.float(), scalar.float()), dtype)

    x2 = torch.randn(64, 128, dtype=dtype, device="txda")
    w2 = torch.randn(128, dtype=dtype, device="txda")
    _close("prelu last axis", PReLUFwdOp()(x2, w2), F.prelu(x2.float(), w2.float()), dtype)


@pytest.mark.parametrize("out_dtype", [torch.float16, torch.float32])
def test_sinusoidal(out_dtype: torch.dtype) -> None:
    seq_len, d_model = 256, 512
    out = SinusoidalFwdOp(seq_len=seq_len, d_model=d_model, out_dtype=out_dtype)()
    pos = torch.arange(seq_len, dtype=torch.float32, device="txda").unsqueeze(1)
    dim = torch.arange(0, d_model, 2, dtype=torch.float32, device="txda")
    angles = pos / torch.pow(10000.0, dim / d_model)
    expected = torch.zeros(seq_len, d_model, dtype=torch.float32, device="txda")
    expected[:, 0::2] = torch.sin(angles)
    expected[:, 1::2] = torch.cos(angles)
    _close("sinusoidal", out, expected.to(out_dtype), out_dtype)


# ---------------------------------------------------------------------------
# Mamba SSD helpers and attention-state merging.


@pytest.mark.parametrize(
    ("batch", "seq", "heads", "chunk", "out_dtype", "softplus", "bias"),
    [
        pytest.param(1, 512, 8, 128, torch.float16, True, False, id="softplus"),
        pytest.param(2, 256, 4, 64, torch.bfloat16, True, True, id="softplus-bias"),
        pytest.param(1, 128, 4, 32, torch.float32, False, False, id="plain"),
    ],
)
def test_ssd_chunk_cumsum(batch, seq, heads, chunk, out_dtype, softplus, bias) -> None:
    from tileops.mamba import SSDChunkCumsumFwdOp

    from workloads.mamba import ssd_chunk_cumsum_fwd_ref

    dt = torch.randn((batch, seq, heads), dtype=torch.float32, device="txda")
    a = -torch.rand((heads,), dtype=torch.float32, device="txda")
    dt_bias = torch.randn((heads,), dtype=torch.float32, device="txda") if bias else None
    got = SSDChunkCumsumFwdOp(chunk_size=chunk, out_dtype=out_dtype, dt_softplus=softplus)(dt, a, **({"dt_bias": dt_bias} if bias else {}))
    torch.txda.synchronize()
    want = ssd_chunk_cumsum_fwd_ref(dt, a, seq // chunk, chunk, dt_bias=dt_bias, dt_softplus=softplus, dtype=out_dtype)
    for index, (actual, reference) in enumerate(zip(got, want, strict=True)):
        tol = 2e-3 if out_dtype == torch.float16 else 1.6e-2
        torch.testing.assert_close(
            actual.float().cpu(),
            reference.float().cpu(),
            rtol=1e-3,
            atol=tol,
            msg=lambda text, i=index: f"output {i}: {text}",
        )


@pytest.mark.parametrize(
    ("batch", "chunks", "heads", "state", "dtype", "initial"),
    [
        pytest.param(1, 4, 4, 8, torch.float16, False, id="no-init"),
        pytest.param(2, 8, 4, 16, torch.float16, True, id="init"),
        pytest.param(1, 16, 8, 32, torch.bfloat16, True, id="wide"),
    ],
)
def test_ssd_state_passing(batch, chunks, heads, state, dtype, initial) -> None:
    from tileops.mamba import SSDStatePassingFwdOp

    from workloads.mamba import ssd_state_passing_fwd_ref

    states = torch.randn((batch, chunks, heads, state), dtype=dtype, device="txda") * 0.1
    decay = -torch.rand((batch, heads, chunks), dtype=torch.float32, device="txda").cumsum(-1)
    init = torch.randn((batch, heads, state), dtype=torch.float32, device="txda") * 0.1 if initial else None
    got = SSDStatePassingFwdOp()(states, decay, init)
    torch.txda.synchronize()
    want = ssd_state_passing_fwd_ref(states, decay, init)
    tol = 2e-3 if dtype == torch.float16 else 1.6e-2
    for index, (actual, reference) in enumerate(zip(got, want, strict=True)):
        torch.testing.assert_close(
            actual.float().cpu(),
            reference.float().cpu(),
            rtol=1e-3,
            atol=tol,
            msg=lambda text, i=index: f"output {i}: {text}",
        )


@pytest.mark.parametrize(
    ("tokens", "heads", "dim", "dtype", "lse_base"),
    [
        pytest.param(64, 4, 32, torch.float16, "e", id="e"),
        pytest.param(32, 8, 64, torch.bfloat16, "e", id="e-bf16"),
        pytest.param(64, 4, 32, torch.float16, "2", id="base2"),
    ],
)
def test_merge_attention_states(tokens, heads, dim, dtype, lse_base) -> None:
    import math

    from tileops.attention import MergeAttentionStatesFwdOp

    value_a = torch.randn((tokens, heads, dim), dtype=dtype, device="txda")
    value_b = torch.randn((tokens, heads, dim), dtype=dtype, device="txda")
    lse_a = torch.randn((tokens, heads), dtype=torch.float32, device="txda") * 4 + 5
    lse_b = torch.randn((tokens, heads), dtype=torch.float32, device="txda") * 4 + 5
    if lse_base == "2":
        lse_a = lse_a / math.log(2)
        lse_b = lse_b / math.log(2)
    got = MergeAttentionStatesFwdOp(lse_base=lse_base)(value_a, lse_a, value_b, lse_b)
    torch.txda.synchronize()
    maximum = torch.maximum(lse_a, lse_b)
    exp, log = (torch.exp2, torch.log2) if lse_base == "2" else (torch.exp, torch.log)
    a, b = exp(lse_a - maximum), exp(lse_b - maximum)
    total = a + b
    want_v = value_a.float() * (a / total)[..., None] + value_b.float() * (b / total)[..., None]
    want_s = log(total) + maximum
    tol = 2e-3 if dtype == torch.float16 else 1.6e-2
    torch.testing.assert_close(got[0].float().cpu(), want_v.cpu(), rtol=tol, atol=tol)
    torch.testing.assert_close(got[1].cpu(), want_s.cpu(), rtol=tol, atol=tol)
