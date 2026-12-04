"""BatchNorm forward (training and inference) served by the tsm target."""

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

from tileops.norm import BatchNormFwdOp  # noqa: E402

TOL = {torch.float16: 1e-2, torch.bfloat16: 2e-2, torch.float32: 1e-5}
STAT_TOL = 1e-4
EPS = 1e-5
MOMENTUM = 0.1


@pytest.fixture(scope="module", autouse=True)
def txda_device() -> None:
    if not os.environ.get("TXDA_VISIBLE_DEVICES"):
        pytest.skip("set TXDA_VISIBLE_DEVICES (e.g. 12) to run TX81 device tests")
    if not torch.txda.is_available() or torch.txda.device_count() == 0:
        pytest.skip("no usable TX81 device")
    torch.txda.set_device(0)


def _close(name, got, ref, tol) -> None:
    torch.txda.synchronize()
    got = got.float().cpu()
    ref = ref.float().cpu()
    torch.testing.assert_close(got, ref, rtol=tol, atol=tol, msg=lambda text: f"{name}: {text}")


@pytest.mark.parametrize(
    ("shape", "dtype"),
    [
        ((8, 64, 32, 32), torch.float16),
        ((8, 64, 32, 32), torch.bfloat16),
        ((32, 64), torch.float16),  # L = [], one spatial element per channel
        ((4, 128, 32, 32), torch.float16),
        ((4, 64, 16, 16), torch.float32),
    ],
)
def test_batch_norm_training(shape, dtype) -> None:
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=dtype, device="txda")
    channels = shape[1]
    running_mean = torch.randn(channels, device="txda") * 0.1
    running_var = torch.rand(channels, device="txda") + 0.5
    weight = torch.randn(channels, device="txda")
    bias = torch.randn(channels, device="txda")
    mean0, var0 = running_mean.clone(), running_var.clone()

    out, mean, invstd = BatchNormFwdOp(training=True, momentum=MOMENTUM, eps=EPS)(x, running_mean, running_var, weight, bias)
    torch.txda.synchronize()

    xf = x.float()
    expected_y = F.batch_norm(xf, mean0.clone(), var0.clone(), weight, bias, True, MOMENTUM, EPS)
    var_ref, mean_ref = torch.var_mean(xf, dim=[0, *range(2, x.ndim)], correction=0)
    invstd_ref = torch.rsqrt(var_ref + EPS)
    _close("batch norm output", out, expected_y, TOL[dtype])
    _close("batch norm save_mean", mean, mean_ref, TOL[dtype])
    _close("batch norm save_invstd", invstd, invstd_ref, TOL[dtype] * 10)

    count = xf.numel() // channels
    unbiased = count / (count - 1)
    # torch_txda's F.batch_norm does not mutate the running statistics, so the
    # documented update is checked directly.
    _close(
        "batch norm running mean",
        running_mean,
        (1 - MOMENTUM) * mean0 + MOMENTUM * mean_ref,
        STAT_TOL,
    )
    _close(
        "batch norm running var",
        running_var,
        (1 - MOMENTUM) * var0 + MOMENTUM * var_ref * unbiased,
        STAT_TOL,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_batch_norm_inference(dtype) -> None:
    torch.manual_seed(0)
    shape = (8, 64, 32, 32)
    x = torch.randn(shape, dtype=dtype, device="txda")
    channels = shape[1]
    running_mean = torch.randn(channels, device="txda") * 0.1
    running_var = torch.rand(channels, device="txda") + 0.5
    weight = torch.randn(channels, device="txda")
    bias = torch.randn(channels, device="txda")
    out, mean, invstd = BatchNormFwdOp(training=False, eps=EPS)(x, running_mean, running_var, weight, bias)
    torch.txda.synchronize()
    expected = F.batch_norm(x.float(), running_mean.clone(), running_var.clone(), weight, bias, False, MOMENTUM, EPS)
    _close("batch norm eval output", out, expected, TOL[dtype])
    assert mean is None and invstd is None


def test_runner_scores_the_documented_running_stat_update() -> None:
    """The runner checks the running statistics against their documented update.

    torch_txda's ``F.batch_norm`` copies them to the CPU for its in-place write, so the
    reference's clones come back unchanged; a runner that compared those would report the
    documented update as a mismatch.
    """
    from tileops_tsm.runner import FAIL, run

    cases = run({"norm"}, {"BatchNormFwdOp"}, 1, None)
    assert cases, "the manifest selected no BatchNormFwdOp case"
    assert cases[0].status != FAIL, cases[0].reason


@pytest.mark.parametrize(
    ("shape", "dtype"),
    [
        ((8, 16, 8, 8), torch.float16),
        ((8, 16, 8, 8), torch.bfloat16),
        ((4, 8, 32), torch.float32),
    ],
)
def test_batch_norm_backward(shape, dtype) -> None:
    from tileops.norm import BatchNormBwdOp

    from workloads.norm import batch_norm_backward

    x = torch.randn(shape, dtype=dtype, device="txda")
    grad_out = torch.randn_like(x)
    axes = [0, *range(2, x.ndim)]
    var, mean = torch.var_mean(x.float(), dim=axes, correction=0)
    rstd = torch.rsqrt(var + 1e-5)
    weight = torch.rand(shape[1], dtype=torch.float32, device="txda") + 0.5
    got = BatchNormBwdOp()(grad_out, x, mean, rstd, weight=weight)
    torch.txda.synchronize()
    want = batch_norm_backward(grad_out, x, mean, rstd, weight)
    bounds = {torch.float32: 1e-4, torch.float16: 1e-2, torch.bfloat16: 2e-2}[dtype]
    for actual, reference in zip(got, want, strict=True):
        torch.testing.assert_close(actual.float().cpu(), reference.float().cpu(), rtol=bounds, atol=bounds)
