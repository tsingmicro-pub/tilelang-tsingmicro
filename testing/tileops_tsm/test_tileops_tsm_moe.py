"""TileOPs MoE ops served by the tsm target on the TX81 device.

`FusedTopKFwdOp` selection is checked as a set (a near-tie may pick either
expert, as the op's tolerance allows) and every returned weight against its f32
score. `MoEPermuteAlignFwdOp` is exact against the workload reference.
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

from tileops import moe as MOE  # noqa: E402
from workloads.moe import ref_permute_align  # noqa: E402

# The op's documented routing tolerance: 1e-5 relative plus 1e-6 absolute.
_ROUTING_RTOL = 1e-5
_ROUTING_ATOL = 1e-6
_WEIGHT_RTOL = 1e-4


@pytest.fixture(scope="module", autouse=True)
def txda_device() -> None:
    if not os.environ.get("TXDA_VISIBLE_DEVICES"):
        pytest.skip("set TXDA_VISIBLE_DEVICES (e.g. 24) to run TX81 device tests")
    if not torch.txda.is_available() or torch.txda.device_count() == 0:
        pytest.skip("no usable TX81 device")
    torch.txda.set_device(0)


def _scores(gating: torch.Tensor, scoring: str) -> torch.Tensor:
    logits = gating.float()
    return torch.softmax(logits, -1) if scoring == "softmax" else logits.sigmoid()


def _kept_expert_mask(selection, groups: int, topk_group: int, biased: bool):
    """The experts inside the ``topk_group`` best groups, or None without grouping."""

    if groups == 1 or topk_group >= groups:
        return None
    grouped = selection.view(selection.shape[0], groups, -1)
    if biased:
        group_scores = grouped.topk(2, dim=-1).values.sum(-1)
    else:
        group_scores = grouped.max(dim=-1).values
    kept = group_scores.sort(dim=-1, descending=True, stable=True).indices[:, :topk_group]
    kept_groups = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(1, kept, True)
    return kept_groups.repeat_interleave(selection.shape[-1] // groups, dim=-1)


def _check(name, gating, bias, ids, weights, top_k, scoring, renormalize, scale, groups=1, topk_group=1) -> None:
    rows, experts = gating.shape
    torch.txda.synchronize()
    assert ids.shape == (rows, top_k) and ids.dtype == torch.int32
    assert weights.shape == (rows, top_k) and weights.dtype == torch.float32
    assert ((ids >= 0) & (ids < experts)).all(), f"{name}: id out of range"
    assert (ids.sort(-1).values[:, 1:] != ids.sort(-1).values[:, :-1]).all(), f"{name}: duplicate expert"

    scores = _scores(gating, scoring)
    selection = scores if bias is None else scores + bias
    kept = _kept_expert_mask(selection, groups, topk_group, bias is not None)
    if kept is not None:
        selection = selection.masked_fill(~kept, float("-inf"))
    # Every returned id must be within the routing tolerance of the top-k cut.
    cut = selection.topk(top_k, dim=-1).values[:, -1:]
    slack = _ROUTING_RTOL * cut.abs() + _ROUTING_ATOL
    assert (selection.gather(1, ids.long()) >= cut - slack).all(), f"{name}: id below the top-k cut"

    expected = scores.gather(1, ids.long())
    if renormalize:
        expected = expected / expected.sum(-1, keepdim=True)
    expected = expected * scale
    torch.testing.assert_close(weights, expected, rtol=_WEIGHT_RTOL, atol=0, msg=lambda text: f"{name}: {text}")


_CASES = [
    pytest.param((8, 20), 4, "sigmoid", False, False, 1.0, 1, 1, torch.float32, id="sigmoid"),
    pytest.param((8, 20), 4, "sigmoid", True, False, 1.0, 1, 1, torch.float32, id="sigmoid-renormalize"),
    pytest.param((8, 20), 4, "sigmoid", False, True, 1.0, 1, 1, torch.float32, id="sigmoid-bias"),
    pytest.param((16, 128), 8, "sigmoid", True, True, 2.5, 1, 1, torch.float32, id="sigmoid-bias-scaled"),
    pytest.param((32, 64), 8, "softmax", False, False, 1.0, 1, 1, torch.float32, id="softmax"),
    pytest.param((32, 64), 8, "softmax", True, False, 1.0, 1, 1, torch.float32, id="softmax-renormalize"),
    pytest.param((7, 33), 3, "softmax", True, False, 1.0, 1, 1, torch.float32, id="prime-rows"),
    pytest.param((1, 64), 2, "sigmoid", True, False, 1.0, 1, 1, torch.float32, id="single-token"),
    pytest.param((129, 256), 8, "softmax", False, False, 1.0, 1, 1, torch.float16, id="wide-f16"),
    pytest.param((64, 96), 6, "sigmoid", True, True, 1.0, 1, 1, torch.bfloat16, id="bias-bf16"),
    # Group-limited routing: DeepSeek-V3's 8 groups keeping 4, plus smaller variants.
    pytest.param((32, 256), 8, "sigmoid", True, True, 2.5, 8, 4, torch.float32, id="grouped-ds-v3"),
    pytest.param((1, 256), 8, "sigmoid", True, True, 2.5, 8, 4, torch.bfloat16, id="grouped-single-token"),
    pytest.param((16, 64), 4, "sigmoid", True, False, 1.0, 4, 2, torch.float32, id="grouped-unbiased"),
    pytest.param((16, 64), 4, "softmax", True, False, 1.0, 4, 2, torch.float16, id="grouped-softmax"),
    pytest.param((8, 32), 4, "sigmoid", True, True, 1.0, 4, 3, torch.float32, id="grouped-keep-three"),
    pytest.param((9, 24), 2, "softmax", False, False, 1.0, 4, 2, torch.float32, id="grouped-prime-rows"),
]


@pytest.mark.parametrize(
    ("shape", "top_k", "scoring", "renormalize", "with_bias", "scale", "groups", "topk_group", "dtype"),
    _CASES,
)
def test_fused_topk(shape, top_k, scoring, renormalize, with_bias, scale, groups, topk_group, dtype) -> None:
    torch.manual_seed(0)
    rows, experts = shape
    gating = torch.randn(shape, dtype=dtype, device="txda")
    bias = torch.randn(experts, dtype=torch.float32, device="txda") * 0.1 if with_bias else None
    op = MOE.FusedTopKFwdOp(
        top_k=top_k,
        scoring_func=scoring,
        renormalize=renormalize,
        num_expert_group=groups,
        topk_group=topk_group,
        routed_scaling_factor=scale,
    )
    weights, ids = op(gating, bias)
    name = f"topk {shape} k={top_k} {scoring} renorm={renormalize} bias={with_bias} scale={scale} groups={groups}/{topk_group} {dtype}"
    _check(name, gating, bias, ids, weights, top_k, scoring, renormalize, scale, groups, topk_group)


def test_fused_topk_single_expert_is_refused() -> None:
    gating = torch.randn(8, 1, device="txda")
    op = MOE.FusedTopKFwdOp(top_k=1, scoring_func="sigmoid")
    with pytest.raises(tileops_tsm.TsmUnsupported, match="cannot be reduced or scanned"):
        op(gating)


_ALIGN_CASES = [
    pytest.param(32, 8, 32, 8, id="small-block"),
    pytest.param(1, 8, 128, 64, id="single-token"),
    pytest.param(32, 8, 128, 64, id="qwen3-t32"),
    pytest.param(512, 8, 128, 64, id="qwen3-t512"),
    pytest.param(512, 8, 256, 64, id="ds-v3-t512"),
    pytest.param(512, 8, 384, 64, id="kimi-k2-t512"),
    # Past 4096 routes the split path runs, with the routes and experts divided
    # over one block per device tile.
    pytest.param(513, 8, 4, 4, id="t513-e4-multi"),
    pytest.param(4096, 8, 128, 64, id="qwen3-t4096"),
    pytest.param(4096, 8, 256, 64, id="ds-v3-t4096"),
    pytest.param(4096, 8, 384, 64, id="kimi-k2-t4096"),
]


@pytest.mark.parametrize(("rows", "k", "experts", "block"), _ALIGN_CASES)
def test_moe_permute_align(rows, k, experts, block) -> None:
    torch.manual_seed(0)
    ids = torch.randint(0, experts, (rows, k), dtype=torch.int32, device="txda")
    op = MOE.MoEPermuteAlignFwdOp(num_experts=experts, block_size=block)
    got_sorted, got_exp, got_cnt = op(ids)
    torch.txda.synchronize()
    capacity = rows * k + (experts + 1) * (block - 1)
    nblocks = -(-capacity // block)
    ref_sorted, ref_exp, ref_cnt = ref_permute_align(ids, block, experts)
    ref_sorted = torch.nn.functional.pad(ref_sorted, (0, capacity - ref_sorted.numel()), value=rows * k)
    ref_exp = torch.nn.functional.pad(ref_exp, (0, nblocks - ref_exp.numel()), value=experts)
    name = f"align T={rows} K={k} E={experts} BS={block}"
    assert torch.equal(got_cnt, ref_cnt), f"{name}: num_tokens_post_pad"
    assert torch.equal(got_exp, ref_exp), f"{name}: expert_ids"
    assert torch.equal(got_sorted, ref_sorted), f"{name}: sorted_token_ids"


def test_moe_permute_align_refuses_a_shape_past_the_watchdog() -> None:
    # Sixteen tiles hold at most 16 * 4096 routes; past that the accelerator
    # watchdog aborts a tile's kernel and faults the device, so the target
    # refuses.
    ids = torch.randint(0, 128, (16384, 8), dtype=torch.int32, device="txda")
    op = MOE.MoEPermuteAlignFwdOp(num_experts=128, block_size=64)
    with pytest.raises(tileops_tsm.TsmUnsupported, match="watchdog"):
        op(ids)


def test_moe_permute_align_refuses_a_shape_without_a_common_tile_count() -> None:
    # The split path divides the routes and the experts over the tiles, so a
    # pair with no common tile count is refused rather than launched serially.
    ids = torch.randint(0, 97, (513, 8), dtype=torch.int32, device="txda")
    op = MOE.MoEPermuteAlignFwdOp(num_experts=97, block_size=64)
    with pytest.raises(tileops_tsm.TsmUnsupported, match="tile count"):
        op(ids)


def test_moe_permute_align_rejects_a_non_power_of_two_block() -> None:
    ids = torch.randint(0, 8, (8, 2), dtype=torch.int32, device="txda")
    op = MOE.MoEPermuteAlignFwdOp(num_experts=8, block_size=48)
    with pytest.raises(tileops_tsm.TsmUnsupported, match="block_size"):
        op(ids)
