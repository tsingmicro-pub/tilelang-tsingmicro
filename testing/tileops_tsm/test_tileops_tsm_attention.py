"""Dense GQA attention served by the tsm target.

The reference follows the manifest: BSHD tensors, query row ``i`` at KV
position ``i + S_kv - S_q``, GQA by repeating each KV head ``H / H_kv`` times,
and an optional softcap. The served slice is one query block (``S_q <= 64``)
within a bounded KV unroll; larger shapes are refused with the reason.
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

from tileops.attention import GQADenseFwdOp, GQADenseWithLSEFwdOp, GQAVarlenFwdOp  # noqa: E402

TOL = {torch.float16: 2e-2, torch.bfloat16: 4e-2}


@pytest.fixture(scope="module", autouse=True)
def txda_device() -> None:
    if not os.environ.get("TXDA_VISIBLE_DEVICES"):
        pytest.skip("set TXDA_VISIBLE_DEVICES (e.g. 28) to run TX81 device tests")
    if not torch.txda.is_available() or torch.txda.device_count() == 0:
        pytest.skip("no usable TX81 device")
    torch.txda.set_device(0)


def _reference(q, k, v, is_causal, softcap=None, sm_scale=None, window_left=-1, window_right=-1, sinks=None):
    """FP32 scores, softmax, and the BSHD output the manifest describes."""

    batch, s_q, heads, dim = q.shape
    s_kv, heads_kv = k.shape[1], k.shape[2]
    group = heads // heads_kv
    qf = q.transpose(1, 2).float()
    kf = k.repeat_interleave(group, dim=2).transpose(1, 2).float()
    vf = v.repeat_interleave(group, dim=2).transpose(1, 2).float()
    scale = dim**-0.5 if sm_scale is None else sm_scale
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    if softcap is not None and softcap > 0:
        scores = softcap * torch.tanh(scores / softcap)
    pos = torch.arange(s_q, device=q.device).view(-1, 1) + (s_kv - s_q)
    keys = torch.arange(s_kv, device=q.device).view(1, -1)
    visible = torch.ones((s_q, s_kv), dtype=torch.bool, device=q.device)
    if is_causal:
        visible = visible & (keys <= pos)
    if window_left >= 0:
        visible = visible & (keys >= pos - window_left)
    if window_right >= 0:
        visible = visible & (keys <= pos + window_right)
    scores = scores.masked_fill(~visible, float("-inf"))
    if sinks is not None:
        column = sinks.view(1, heads, 1, 1).expand(batch, heads, s_q, 1)
        scores = torch.cat((scores, column), dim=-1)
    output = (torch.softmax(scores, dim=-1)[..., :s_kv] @ vf).transpose(1, 2).to(q.dtype)
    return output, scores


def _inputs(batch, s_q, s_kv, heads, heads_kv, dim, dtype):
    q = torch.randn(batch, s_q, heads, dim, dtype=dtype, device="txda")
    k = torch.randn(batch, s_kv, heads_kv, dim, dtype=dtype, device="txda")
    v = torch.randn_like(k)
    return q, k, v


_CASES = [
    pytest.param(2, 1, 256, 4, 2, 64, torch.float16, True, None, id="decode-f16"),
    pytest.param(1, 8, 192, 4, 1, 128, torch.float16, True, None, id="draft8-kv-pad"),
    pytest.param(1, 4, 128, 8, 2, 128, torch.bfloat16, True, None, id="draft4-bf16"),
    pytest.param(1, 64, 128, 4, 2, 128, torch.float16, True, None, id="prefill-causal"),
    pytest.param(1, 64, 128, 4, 2, 128, torch.float16, False, None, id="prefill-full"),
    pytest.param(1, 32, 128, 4, 4, 64, torch.float16, True, 50.0, id="softcap"),
    pytest.param(1, 64, 4096, 4, 2, 64, torch.float16, True, None, id="decode-4k"),
    pytest.param(1, 128, 256, 4, 2, 128, torch.float16, True, None, id="prefill-2-blocks"),
    pytest.param(2, 192, 512, 8, 2, 64, torch.float16, True, None, id="prefill-3-blocks"),
    pytest.param(1, 128, 1024, 4, 2, 128, torch.bfloat16, False, None, id="prefill-long-2d"),
]


@pytest.mark.parametrize(("batch", "s_q", "s_kv", "heads", "heads_kv", "dim", "dtype", "is_causal", "softcap"), _CASES)
def test_gqa_dense_matches_reference(batch, s_q, s_kv, heads, heads_kv, dim, dtype, is_causal, softcap) -> None:
    q, k, v = _inputs(batch, s_q, s_kv, heads, heads_kv, dim, dtype)
    op = GQADenseFwdOp(is_causal=is_causal, softcap=softcap)
    out = op(q, k, v)
    torch.txda.synchronize()
    expected, _ = _reference(q, k, v, is_causal, softcap=softcap)
    tol = TOL[dtype]
    torch.testing.assert_close(out.float(), expected.float(), rtol=tol, atol=tol)


_VARLEN_CASES = [
    pytest.param(192, 256, 4, 2, 64, torch.float16, True, id="packed-causal-f16"),
    pytest.param(64, 1024, 8, 2, 128, torch.bfloat16, True, id="packed-long-bf16"),
    pytest.param(128, 128, 4, 4, 64, torch.float16, False, id="packed-full-f16"),
]


@pytest.mark.parametrize(("t_q", "t_kv", "heads", "heads_kv", "dim", "dtype", "is_causal"), _VARLEN_CASES)
def test_gqa_varlen_one_packed_segment(t_q, t_kv, heads, heads_kv, dim, dtype, is_causal) -> None:
    # One packed segment: cu_seqlens is [0, T], so the boundaries are the
    # tensor lengths and the kernel is the dense one over the packed layout.
    q = torch.randn(t_q, heads, dim, dtype=dtype, device="txda")
    k = torch.randn(t_kv, heads_kv, dim, dtype=dtype, device="txda")
    v = torch.randn_like(k)
    cu_q = torch.tensor([0, t_q], dtype=torch.int32, device="txda")
    cu_kv = torch.tensor([0, t_kv], dtype=torch.int32, device="txda")
    out = GQAVarlenFwdOp(is_causal=is_causal)(q, k, v, cu_q, cu_kv)
    torch.txda.synchronize()
    expected, _ = _reference(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal)
    tol = TOL[dtype]
    torch.testing.assert_close(out.float(), expected[0].float(), rtol=tol, atol=tol)


_MULTI_CASES = [
    pytest.param([64, 64], [64, 64], 4, 2, 64, torch.float16, True, id="two-equal-causal"),
    pytest.param([128, 64, 32], [128, 128, 96], 4, 2, 128, torch.float16, True, id="three-ragged-causal"),
    pytest.param([96, 160], [256, 256], 8, 2, 64, torch.bfloat16, False, id="two-unequal-full"),
]


@pytest.mark.parametrize(("q_lens", "kv_lens", "heads", "heads_kv", "dim", "dtype", "is_causal"), _MULTI_CASES)
def test_gqa_varlen_multiple_packed_segments(q_lens, kv_lens, heads, heads_kv, dim, dtype, is_causal) -> None:
    t_q, t_kv = sum(q_lens), sum(kv_lens)
    q = torch.randn(t_q, heads, dim, dtype=dtype, device="txda")
    k = torch.randn(t_kv, heads_kv, dim, dtype=dtype, device="txda")
    v = torch.randn_like(k)
    cu_q, cu_kv = [0], [0]
    for length in q_lens:
        cu_q.append(cu_q[-1] + length)
    for length in kv_lens:
        cu_kv.append(cu_kv[-1] + length)
    out = GQAVarlenFwdOp(is_causal=is_causal)(
        q,
        k,
        v,
        torch.tensor(cu_q, dtype=torch.int32, device="txda"),
        torch.tensor(cu_kv, dtype=torch.int32, device="txda"),
    )
    torch.txda.synchronize()
    tol = TOL[dtype]
    for segment, _lengths in enumerate(zip(q_lens, kv_lens, strict=True)):
        qs = q[cu_q[segment] : cu_q[segment + 1]].unsqueeze(0)
        ks = k[cu_kv[segment] : cu_kv[segment + 1]].unsqueeze(0)
        vs = v[cu_kv[segment] : cu_kv[segment + 1]].unsqueeze(0)
        expected, _ = _reference(qs, ks, vs, is_causal)
        got = out[cu_q[segment] : cu_q[segment + 1]].unsqueeze(0)
        torch.testing.assert_close(
            got.float(), expected.float(), rtol=tol, atol=tol, msg=lambda text, segment=segment: f"segment {segment}: {text}"
        )


_WINDOW_CASES = [
    pytest.param(1, 64, 128, 4, 2, 64, torch.float16, True, 16, -1, id="causal-window-left"),
    pytest.param(1, 64, 128, 4, 2, 128, torch.float16, True, 32, 8, id="causal-both-windows"),
    pytest.param(1, 32, 128, 4, 2, 64, torch.bfloat16, False, -1, 16, id="window-right-only"),
]


@pytest.mark.parametrize(
    ("batch", "s_q", "s_kv", "heads", "heads_kv", "dim", "dtype", "is_causal", "left", "right"),
    _WINDOW_CASES,
)
def test_gqa_dense_sliding_window(batch, s_q, s_kv, heads, heads_kv, dim, dtype, is_causal, left, right) -> None:
    q, k, v = _inputs(batch, s_q, s_kv, heads, heads_kv, dim, dtype)
    out = GQADenseFwdOp(is_causal=is_causal, window_size_left=left, window_size_right=right)(q, k, v)
    torch.txda.synchronize()
    expected, _ = _reference(q, k, v, is_causal, window_left=left, window_right=right)
    tol = TOL[dtype]
    torch.testing.assert_close(out.float(), expected.float(), rtol=tol, atol=tol)


def test_gqa_dense_sinks_add_an_extra_logit() -> None:
    # A sink is one extra logit per head: a large sink drains probability mass
    # from the real keys, and a -inf sink changes nothing.
    q, k, v = _inputs(1, 32, 128, 4, 2, 64, torch.float16)
    sinks = torch.tensor([4.0, 0.0, -4.0, -float("inf")], dtype=torch.float32, device="txda")
    out = GQADenseFwdOp(is_causal=True)(q, k, v, sinks=sinks)
    torch.txda.synchronize()
    expected, _ = _reference(q, k, v, True, sinks=sinks)
    torch.testing.assert_close(out.float(), expected.float(), rtol=2e-2, atol=2e-2)
    drained = GQADenseFwdOp(is_causal=True)(q, k, v).float()
    assert not torch.allclose(out[0, :, 0].float(), drained[0, :, 0]), "a large sink must change the result"


def test_gqa_dense_returns_lse() -> None:
    q, k, v = _inputs(1, 8, 128, 4, 2, 64, torch.float16)
    out, lse = GQADenseWithLSEFwdOp(is_causal=True)(q, k, v)
    torch.txda.synchronize()
    expected, scores = _reference(q, k, v, True)
    torch.testing.assert_close(out.float(), expected.float(), rtol=2e-2, atol=2e-2)
    reference_lse = torch.logsumexp(scores, dim=-1)  # [B, H, S_q]
    torch.testing.assert_close(lse, reference_lse, rtol=2e-2, atol=2e-2)


def test_gqa_dense_refuses_unbounded_kv_unroll() -> None:
    q, k, v = _inputs(1, 1, 512 * 64 + 64, 4, 2, 64, torch.float16)
    with pytest.raises(Exception, match="unrolls at most"):
        GQADenseFwdOp(is_causal=True)(q, k, v)


def _apply_rope(x, cos, sin, rotary_dim, layout):
    """Rotate BSHD *x* at positions 0..S-1 (the harness convention)."""

    out = x.clone()
    half = rotary_dim // 2
    front = x[..., :half].float()
    back = x[..., half:rotary_dim].float()
    c = cos[: x.shape[1]].unsqueeze(-2).float()
    s = sin[: x.shape[1]].unsqueeze(-2).float()
    if layout == "neox":
        out[..., :half] = (front * c - back * s).to(x.dtype)
        out[..., half:rotary_dim] = (back * c + front * s).to(x.dtype)
    else:
        even = x[..., 0:rotary_dim:2].float()
        odd = x[..., 1:rotary_dim:2].float()
        out[..., 0:rotary_dim:2] = (even * c - odd * s).to(x.dtype)
        out[..., 1:rotary_dim:2] = (odd * c + even * s).to(x.dtype)
    return out


_ROPE_CASES = [
    pytest.param(1, 32, 128, 4, 2, 64, 64, "neox", torch.float16, id="neox-full-head"),
    pytest.param(1, 32, 128, 4, 2, 128, 64, "neox", torch.float16, id="neox-half-head"),
    pytest.param(1, 32, 128, 4, 2, 128, 128, "interleaved", torch.bfloat16, id="interleaved-full"),
]


@pytest.mark.parametrize(("batch", "s_q", "s_kv", "heads", "heads_kv", "dim", "rotary_dim", "layout", "dtype"), _ROPE_CASES)
def test_gqa_dense_with_rope(batch, s_q, s_kv, heads, heads_kv, dim, rotary_dim, layout, dtype) -> None:
    # The tables are indexed by KV position, and query row i sits at
    # i + S_kv - S_q, so the rotation uses the trailing S_q positions.
    q, k, v = _inputs(batch, s_q, s_kv, heads, heads_kv, dim, dtype)
    cos = torch.randn(s_kv, rotary_dim // 2, dtype=dtype, device="txda")
    sin = torch.randn(s_kv, rotary_dim // 2, dtype=dtype, device="txda")
    out = GQADenseFwdOp(
        is_causal=True,
        pos_encoding_mode="rope",
        rotary_dim=rotary_dim,
        rope_layout=layout,
    )(q, k, v, rope_cos=cos, rope_sin=sin)
    torch.txda.synchronize()

    q_rot = _apply_rope(q, cos[s_kv - s_q :], sin[s_kv - s_q :], rotary_dim, layout)
    k_rot = _apply_rope(k, cos, sin, rotary_dim, layout)
    expected, _ = _reference(q_rot, k_rot, v, True)
    tol = TOL[dtype]
    torch.testing.assert_close(out.float(), expected.float(), rtol=tol, atol=tol)


def test_parallel_nest_inside_a_serial_loop() -> None:
    """A parallel nest may live inside a serial loop, writing one column per step.

    The serial loop is unrolled, so its variable is a compile-time value; the
    index folding has to see that, otherwise the store is rejected as not
    matching the parallel loop variables.
    """
    import tilelang
    import tilelang.language as T

    @T.prim_func
    def kernel(X: T.Tensor((4, 8), T.float32), O: T.Tensor((4, 3), T.float32)):
        with T.Kernel(1, threads=32):
            s = T.alloc_shared((4, 8), T.float32)
            o = T.alloc_shared((4, 3), T.float32)
            T.copy(X, s)
            for slot in T.serial(3):
                for i in T.Parallel(4):
                    o[i, slot] = s[i, slot]
            T.copy(o, O)

    compiled = tilelang.compile(kernel, execution_backend="txda")
    src = torch.randn(4, 8, device="txda")
    out = torch.full((4, 3), -1.0, device="txda")
    compiled(src, out)
    torch.txda.synchronize()
    assert torch.equal(out, src[:, :3]), out.tolist()


def test_parallel_store_into_a_wider_buffer() -> None:
    """A one-axis parallel loop may write a column of a wider global buffer.

    This used to be treated as a whole-buffer store, so only the first row was
    written; it now goes through the strided (affine) store path.
    """
    import tilelang
    import tilelang.language as T

    @T.prim_func
    def kernel(X: T.Tensor((4,), T.float32), O: T.Tensor((4, 2), T.float32)):
        with T.Kernel(1, threads=32):
            s = T.alloc_shared((4,), T.float32)
            T.copy(X, s)
            for i in T.Parallel(4):
                O[i, 1] = s[i]

    compiled = tilelang.compile(kernel, execution_backend="txda")
    src = torch.arange(4, dtype=torch.float32, device="txda")
    out = torch.full((4, 2), -1.0, device="txda")
    compiled(src, out)
    torch.txda.synchronize()
    expected = torch.full((4, 2), -1.0, device="txda")
    expected[:, 1] = src
    assert torch.equal(out, expected), out.tolist()


def test_gqa_dense_rope_only_rotates_the_first_channels() -> None:
    # rotary_dim < D leaves the tail channels untouched: rotating with an
    # identity table on the head must equal no rotation at all.
    q, k, v = _inputs(1, 32, 128, 4, 2, 128, torch.float16)
    ones = torch.ones(128, 32, dtype=torch.float16, device="txda")
    zeros = torch.zeros(128, 32, dtype=torch.float16, device="txda")
    rotated = GQADenseFwdOp(is_causal=True, pos_encoding_mode="rope", rotary_dim=64)(q, k, v, rope_cos=ones, rope_sin=zeros)
    plain = GQADenseFwdOp(is_causal=True)(q, k, v)
    torch.txda.synchronize()
    torch.testing.assert_close(rotated.float(), plain.float(), rtol=0, atol=0)
