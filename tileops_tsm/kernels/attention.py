"""Dense GQA attention for the tsm target (TileOPs' GQADense[WithLSE]FwdOp).

The kernel is a flash-attention sweep: one block covers ``BM`` query rows of
one (batch, head); the KV axis runs in a run-time loop, and each step keeps the
online-softmax state (running max ``m``, running sum ``l``, and the f32
accumulator) so the score tile never needs a full-row materialization.

Layout is BSHD. Query row ``i`` sits at KV position ``i + S_kv - S_q``; the
causal (or, with ``is_causal=False``, plain) mask is driven by a per-row "last
visible key" table, decremented by the KV block per iteration. That keeps the
lane-wise mask an elementwise comparison of the column loop variable against a
row broadcast, so the dynamic KV loop never needs to splat a scalar.

Served: f16/bf16 dense GQA with causal or full attention, optional softcap, and
the LSE variant. Paged / varlen / MLA / FP8 / RoPE / sinks / sliding window are
refused with the reason that blocks them.
"""

import math

import torch

import tilelang.language as T

from ..common import compile, require_float, tl_dtype
from ..device import device_guard
from ..errors import refuse

__all__ = ["BUILDERS"]

_NEG_INF = -3.4028234663852886e38
_BN = 64
_SUPPORTED_DIM = (64, 128, 256)
_MAX_KV_BLOCKS = 512


def _query_block(s_q: int) -> tuple[int, int]:
    """The query block and the padded query length.

    A power-of-two block in ``[4, 64]`` that divides ``S_q`` keeps every row
    useful; otherwise the query is padded (a decode step pads one row to four).
    """

    for block in (64, 32, 16, 8, 4):
        if s_q % block == 0:
            return block, s_q
    return 4, -(-s_q // 4) * 4


def _visible_bounds(
    s_q: int,
    s_kv: int,
    s_q_pad: int,
    is_causal: bool,
    window_left: int,
    window_right: int,
    device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per (KV block, padded query row): block-relative ``[first, last]`` bounds.

    Query row ``i`` sits at KV position ``i + S_kv - S_q``; ``-1`` means
    "unlimited" on either side, matching the manifest. Storing the bounds
    relative to each block's start keeps the lane comparison against the block
    column, so no loop-variable arithmetic is needed inside the tile code.
    """

    blocks = -(-s_kv // _BN)
    positions = torch.arange(s_q_pad, dtype=torch.float32) + (s_kv - s_q)
    last = torch.full_like(positions, float(s_kv - 1))
    first = torch.zeros_like(positions)
    if is_causal:
        last = torch.minimum(last, positions)
    if window_right >= 0:
        last = torch.minimum(last, positions + window_right)
    if window_left >= 0:
        first = torch.maximum(first, positions - window_left)
    if s_q_pad > s_q:
        # Padding rows (past S_q) must contribute nothing.
        last = torch.where(torch.arange(s_q_pad) < s_q, last, torch.full_like(last, -1.0))
    starts = (torch.arange(blocks, dtype=torch.float32) * _BN).unsqueeze(1)
    first = (first.unsqueeze(0) - starts).reshape(-1)
    last = (last.unsqueeze(0) - starts).reshape(-1)
    return first.to(device), last.to(device)


def _flat(tensor: torch.Tensor, rows: int, width: int, pad_rows: int) -> torch.Tensor:
    """``[B, S, ...]`` as ``[B * S_pad, width]``, zero-padding rows when needed."""

    batch, length = int(tensor.shape[0]), int(tensor.shape[1])
    view = tensor.reshape(batch * length, width)
    if pad_rows == length:
        return view
    pad = tensor.new_zeros((batch, pad_rows - length, *tensor.shape[2:]))
    return torch.cat((tensor, pad), dim=1).reshape(batch * pad_rows, width)


def _gqa_kernel(
    op: str,
    device,
    batch: int,
    s_q: int,
    s_kv: int,
    heads: int,
    heads_kv: int,
    dim: int,
    dtype: torch.dtype,
    is_causal: bool,
    sm_scale: float | None,
    softcap: float | None,
    returns_lse: bool,
    with_sinks: bool = False,
    rotary_dim: int = 0,
    rope_layout: str = "neox",
    rope_table_rows: int = 1,
):
    bm, s_q_pad = _query_block(s_q)
    group = heads // heads_kv
    s_kv_pad = -(-s_kv // _BN) * _BN
    dt = tl_dtype(dtype, op)
    scale = dim**-0.5 if sm_scale is None else float(sm_scale)
    cap = 0.0 if softcap is None else float(softcap)
    q_stride = heads * dim
    kv_stride = heads_kv * dim

    # A kernel that does not return LSE still declares the slot (one element)
    # rather than growing a second body; the caller passes a dummy.
    lse_len = batch * heads * s_q_pad if returns_lse else 1
    rotary_half = max(rotary_dim // 2, 1)
    # The tables are [rows, R/2]; the caller's shape decides the row count
    # (S_kv + padding), so the kernel declares exactly that.
    rope_rows = int(rope_table_rows) if rotary_dim else 1
    # Bounds tables hold one row per (KV block, query row).
    table_rows = -(-s_kv // _BN) * s_q_pad
    blocks_stride = s_q_pad

    @T.prim_func
    def kernel(
        Q: T.Tensor((batch * s_q_pad, q_stride), dt),
        K: T.Tensor((batch * s_kv_pad, kv_stride), dt),
        V: T.Tensor((batch * s_kv_pad, kv_stride), dt),
        LAST: T.Tensor((table_rows,), "float32"),
        FIRST: T.Tensor((table_rows,), "float32"),
        SINKS: T.Tensor((heads if with_sinks else 1,), "float32"),
        ROPE_COS: T.Tensor((rope_rows, rotary_half), dt),
        ROPE_SIN: T.Tensor((rope_rows, rotary_half), dt),
        O: T.Tensor((batch * s_q_pad, q_stride), dt),
        LSE: T.Tensor((lse_len,), "float32"),
    ):
        with T.Kernel(s_q_pad // bm, batch * heads, threads=32) as (bx, by):
            b = by // heads
            h = by % heads
            hkv = h // group
            q = T.alloc_shared((bm, dim), dt)
            k = T.alloc_shared((_BN, dim), dt)
            v = T.alloc_shared((_BN, dim), dt)
            s = T.alloc_shared((bm, _BN), "float32")
            p = T.alloc_shared((bm, _BN), dt)
            acc = T.alloc_shared((bm, dim), "float32")
            out = T.alloc_shared((bm, dim), dt)
            row = T.alloc_shared((bm,), "float32")
            last = T.alloc_shared((bm,), "float32")
            last2 = T.alloc_shared((bm,), "float32")
            first = T.alloc_shared((bm,), "float32")
            first2 = T.alloc_shared((bm,), "float32")
            in_range = T.alloc_shared((bm, _BN), "float32")
            sink = T.alloc_shared((1,), "float32")
            q_pos_base = s_kv - s_q
            if rotary_dim:
                rcos = T.alloc_shared((bm, rotary_half), dt)
                rsin = T.alloc_shared((bm, rotary_half), dt)
                kcos = T.alloc_shared((_BN, rotary_half), dt)
                ksin = T.alloc_shared((_BN, rotary_half), dt)
                qturn = T.alloc_shared((bm, dim), dt)
                kturn = T.alloc_shared((_BN, dim), dt)
            T.copy(SINKS[h : h + 1], sink)
            m = T.alloc_shared((bm,), "float32")
            l = T.alloc_shared((bm,), "float32")
            rowmax = T.alloc_shared((bm,), "float32")
            rowsum = T.alloc_shared((bm,), "float32")

            T.copy(Q[b * s_q_pad + bx * bm, h * dim], q)
            if rotary_dim:
                # Query row i sits at KV position i + S_kv - S_q, so its
                # rotation table row is that position.
                T.copy(q, qturn)
                T.copy(ROPE_COS[q_pos_base + bx * bm, 0], rcos)
                T.copy(ROPE_SIN[q_pos_base + bx * bm, 0], rsin)
                if rope_layout == "neox":
                    for ri, rj in T.Parallel(bm, rotary_dim // 2):
                        qturn[ri, rj] = T.cast(
                            T.cast(q[ri, rj], "float32") * T.cast(rcos[ri, rj], "float32")
                            - T.cast(q[ri, rj + rotary_dim // 2], "float32") * T.cast(rsin[ri, rj], "float32"),
                            dt,
                        )
                    for ri, rj in T.Parallel(bm, rotary_dim // 2):
                        qturn[ri, rj + rotary_dim // 2] = T.cast(
                            T.cast(q[ri, rj + rotary_dim // 2], "float32") * T.cast(rcos[ri, rj], "float32")
                            + T.cast(q[ri, rj], "float32") * T.cast(rsin[ri, rj], "float32"),
                            dt,
                        )
                else:
                    for ri, rj in T.Parallel(bm, rotary_dim // 2):
                        qturn[ri, 2 * rj] = T.cast(
                            T.cast(q[ri, 2 * rj], "float32") * T.cast(rcos[ri, rj], "float32")
                            - T.cast(q[ri, 2 * rj + 1], "float32") * T.cast(rsin[ri, rj], "float32"),
                            dt,
                        )
                    for ri, rj in T.Parallel(bm, rotary_dim // 2):
                        qturn[ri, 2 * rj + 1] = T.cast(
                            T.cast(q[ri, 2 * rj + 1], "float32") * T.cast(rcos[ri, rj], "float32")
                            + T.cast(q[ri, 2 * rj], "float32") * T.cast(rsin[ri, rj], "float32"),
                            dt,
                        )
                T.copy(qturn, q)

            # A sink is one extra logit per head, added before the softmax
            # normalization; seeding the row max with it is what the
            # reference's concatenated column does.
            if with_sinks:
                for i in T.Parallel(bm):
                    m[i] = sink[0]
            else:
                T.fill(m, _NEG_INF)
            T.fill(l, 0.0)

            if is_causal:
                kv_end = T.min(bx * bm + bm + (s_kv - s_q), s_kv)
            else:
                kv_end = s_kv
            kv_blocks = T.ceildiv(kv_end, _BN)

            # Pass 1: the row max over every visible key. Keeping the max out
            # of the accumulation pass means the exp below always uses the
            # final value, so no loop-carried rescale of `acc` or `l` is
            # needed and the loop body reads no scalar the engines rewrite.
            for kb1 in T.serial(kv_blocks):
                # Bounds are stored per KV block, relative to its start, so the
                # lane compare needs no loop-variable arithmetic.
                T.copy(LAST[(kb1 * blocks_stride) + bx * bm], last)
                T.copy(FIRST[(kb1 * blocks_stride) + bx * bm], first)
                T.copy(K[b * s_kv_pad + kb1 * _BN, hkv * dim], k)
                if rotary_dim:
                    T.copy(k, kturn)
                    T.copy(ROPE_COS[kb1 * _BN, 0], kcos)
                    T.copy(ROPE_SIN[kb1 * _BN, 0], ksin)
                    if rope_layout == "neox":
                        for ri, rj in T.Parallel(_BN, rotary_dim // 2):
                            kturn[ri, rj] = T.cast(
                                T.cast(k[ri, rj], "float32") * T.cast(kcos[ri, rj], "float32")
                                - T.cast(k[ri, rj + rotary_dim // 2], "float32") * T.cast(ksin[ri, rj], "float32"),
                                dt,
                            )
                        for ri, rj in T.Parallel(_BN, rotary_dim // 2):
                            kturn[ri, rj + rotary_dim // 2] = T.cast(
                                T.cast(k[ri, rj + rotary_dim // 2], "float32") * T.cast(kcos[ri, rj], "float32")
                                + T.cast(k[ri, rj], "float32") * T.cast(ksin[ri, rj], "float32"),
                                dt,
                            )
                    else:
                        for ri, rj in T.Parallel(_BN, rotary_dim // 2):
                            kturn[ri, 2 * rj] = T.cast(
                                T.cast(k[ri, 2 * rj], "float32") * T.cast(kcos[ri, rj], "float32")
                                - T.cast(k[ri, 2 * rj + 1], "float32") * T.cast(ksin[ri, rj], "float32"),
                                dt,
                            )
                        for ri, rj in T.Parallel(_BN, rotary_dim // 2):
                            kturn[ri, 2 * rj + 1] = T.cast(
                                T.cast(k[ri, 2 * rj + 1], "float32") * T.cast(kcos[ri, rj], "float32")
                                + T.cast(k[ri, 2 * rj], "float32") * T.cast(ksin[ri, rj], "float32"),
                                dt,
                            )
                    T.copy(kturn, k)
                T.gemm(q, k, s, transpose_B=True, clear_accum=True)
                for i, j in T.Parallel(bm, _BN):
                    s[i, j] = s[i, j] * scale
                if softcap is not None and softcap > 0:
                    for i, j in T.Parallel(bm, _BN):
                        s[i, j] = cap * T.tanh(s[i, j] / cap)
                for i, j in T.Parallel(bm, _BN):
                    in_range[i, j] = T.if_then_else(T.cast(j, "float32") <= last[i], 1.0, 0.0)
                for i, j in T.Parallel(bm, _BN):
                    in_range[i, j] = in_range[i, j] * T.if_then_else(T.cast(j, "float32") >= first[i], 1.0, 0.0)
                for i, j in T.Parallel(bm, _BN):
                    s[i, j] = T.if_then_else(in_range[i, j] != 0.0, s[i, j], _NEG_INF)
                T.reduce(s, rowmax, "max", dim=1, clear=True)
                for i in T.Parallel(bm):
                    m[i] = T.max(m[i], rowmax[i])

            # Pass 2: with the max fixed, sum the probabilities and accumulate
            # P * V into the f32 output.
            if with_sinks:
                # l already carries the sink's exp(sink - m) from the seeding
                # step only if the sink stayed the max; recompute it exactly.
                for i in T.Parallel(bm):
                    l[i] = T.exp(sink[0] - m[i])
            else:
                T.fill(l, 0.0)
            T.clear(acc)
            for kb2 in T.serial(kv_blocks):
                T.copy(LAST[(kb2 * blocks_stride) + bx * bm], last2)
                T.copy(FIRST[(kb2 * blocks_stride) + bx * bm], first2)
                T.copy(K[b * s_kv_pad + kb2 * _BN, hkv * dim], k)
                T.copy(V[b * s_kv_pad + kb2 * _BN, hkv * dim], v)
                if rotary_dim:
                    T.copy(k, kturn)
                    T.copy(ROPE_COS[kb2 * _BN, 0], kcos)
                    T.copy(ROPE_SIN[kb2 * _BN, 0], ksin)
                    if rope_layout == "neox":
                        for ri, rj in T.Parallel(_BN, rotary_dim // 2):
                            kturn[ri, rj] = T.cast(
                                T.cast(k[ri, rj], "float32") * T.cast(kcos[ri, rj], "float32")
                                - T.cast(k[ri, rj + rotary_dim // 2], "float32") * T.cast(ksin[ri, rj], "float32"),
                                dt,
                            )
                        for ri, rj in T.Parallel(_BN, rotary_dim // 2):
                            kturn[ri, rj + rotary_dim // 2] = T.cast(
                                T.cast(k[ri, rj + rotary_dim // 2], "float32") * T.cast(kcos[ri, rj], "float32")
                                + T.cast(k[ri, rj], "float32") * T.cast(ksin[ri, rj], "float32"),
                                dt,
                            )
                    else:
                        for ri, rj in T.Parallel(_BN, rotary_dim // 2):
                            kturn[ri, 2 * rj] = T.cast(
                                T.cast(k[ri, 2 * rj], "float32") * T.cast(kcos[ri, rj], "float32")
                                - T.cast(k[ri, 2 * rj + 1], "float32") * T.cast(ksin[ri, rj], "float32"),
                                dt,
                            )
                        for ri, rj in T.Parallel(_BN, rotary_dim // 2):
                            kturn[ri, 2 * rj + 1] = T.cast(
                                T.cast(k[ri, 2 * rj + 1], "float32") * T.cast(kcos[ri, rj], "float32")
                                + T.cast(k[ri, 2 * rj], "float32") * T.cast(ksin[ri, rj], "float32"),
                                dt,
                            )
                    T.copy(kturn, k)
                T.gemm(q, k, s, transpose_B=True, clear_accum=True)
                for i, j in T.Parallel(bm, _BN):
                    s[i, j] = s[i, j] * scale
                if softcap is not None and softcap > 0:
                    for i, j in T.Parallel(bm, _BN):
                        s[i, j] = cap * T.tanh(s[i, j] / cap)
                for i, j in T.Parallel(bm, _BN):
                    in_range[i, j] = T.if_then_else(T.cast(j, "float32") <= last2[i], 1.0, 0.0)
                for i, j in T.Parallel(bm, _BN):
                    in_range[i, j] = in_range[i, j] * T.if_then_else(T.cast(j, "float32") >= first2[i], 1.0, 0.0)
                for i, j in T.Parallel(bm, _BN):
                    s[i, j] = T.if_then_else(in_range[i, j] != 0.0, s[i, j], _NEG_INF)
                for i, j in T.Parallel(bm, _BN):
                    s[i, j] = T.exp(s[i, j] - m[i])
                T.reduce(s, rowsum, "sum", dim=1, clear=True)
                for i in T.Parallel(bm):
                    l[i] = l[i] + rowsum[i]
                for i, j in T.Parallel(bm, _BN):
                    p[i, j] = T.cast(s[i, j], dt)
                T.gemm(p, v, acc)

            for i, d in T.Parallel(bm, dim):
                out[i, d] = T.cast(acc[i, d] / l[i], dt)
            T.copy(out, O[b * s_q_pad + bx * bm, h * dim])
            if returns_lse:
                for i in T.Parallel(bm):
                    row[i] = m[i] + T.log(l[i])
                T.copy(row, LSE[(b * heads + h) * s_q_pad + bx * bm])

    return compile(kernel, device)


def _reject_optional_inputs(op: str, optional) -> None:
    names = ("q_scale", "k_scale", "v_scale", "rope_cos", "rope_sin", "sinks")
    served = {"sinks", "rope_cos", "rope_sin"}
    for name, value in zip(names, optional, strict=False):
        if value is not None and name not in served:
            code = {"sinks": "param.sinks", "rope_cos": "param.rope", "rope_sin": "param.rope"}.get(name, "param.fp8")
            raise refuse(op, code, f"{name} is not served yet by the tsm attention kernel")


def _check_dtypes(op: str, q, k, v) -> None:
    require_float(q.dtype, op)
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise refuse(op, "dtype.mixed", "q, k and v must share one dtype")


def _attention_params(op: str, params: dict, optional, dtype):
    """The shared parameter refusals.

    Returns ``(is_causal, softcap, sm_scale, window_left, window_right,
    rotary_dim, rope_layout)``.
    """

    left = params.get("window_size_left")
    right = params.get("window_size_right")
    left = -1 if left is None else int(left)
    right = -1 if right is None else int(right)
    if left < -1 or right < -1:
        raise refuse(op, "param.window", "window bounds must be >= -1")
    mode = params.get("pos_encoding_mode", "none") or "none"
    if mode not in ("none", "rope"):
        raise refuse(op, "param.rope", f"unsupported pos_encoding_mode {mode!r}")
    rotary_dim = params.get("rotary_dim")
    if mode == "none" and rotary_dim is not None:
        raise refuse(op, "param.rope", "rotary_dim needs pos_encoding_mode='rope'")
    if mode == "rope":
        _reject_optional_inputs(op, optional[:4])
        if optional[3] is None or optional[4] is None:
            raise refuse(op, "param.rope", "rope needs both rope_cos and rope_sin")
        if rotary_dim is None:
            rotary_dim = -1  # the whole head width, resolved by the caller
        layout = params.get("rope_layout", "neox") or "neox"
        if layout not in ("neox", "interleaved"):
            raise refuse(op, "param.rope_layout", f"unsupported rope_layout {layout!r}")
        rope_layout = layout
    else:
        _reject_optional_inputs(op, optional)
        rope_layout = "neox"
    # The op spells "no cap" as None in the manifest and as 0.0 on the
    # instance; both mean the same thing.
    raw_cap = params.get("softcap")
    if raw_cap is not None and raw_cap < 0:
        raise refuse(op, "param.softcap", "softcap must be non-negative")
    sm_scale = params.get("sm_scale")
    if sm_scale is not None and not 0 < sm_scale < math.inf:
        raise refuse(op, "param.sm_scale", "sm_scale must be positive and finite")
    return (
        bool(params.get("is_causal", False)),
        (raw_cap if raw_cap and raw_cap > 0 else None),
        sm_scale,
        left,
        right,
        rotary_dim,
        rope_layout,
    )


def _gqa_builder(returns_lse: bool):
    op = "GQADenseWithLSEFwdOp" if returns_lse else "GQADenseFwdOp"

    def build(*specs, **params):
        q, k, v = specs[0], specs[1], specs[2]
        _check_dtypes(op, q, k, v)
        is_causal, softcap, sm_scale, left, right, rotary_dim, rope_layout = _attention_params(op, params, specs[3:], q.dtype)
        if len(q.shape) != 4 or len(k.shape) != 4 or len(v.shape) != 4:
            raise refuse(op, "shape.rank", "q/k/v must be BSHD tensors")
        batch, s_q, heads, dim = (int(value) for value in q.shape)
        batch_k, s_kv, heads_kv, dim_k = (int(value) for value in k.shape)
        _, s_kv_v, heads_kv_v, dim_v = (int(value) for value in v.shape)
        if (batch_k, s_kv_v, heads_kv_v, dim_v) != (batch, s_kv, heads_kv, dim_k):
            raise refuse(op, "shape.kv", "k and v must share a BSHD shape")
        if dim_k != dim or heads % heads_kv != 0:
            raise refuse(op, "shape.heads", "k/v must match D and divide H")
        if dim not in _SUPPORTED_DIM:
            raise refuse(op, "shape.dim", f"the dense kernel serves D in {_SUPPORTED_DIM}, got {dim}")
        if is_causal and s_q > s_kv:
            raise refuse(op, "shape.causal", "causal attention needs S_q <= S_kv")
        device = q.device
        bm, s_q_pad = _query_block(s_q)
        # A single-query-block kernel has a constant loop bound, so the emitter
        # unrolls it; a longer KV needs the run-time loop, which only a
        # multi-block grid gets. Bound the unroll, and let the dynamic path
        # serve any length.
        if s_q_pad // bm == 1 and -(-s_kv // _BN) > _MAX_KV_BLOCKS:
            raise refuse(
                op,
                "shape.kv_blocks",
                f"a single-query-block kernel unrolls at most {_MAX_KV_BLOCKS} KV blocks; S_kv={s_kv} needs {-(-s_kv // _BN)}",
            )
        s_kv_pad = -(-s_kv // _BN) * _BN
        first, last = _visible_bounds(s_q, s_kv, s_q_pad, is_causal, left, right, device)
        rope_dim = 0 if rotary_dim is None else (dim if rotary_dim == -1 else int(rotary_dim))
        if rope_dim and (rope_dim < 2 or rope_dim % 2 or rope_dim > dim):
            raise refuse(op, "param.rotary_dim", f"rotary_dim must be even and <= D, got {rope_dim}")
        # The rope tables are kernel parameters sized by their own shapes.
        rope_cos_spec = specs[6] if rotary_dim is not None else None
        dummy = torch.empty((1,), dtype=torch.float32, device=device)
        dummy2 = torch.empty((1, 1), dtype=q.dtype, device=device)
        sunk = specs[8] if len(specs) > 8 else None
        # The kernel takes one float32 sink per head; the call fills it from the
        # caller's tensor.
        sink_heads = int(sunk.shape[0]) if sunk is not None else 1
        sink_table = torch.empty((sink_heads,), dtype=torch.float32, device=device)
        kernel = _gqa_kernel(
            op,
            device,
            batch,
            s_q,
            s_kv,
            heads,
            heads_kv,
            dim,
            q.dtype,
            is_causal,
            sm_scale,
            softcap,
            returns_lse,
            with_sinks=sunk is not None,
            rotary_dim=rope_dim if rope_dim and rope_cos_spec is not None else 0,
            rope_layout=rope_layout,
            rope_table_rows=int(rope_cos_spec.shape[0]) if rope_cos_spec is not None else 1,
        )
        width_q = heads * dim
        width_kv = heads_kv * dim

        class _Callable:
            def __call__(self, *args, **writes):
                del writes
                q, k, v = args[0], args[1], args[2]
                qf = _flat(q, batch, width_q, s_q_pad)
                kf = _flat(k, batch, width_kv, s_kv_pad)
                vf = _flat(v, batch, width_kv, s_kv_pad)
                out = torch.empty((batch * s_q_pad, width_q), dtype=q.dtype, device=device)
                lse = torch.empty((batch * heads * s_q_pad,), dtype=torch.float32, device=device) if returns_lse else None
                if sunk is not None and len(args) > 8 and args[8] is not None:
                    sink_table.copy_(args[8].to(torch.float32))
                with device_guard(device):
                    rcos = args[6] if rope_cos_spec is not None else dummy2
                    rsin = args[7] if rope_cos_spec is not None else dummy2
                    kernel(
                        qf,
                        kf,
                        vf,
                        last,
                        first,
                        sink_table,
                        rcos.reshape(-1, max(rope_dim // 2, 1)).contiguous() if rope_cos_spec is not None else rcos,
                        rsin.reshape(-1, max(rope_dim // 2, 1)).contiguous() if rope_cos_spec is not None else rsin,
                        out,
                        lse if lse is not None else dummy,
                    )
                o = out.view(batch, s_q_pad, heads, dim)[:, :s_q].contiguous()
                o = o.view(batch, s_q, heads, dim)
                if returns_lse:
                    merged = lse.view(batch, heads, s_q_pad)[:, :, :s_q].contiguous()
                    return o, merged
                return o

        return _Callable()

    return build


def _varlen_builder(*specs, **params):
    """Packed varlen GQA: one block per query tile of each packed segment.

    The segment boundaries are read on the host into per-row bounds: every
    query row gets the key interval at that iteration's column offset, and the
    mask is a lane-wise compare against two broadcast row vectors. So a
    multi-segment call needs no run-time scalar inside the lane expression.

    Segments are packed into one dense call by padding each one out to its own
    block grid; the padding rows are masked out and never written back.
    """

    op = "GQAVarlenFwdOp"
    q, k, v = specs[0], specs[1], specs[2]
    cu_q, cu_kv = specs[3], specs[4]
    _check_dtypes(op, q, k, v)
    is_causal, softcap, sm_scale, left, right, rotary_dim, rope_layout = _attention_params(op, params, specs[5:], q.dtype)
    if len(q.shape) != 3 or len(k.shape) != 3 or len(v.shape) != 3:
        raise refuse(op, "shape.rank", "packed q/k/v must be [T, H, D] tensors")
    t_q, heads, dim = (int(value) for value in q.shape)
    t_kv, heads_kv, dim_k = (int(value) for value in k.shape)
    t_kv_v, heads_kv_v, dim_v = (int(value) for value in v.shape)
    if (t_kv_v, heads_kv_v, dim_v) != (t_kv, heads_kv, dim_k):
        raise refuse(op, "shape.kv", "k and v must share a packed shape")
    if dim_k != dim or heads % heads_kv != 0:
        raise refuse(op, "shape.heads", "k/v must match D and divide H")
    if dim not in _SUPPORTED_DIM:
        raise refuse(op, "shape.dim", f"the varlen kernel serves D in {_SUPPORTED_DIM}, got {dim}")
    if (
        cu_q.dtype != torch.int32
        or cu_kv.dtype != torch.int32
        or len(cu_q.shape) != 1
        or len(cu_kv.shape) != 1
        or tuple(cu_q.shape) != tuple(cu_kv.shape)
    ):
        raise refuse(op, "shape.cu_seqlens", "cu_seqlens_q/kv must be int32 [B + 1] vectors")
    device = q.device
    width_q = heads * dim
    width_kv = heads_kv * dim
    sunk = specs[10] if len(specs) > 10 else None
    sink_table = torch.empty((int(sunk.shape[0]) if sunk is not None else 1,), dtype=torch.float32, device=device)

    dummy_rope = torch.empty((1, 1), dtype=q.dtype, device=q.device)

    class _Callable:
        def __call__(self, *args, **writes):
            del writes
            q, k, v = args[0], args[1], args[2]
            cu_q, cu_kv = args[3].tolist(), args[4].tolist()
            segments = len(cu_q) - 1
            tiles = []
            for segment in range(segments):
                q_lo, q_hi = int(cu_q[segment]), int(cu_q[segment + 1])
                kv_lo, kv_hi = int(cu_kv[segment]), int(cu_kv[segment + 1])
                length_q = q_hi - q_lo
                if length_q <= 0 or kv_hi - kv_lo <= 0:
                    continue
                if is_causal and length_q > kv_hi - kv_lo:
                    raise refuse(op, "shape.causal", "causal attention needs each segment's query length <= its KV length")
                bm, s_q_pad = _query_block(length_q)
                if s_q_pad // bm == 1 and -(-(kv_hi - kv_lo) // _BN) > _MAX_KV_BLOCKS:
                    raise refuse(
                        op,
                        "shape.kv_blocks",
                        f"a single-query-block kernel unrolls at most {_MAX_KV_BLOCKS} KV blocks; "
                        f"segment {segment} needs {-(-(kv_hi - kv_lo) // _BN)}",
                    )
                tiles.append(
                    {
                        "q_lo": q_lo,
                        "q_hi": q_hi,
                        "kv_lo": kv_lo,
                        "kv_hi": kv_hi,
                        "length_q": length_q,
                        "length_kv": kv_hi - kv_lo,
                        "s_q_pad": s_q_pad,
                        "s_kv_pad": -(-(kv_hi - kv_lo) // _BN) * _BN,
                    }
                )
            if not tiles:
                raise refuse(op, "shape.empty", "every packed segment is empty")

            # One dense call over the packed data: each segment's rows are
            # contiguous in [T, ...], so segment s starts at its own offset.
            out = torch.empty((t_q, width_q), dtype=q.dtype, device=device)
            for tile in tiles:
                bm, s_q_pad = _query_block(tile["length_q"])
                first, last = _visible_bounds(tile["length_q"], tile["length_kv"], s_q_pad, is_causal, left, right, device)
                kernel = _gqa_kernel(
                    op,
                    device,
                    1,
                    tile["length_q"],
                    tile["length_kv"],
                    heads,
                    heads_kv,
                    dim,
                    q.dtype,
                    is_causal,
                    sm_scale,
                    softcap,
                    False,
                    with_sinks=sunk is not None,
                )
                qf = q[tile["q_lo"] : tile["q_hi"]].reshape(1, tile["length_q"], heads, dim)
                kf = k[tile["kv_lo"] : tile["kv_hi"]].reshape(1, tile["length_kv"], heads_kv, dim)
                vf = v[tile["kv_lo"] : tile["kv_hi"]].reshape(1, tile["length_kv"], heads_kv, dim)
                qf = _flat(qf, 1, width_q, s_q_pad)
                kf = _flat(kf, 1, width_kv, tile["s_kv_pad"])
                vf = _flat(vf, 1, width_kv, tile["s_kv_pad"])
                piece = torch.empty((s_q_pad, width_q), dtype=q.dtype, device=device)
                dummy = torch.empty((1,), dtype=torch.float32, device=device)
                with device_guard(device):
                    # varlen has no rope: pass a dummy table in the slot.
                    kernel(qf, kf, vf, last, first, sink_table, dummy_rope, dummy_rope, piece, dummy)
                out[tile["q_lo"] : tile["q_hi"]] = piece[: tile["length_q"]]
            return out.view(t_q, heads, dim)

    return _Callable()


BUILDERS = {
    "GQADenseFwdOp": _gqa_builder(returns_lse=False),
    "GQADenseWithLSEFwdOp": _gqa_builder(returns_lse=True),
    "GQAVarlenFwdOp": _varlen_builder,
}
