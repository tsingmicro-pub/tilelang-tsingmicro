"""Mixture-of-Experts routing: scoring plus top-k selection in one tile pass.

The router logits of ``rows`` tokens are staged to SPM, scored in f32 (softmax or
sigmoid), and each token's ``top_k`` experts are selected with ``top_k`` scans. A
scan takes the row maximum, marks the lanes equal to it, keeps the first such lane
(its inclusive cumsum is one), sums the marked unbiased scores for the weight and
the marked lane indices for the id, writes one output column, then masks the chosen
lane to ``-inf`` so the next scan sees the next best. Ties therefore break towards
the lower expert index.

The selection score carries the correction bias when one is passed; the written
weight is always the unbiased score. ``renormalize`` divides the selected weights by
their own sum and ``routed_scaling_factor`` multiplies them, both inside the kernel.

Group-limited routing (``num_expert_group > 1``) scores each group of consecutive
experts first -- the sum of its two best biased scores when a bias is passed, its
best score otherwise -- then keeps the ``topk_group`` best groups (ties to the lower
group) and masks every expert outside them before the expert scans.
"""

import dataclasses

import torch

import tilelang.language as T

from ..common import compile, require_float
from ..device import device_guard, facts_of
from ..errors import refuse

__all__ = ["BUILDERS"]

_NEG_INF = -3.4028234663852886e38
# The engine reduce reads its channel extent as an unsigned 16-bit field.
_MAX_REDUCE_EXTENT = 65535
# f32 tile buffers live at once: scores, biased scores, equality mask, cumsum,
# first-hit mask, a weight scratch, an index scratch, the group keep mask, plus
# the reduce shadows. Counted generously so the plan never oversubscribes SPM.
_TILE_BUFFERS = 12


@dataclasses.dataclass(frozen=True)
class Plan:
    rows_per_block: int
    work_rows: int
    blocks: int


def _plan(op: str, rows: int, experts: int, budget: int) -> Plan:
    """Largest row block that holds a whole expert row in SPM, padding rows up.

    Every scan reads a whole row, so the inner extent is the expert count itself;
    only the row block is free. Rows are padded to a block multiple rather than
    refused, which keeps a single-token or prime-token call servable.
    """

    if experts < 2:
        raise refuse(op, "shape.experts", f"a row of {experts} expert(s) cannot be reduced or scanned")
    if experts > _MAX_REDUCE_EXTENT:
        raise refuse(op, "shape.experts", f"{experts} experts exceed the {_MAX_REDUCE_EXTENT}-wide reduce engine")
    for rpb in range(min(64, max(rows, 2)), 1, -1):
        if rpb * experts * 4 * _TILE_BUFFERS <= budget:
            work_rows = -(-rows // rpb) * rpb
            return Plan(rows_per_block=rpb, work_rows=work_rows, blocks=work_rows // rpb)
    raise refuse(
        op,
        "shape.spm",
        f"a {experts}-wide expert row does not fit the per-block SPM budget",
    )


def _check_dtypes(op: str, gating, bias, experts: int) -> None:
    require_float(gating.dtype, op)
    if bias is None:
        return
    if bias.dtype != torch.float32:
        raise refuse(op, "dtype.bias", f"correction_bias must be float32; got {bias.dtype}")
    if tuple(int(value) for value in bias.shape) != (experts,):
        raise refuse(op, "shape.bias", f"correction_bias must have shape ({experts},); got {tuple(bias.shape)}")


def _params(op: str, experts: int, with_bias: bool, params) -> tuple[int, str, bool, float, int, int]:
    top_k = int(params.get("top_k", 0))
    scoring = params.get("scoring_func", "softmax")
    renormalize = bool(params.get("renormalize", False))
    groups = int(params.get("num_expert_group", 1))
    topk_group = int(params.get("topk_group", 1))
    scale = float(params.get("routed_scaling_factor", 1.0) or 1.0)
    if scoring not in ("softmax", "sigmoid"):
        raise refuse(op, "param.scoring", f"scoring_func must be softmax or sigmoid; got {scoring!r}")
    if top_k < 1 or top_k > experts:
        raise refuse(op, "param.top_k", f"top_k={top_k} must lie in [1, {experts}]")
    if groups < 1 or experts % groups:
        raise refuse(
            op,
            "param.num_expert_group",
            f"num_expert_group={groups} must be at least 1 and divide {experts} experts",
        )
    group_size = experts // groups
    if not 1 <= topk_group <= groups:
        raise refuse(op, "param.topk_group", f"topk_group={topk_group} must lie in [1, {groups}]")
    if top_k > topk_group * group_size:
        raise refuse(
            op,
            "param.topk_group",
            f"top_k={top_k} needs more experts than the {topk_group} kept groups of {group_size} hold",
        )
    if with_bias and groups > 1 and group_size < 2:
        # The biased group score sums two experts.
        raise refuse(op, "param.group_size", "a biased group score needs at least two experts per group")
    return top_k, scoring, renormalize, scale, groups, topk_group


def _kernel(
    plan: Plan,
    experts: int,
    top_k: int,
    scoring: str,
    with_bias: bool,
    renormalize: bool,
    scale: float,
    groups: int,
    topk_group: int,
):
    rpb, work_rows, blocks = plan.rows_per_block, plan.work_rows, plan.blocks
    tensor = (work_rows, experts)
    scaled = scale != 1.0

    @T.prim_func
    def kernel(
        G: T.Tensor(tensor, "float32"),
        BIAS: T.Tensor((experts,), "float32"),
        W: T.Tensor((work_rows, top_k), "float32"),
        I: T.Tensor((work_rows, top_k), "int32"),
    ):
        with T.Kernel(blocks, threads=32) as b:
            sel = T.alloc_shared((rpb, experts), "float32")
            eq = T.alloc_shared((rpb, experts), "float32")
            cov = T.alloc_shared((rpb, experts), "float32")
            first = T.alloc_shared((rpb, experts), "float32")
            scratch = T.alloc_shared((rpb, experts), "float32")
            weighted = T.alloc_shared((rpb, experts), "float32")
            mx = T.alloc_shared((rpb,), "float32")
            idxc = T.alloc_shared((rpb,), "float32")
            val = T.alloc_shared((rpb,), "float32")
            wt = T.alloc_shared((rpb, top_k), "float32")
            it = T.alloc_shared((rpb, top_k), "int32")
            T.copy(G[b * rpb, 0], sel)

            if scoring == "softmax":
                T.reduce(sel, mx, "max", dim=1, clear=True)
                for i, j in T.Parallel(rpb, experts):
                    scratch[i, j] = T.exp(sel[i, j] - mx[i])
                T.reduce(scratch, val, "sum", dim=1, clear=True)
                for i, j in T.Parallel(rpb, experts):
                    sel[i, j] = scratch[i, j] * (1.0 / val[i])
            else:
                for i, j in T.Parallel(rpb, experts):
                    sel[i, j] = 1.0 / (1.0 + T.exp(-sel[i, j]))

            if with_bias:
                # The biased score drives selection only; sel keeps the written weight.
                for i, j in T.Parallel(rpb, experts):
                    scratch[i, j] = sel[i, j] + BIAS[j]

            if groups > 1 and topk_group < groups:
                # Group-limited routing, as vLLM's grouped_topk: score the groups of
                # consecutive experts, keep the topk_group best (ties to the lower
                # group), and select the experts only inside them.
                group_size = experts // groups
                gs = T.alloc_shared((rpb, groups), "float32")
                gwork = T.alloc_shared((rpb, groups), "float32")
                gblock = T.alloc_shared((rpb, group_size), "float32")
                gfixed = T.alloc_shared((rpb, group_size), "float32")
                geq = T.alloc_shared((rpb, group_size), "float32")
                gcov = T.alloc_shared((rpb, group_size), "float32")
                gfirst = T.alloc_shared((rpb, group_size), "float32")
                kept = T.alloc_shared((rpb, groups), "float32")
                keepeq = T.alloc_shared((rpb, groups), "float32")
                keepcov = T.alloc_shared((rpb, groups), "float32")
                keepfirst = T.alloc_shared((rpb, groups), "float32")
                keep = T.alloc_shared((rpb, experts), "float32")
                gm = T.alloc_shared((rpb,), "float32")
                gm2 = T.alloc_shared((rpb,), "float32")
                T.fill(kept, 0.0)
                for g in T.serial(groups):
                    # One group's consecutive experts as a [rows, group_size] tile.
                    if with_bias:
                        for i, s in T.Parallel(rpb, group_size):
                            gblock[i, s] = scratch[i, g * group_size + s]
                    else:
                        for i, s in T.Parallel(rpb, group_size):
                            gblock[i, s] = sel[i, g * group_size + s]
                    T.reduce(gblock, gm, "max", dim=1, clear=True)
                    if with_bias:
                        # The group score sums its two best biased scores. Mask only the
                        # first lane equal to the maximum, so a repeated maximum counts
                        # twice, as topk(2) does.
                        for i, s in T.Parallel(rpb, group_size):
                            geq[i, s] = T.if_then_else(gblock[i, s] == gm[i], 1.0, 0.0)
                        T.cumsum(geq, gcov, dim=1)
                        for i, s in T.Parallel(rpb, group_size):
                            gfirst[i, s] = geq[i, s] * T.if_then_else(gcov[i, s] == 1.0, 1.0, 0.0)
                        for i, s in T.Parallel(rpb, group_size):
                            gfixed[i, s] = T.if_then_else(gfirst[i, s] != 0.0, _NEG_INF, gblock[i, s])
                        T.reduce(gfixed, gm2, "max", dim=1, clear=True)
                        for i in T.Parallel(rpb):
                            gs[i, g] = gm[i] + gm2[i]
                    else:
                        for i in T.Parallel(rpb):
                            gs[i, g] = gm[i]
                T.copy(gs, gwork)
                for _slot in T.serial(topk_group):
                    T.reduce(gwork, gm, "max", dim=1, clear=True)
                    for i, g in T.Parallel(rpb, groups):
                        keepeq[i, g] = T.if_then_else(gwork[i, g] == gm[i], 1.0, 0.0)
                    T.cumsum(keepeq, keepcov, dim=1)
                    for i, g in T.Parallel(rpb, groups):
                        keepfirst[i, g] = keepeq[i, g] * T.if_then_else(keepcov[i, g] == 1.0, 1.0, 0.0)
                    for i, g in T.Parallel(rpb, groups):
                        gwork[i, g] = T.if_then_else(keepfirst[i, g] != 0.0, _NEG_INF, gwork[i, g])
                    for i, g in T.Parallel(rpb, groups):
                        kept[i, g] = T.max(kept[i, g], keepfirst[i, g])
                # Broadcast each kept group back over its experts, then drop the rest.
                for g in T.serial(groups):
                    for i, s in T.Parallel(rpb, group_size):
                        keep[i, g * group_size + s] = kept[i, g]
                if with_bias:
                    for i, j in T.Parallel(rpb, experts):
                        scratch[i, j] = T.if_then_else(keep[i, j] != 0.0, scratch[i, j], _NEG_INF)
                else:
                    for i, j in T.Parallel(rpb, experts):
                        sel[i, j] = T.if_then_else(keep[i, j] != 0.0, sel[i, j], _NEG_INF)

            for k in T.serial(top_k):
                if with_bias:
                    T.reduce(scratch, mx, "max", dim=1, clear=True)
                    for i, j in T.Parallel(rpb, experts):
                        eq[i, j] = T.if_then_else(scratch[i, j] == mx[i], 1.0, 0.0)
                else:
                    T.reduce(sel, mx, "max", dim=1, clear=True)
                    for i, j in T.Parallel(rpb, experts):
                        eq[i, j] = T.if_then_else(sel[i, j] == mx[i], 1.0, 0.0)
                T.cumsum(eq, cov, dim=1)
                # The first lane equal to the maximum keeps every later tie out.
                for i, j in T.Parallel(rpb, experts):
                    first[i, j] = eq[i, j] * T.if_then_else(cov[i, j] == 1.0, 1.0, 0.0)
                for i, j in T.Parallel(rpb, experts):
                    weighted[i, j] = first[i, j] * sel[i, j]
                T.reduce(weighted, val, "sum", dim=1, clear=True)
                for i, j in T.Parallel(rpb, experts):
                    weighted[i, j] = first[i, j] * T.cast(j, "float32")
                T.reduce(weighted, idxc, "sum", dim=1, clear=True)
                for i in T.Parallel(rpb):
                    wt[i, k] = val[i]
                for i in T.Parallel(rpb):
                    it[i, k] = T.cast(idxc[i], "int32")
                # Mask the chosen lane so the next scan sees the next best.
                if with_bias:
                    for i, j in T.Parallel(rpb, experts):
                        scratch[i, j] = T.if_then_else(T.cast(j, "float32") == idxc[i], _NEG_INF, scratch[i, j])
                else:
                    for i, j in T.Parallel(rpb, experts):
                        sel[i, j] = T.if_then_else(T.cast(j, "float32") == idxc[i], _NEG_INF, sel[i, j])

            if renormalize:
                if top_k == 1:
                    # One selected weight divided by itself is one.
                    for i in T.Parallel(rpb):
                        wt[i, 0] = scale if scaled else 1.0
                else:
                    T.reduce(wt, val, "sum", dim=1, clear=True)
                    if scaled:
                        for i, j in T.Parallel(rpb, top_k):
                            wt[i, j] = wt[i, j] * (scale / val[i])
                    else:
                        for i, j in T.Parallel(rpb, top_k):
                            wt[i, j] = wt[i, j] * (1.0 / val[i])
            elif scaled:
                for i, j in T.Parallel(rpb, top_k):
                    wt[i, j] = wt[i, j] * scale

            T.copy(wt, W[b * rpb, 0])
            T.copy(it, I[b * rpb, 0])

    return kernel


class _TopKCallable:
    """Run the built kernel, widening the logits and padding the row block."""

    def __init__(self, fn, device, rows, work_rows, experts, top_k, with_bias):
        self.fn = fn
        self.device = device
        self.rows = rows
        self.work_rows = work_rows
        self.experts = experts
        self.top_k = top_k
        self.with_bias = with_bias
        self.placeholder_bias = None if with_bias else torch.zeros(experts, dtype=torch.float32, device=device)

    def _logits(self, gating: torch.Tensor) -> torch.Tensor:
        value = gating.float() if gating.dtype != torch.float32 else gating
        if self.work_rows != self.rows:
            value = torch.nn.functional.pad(value, (0, 0, 0, self.work_rows - self.rows))
        return value

    def __call__(self, gating_output: torch.Tensor, correction_bias: torch.Tensor | None = None, **_writes):
        device = self.device
        logits = self._logits(gating_output)
        bias = correction_bias if correction_bias is not None else self.placeholder_bias
        weights = torch.empty((self.work_rows, self.top_k), dtype=torch.float32, device=device)
        ids = torch.empty((self.work_rows, self.top_k), dtype=torch.int32, device=device)
        with device_guard(device):
            self.fn(logits, bias, weights, ids)
        return weights[: self.rows], ids[: self.rows]


def _build(*specs, **params):
    op = "FusedTopKFwdOp"
    gating = specs[0] if specs else None
    bias = specs[1] if len(specs) > 1 else None
    if gating is None:
        raise refuse(op, "input.missing", "gating_output is required")
    rows, experts = (int(value) for value in gating.shape)
    if rows < 1:
        raise refuse(op, "shape.rows", "top-k routing needs at least one token")
    _check_dtypes(op, gating, bias, experts)
    with_bias = bias is not None
    if with_bias and params.get("scoring_func", "softmax") != "sigmoid":
        raise refuse(op, "param.bias_scoring", "a correction bias is only defined for sigmoid scoring")
    top_k, scoring, renormalize, scale, groups, topk_group = _params(op, experts, with_bias, params)
    device = gating.device
    plan = _plan(op, rows, experts, facts_of(device).spm_budget)
    func = _kernel(plan, experts, top_k, scoring, with_bias, renormalize, scale, groups, topk_group)
    fn = compile(func, device)
    return _TopKCallable(fn, device, rows, plan.work_rows, experts, top_k, with_bias)


# -- MoEPermuteAlignFwdOp (moe_align_block_size) --------------------------------
#
# Index-only: group the ``T*K`` routes by expert, pad each expert's run to
# ``block_size``, and list the block owners. The output is built from two passes
# over blocks of ``R`` routes:
#
#   pass 1  histogram: one-hot mask [E, R] and a row cumsum give each block's
#           per-expert count, accumulated into the total;
#   pass 2  rank: the same cumsum gives the rank inside the block; adding the
#           earlier blocks' count gives the global rank, and one count-1
#           ``copy_region`` writes the route id to its slot.
#
# Up to ``_ALIGN_MAX_TOTAL`` routes one block runs both passes in one kernel.
# A larger call splits the routes over up to ``_ALIGN_MAX_TILES`` blocks -- the
# device has no cross-tile barrier, so the split is three launches:
#
#   hist     grid = tiles: each block histograms its own contiguous route chunk
#            into ``HIST[tile, expert]``;
#   offset   grid = 1: sums the per-tile histograms, derives the padded offsets,
#            ``num_tokens_post_pad``, and the exclusive per-tile prefix
#            ``BEF[tile, expert]`` (routes of that expert in earlier chunks);
#   scatter  grid = tiles: adds ``BEF[tile]`` to the chunk-local rank and writes
#            the routes, then writes the expert-id blocks it owns. Each tile
#            owns a contiguous expert range so no branch is needed.
#
# Device rules (docs/compiler_internals/tsm_device_hazards.md): no ``T.fill``
# (the host pre-fills the sentinel), no ``copy_1d`` (a one-element buffer source
# goes through ``copy_region``), and a barrier before the CPU reads SPM a
# previous engine op wrote.

_ALIGN_MAX_ROUTES = 512
# One tile runs both passes serially. Past this many routes the kernel can
# exceed the accelerator watchdog ("AP Kernel Run Timeout"), which puts the
# device into a hardware exception. The split path therefore keeps every tile's
# chunk at or below this bound.
_ALIGN_MAX_TOTAL = 4096
# Physical tiles in a chip; a launch with more blocks runs them sequentially on
# the same tiles, so more than this buys no parallelism.
_ALIGN_MAX_TILES = 16
_ALIGN_SLACK = 1.0


@dataclasses.dataclass(frozen=True)
class AlignPlan:
    routes: int
    blocks: int
    padded: int
    out_blocks: int


@dataclasses.dataclass(frozen=True)
class MultiAlignPlan:
    tiles: int
    chunk: int
    routes: int
    padded: int
    out_blocks: int
    experts_per_tile: int


def _align_capacity(op: str, numel: int, experts: int, block_size: int) -> tuple[int, int]:
    """Validate the shared parameters and return the padded length and block count."""

    if block_size < 1 or block_size & (block_size - 1):
        raise refuse(
            op,
            "param.block_size",
            f"block_size={block_size} must be a power of two (the padded count is computed exactly in f32)",
        )
    if experts < 2:
        raise refuse(op, "shape.experts", "the expert-id tile needs at least two experts")
    padded = numel + (experts + 1) * (block_size - 1)
    return padded, -(-padded // block_size)


def _align_routes(op: str, span: int, experts: int, budget: int, fixed: int) -> int:
    """Largest divisor of *span* for the route block whose tiles fit SPM."""

    for routes in range(min(_ALIGN_MAX_ROUTES, span), 1, -1):
        if span % routes:
            continue
        # mask, prefix, int prefix, the cumsum shadow, the int-cast scratch and
        # the dual-broadcast expansion: measured at about eight tile copies.
        tiles = routes * experts * 4 * 8
        if (fixed + tiles) * _ALIGN_SLACK <= budget:
            return routes
    raise refuse(
        op,
        "shape.spm",
        f"{span} routes over {experts} experts do not fit the per-block SPM budget",
    )


def _align_plan(op: str, numel: int, experts: int, block_size: int, budget: int) -> AlignPlan:
    """Pick the route block: a divisor of ``numel`` whose tiles fit SPM."""

    padded, out_blocks = _align_capacity(op, numel, experts, block_size)
    routes = _align_routes(op, numel, experts, budget, numel * 4)  # + the route ramp
    return AlignPlan(routes=routes, blocks=numel // routes, padded=padded, out_blocks=out_blocks)


def _multi_align_plan(op: str, numel: int, experts: int, block_size: int, budget: int, max_tiles: int) -> MultiAlignPlan:
    """Split the routes over blocks that divide both the routes and the experts.

    Both counts must be divisible by the tile count: the per-tile route chunks
    must be equal (no dynamic grid), and each block writes a contiguous expert
    range for ``expert_ids`` without a guarding branch.
    """

    padded, out_blocks = _align_capacity(op, numel, experts, block_size)
    limit = min(_ALIGN_MAX_TILES, max_tiles, numel, experts)
    tiles = next((t for t in range(limit, 1, -1) if numel % t == 0 and experts % t == 0), 0)
    if not tiles:
        raise refuse(
            op,
            "shape.tiles",
            f"{numel} routes over {experts} experts share no tile count in [2, {limit}]; the multi-tile split needs one that divides both",
        )
    chunk = numel // tiles
    if chunk > _ALIGN_MAX_TOTAL:
        raise refuse(
            op,
            "op.watchdog",
            f"{numel} routes over {tiles} tiles leave {chunk} routes per tile, past the "
            f"{_ALIGN_MAX_TOTAL}-route budget; the accelerator watchdog aborts a longer "
            "kernel and the device faults",
        )
    routes = _align_routes(op, chunk, experts, budget, chunk * 4)  # + the tile's route ramp
    return MultiAlignPlan(
        tiles=tiles,
        chunk=chunk,
        routes=routes,
        padded=padded,
        out_blocks=out_blocks,
        experts_per_tile=experts // tiles,
    )


def _align_kernel(plan: AlignPlan, numel: int, experts: int, block_size: int):
    routes, padded, out_blocks = plan.routes, plan.padded, plan.out_blocks

    @T.prim_func
    def kernel(
        TOP: T.Tensor((numel,), "int32"),
        SORTED: T.Tensor((padded,), "int32"),
        EXP: T.Tensor((out_blocks,), "int32"),
        CNT: T.Tensor((2,), "int32"),
        count_blocks: T.int32,
    ):
        with T.Kernel(1, threads=32):
            idsb = T.alloc_shared((routes,), "int32")
            idsf = T.alloc_shared((routes,), "float32")
            mask = T.alloc_shared((experts, routes), "float32")
            pre = T.alloc_shared((experts, routes), "float32")
            prei = T.alloc_shared((experts, routes), "int32")
            bci = T.alloc_shared((experts,), "int32")
            cnti = T.alloc_shared((experts,), "int32")
            cntf = T.alloc_shared((experts,), "float32")
            before = T.alloc_shared((experts,), "int32")
            pad = T.alloc_shared((experts,), "float32")
            padi = T.alloc_shared((experts,), "int32")
            padb = T.alloc_shared((experts,), "int32")
            incl = T.alloc_shared((experts,), "float32")
            incli = T.alloc_shared((experts,), "int32")
            offi = T.alloc_shared((experts,), "int32")
            offf = T.alloc_shared((experts,), "float32")
            erampf = T.alloc_shared((experts,), "float32")
            eramp = T.alloc_shared((experts,), "int32")
            ramp = T.alloc_shared((numel,), "int32")
            one = T.alloc_shared((1,), "int32")

            for j in T.Parallel(numel):
                ramp[j] = T.cast(j, "int32")
            for e in T.Parallel(experts):
                erampf[e] = T.cast(e, "float32")
                eramp[e] = T.cast(e, "int32")
                cnti[e] = T.cast(T.abs(erampf[e]) - erampf[e], "int32")  # zero, no fill

            # Pass 1: the per-expert histogram over the route blocks.
            for blk in T.serial(count_blocks):
                T.copy(TOP[blk * routes], idsb)
                T.sync_threads()
                for r in T.Parallel(routes):
                    idsf[r] = T.cast(idsb[r], "float32")
                for e, r in T.Parallel(experts, routes):
                    mask[e, r] = T.if_then_else(T.cast(e, "float32") == idsf[r], 1.0, 0.0)
                T.cumsum(mask, pre, dim=1)
                for e in T.Parallel(experts):
                    bci[e] = T.cast(pre[e, routes - 1], "int32")
                    cnti[e] = cnti[e] + bci[e]

            for e in T.Parallel(experts):
                cntf[e] = T.cast(cnti[e], "float32")
                pad[e] = T.ceil(cntf[e] * (1.0 / block_size)) * block_size
                padi[e] = T.cast(pad[e], "int32")
                padb[e] = T.cast(pad[e] * (1.0 / block_size), "int32")
            T.cumsum(pad, incl, dim=0)
            for e in T.Parallel(experts):
                incli[e] = T.cast(incl[e], "int32")
                offf[e] = incl[e] - pad[e]
            for e in T.Parallel(experts):
                offi[e] = incli[e] - padi[e]
                before[e] = T.cast(T.abs(erampf[e]) - erampf[e], "int32")

            # num_tokens_post_pad (one element; the host passes two so the copy is
            # not a whole-buffer WDMA).
            for j in T.Parallel(1):
                one[j] = incli[experts - 1]
            T.copy(one, CNT[0])

            # Pass 2: rank inside each block plus the earlier blocks, then scatter.
            for blk in T.serial(count_blocks):
                T.copy(TOP[blk * routes], idsb)
                T.sync_threads()
                for r in T.Parallel(routes):
                    idsf[r] = T.cast(idsb[r], "float32")
                for e, r in T.Parallel(experts, routes):
                    mask[e, r] = T.if_then_else(T.cast(e, "float32") == idsf[r], 1.0, 0.0)
                T.cumsum(mask, pre, dim=1)
                for e, r in T.Parallel(experts, routes):
                    prei[e, r] = T.cast(pre[e, r], "int32")
                T.sync_threads()
                for r in T.serial(routes):
                    T.copy(ramp[blk * routes + r], one)
                    T.copy(one, SORTED[offi[idsb[r]] + before[idsb[r]] + prei[idsb[r], r] - 1])
                for e in T.Parallel(experts):
                    bci[e] = T.cast(pre[e, routes - 1], "int32")
                    before[e] = before[e] + bci[e]

            # expert_ids: each expert owns a run of padded blocks. The host
            # pre-filled the tail (and any unwritten block) with the sentinel E.
            for e in T.serial(experts):
                T.copy(eramp[e], one)
                for b in T.serial(padb[e]):
                    T.copy(one, EXP[offi[e] // block_size + b])

    return kernel


def _align_hist_kernel(plan: MultiAlignPlan, numel: int, experts: int):
    """Grid pass: one histogram row per route block."""

    tiles, chunk, routes, blocks = plan.tiles, plan.chunk, plan.routes, plan.chunk // plan.routes

    @T.prim_func
    def kernel(TOP: T.Tensor((numel,), "int32"), HIST: T.Tensor((tiles, experts), "int32")):
        with T.Kernel(tiles, threads=32) as t:
            idsb = T.alloc_shared((routes,), "int32")
            idsf = T.alloc_shared((routes,), "float32")
            mask = T.alloc_shared((experts, routes), "float32")
            pre = T.alloc_shared((experts, routes), "float32")
            bci = T.alloc_shared((experts,), "int32")
            cnti = T.alloc_shared((experts,), "int32")
            erampf = T.alloc_shared((experts,), "float32")

            for e in T.Parallel(experts):
                erampf[e] = T.cast(e, "float32")
                cnti[e] = T.cast(T.abs(erampf[e]) - erampf[e], "int32")  # zero, no fill

            for blk in T.serial(blocks):
                T.copy(TOP[t * chunk + blk * routes], idsb)
                T.sync_threads()
                for r in T.Parallel(routes):
                    idsf[r] = T.cast(idsb[r], "float32")
                for e, r in T.Parallel(experts, routes):
                    mask[e, r] = T.if_then_else(T.cast(e, "float32") == idsf[r], 1.0, 0.0)
                T.cumsum(mask, pre, dim=1)
                for e in T.Parallel(experts):
                    bci[e] = T.cast(pre[e, routes - 1], "int32")
                    cnti[e] = cnti[e] + bci[e]

            T.copy(cnti, HIST[t, 0])

    return kernel


def _align_offset_kernel(plan: MultiAlignPlan, experts: int, block_size: int):
    """Single-block pass over the per-tile histograms.

    Writes each expert's padded start offset, its padded block count, and the
    exclusive prefix of its routes over the tiles (``BEF``), plus the total
    padded route count.
    """

    tiles = plan.tiles

    @T.prim_func
    def kernel(
        HIST: T.Tensor((tiles, experts), "int32"),
        BEF: T.Tensor((tiles, experts), "int32"),
        OFF: T.Tensor((experts,), "int32"),
        PADB: T.Tensor((experts,), "int32"),
        CNT: T.Tensor((2,), "int32"),
    ):
        with T.Kernel(1, threads=32):
            h = T.alloc_shared((experts,), "int32")
            row = T.alloc_shared((experts,), "int32")
            cnti = T.alloc_shared((experts,), "int32")
            cntf = T.alloc_shared((experts,), "float32")
            before = T.alloc_shared((experts,), "int32")
            pad = T.alloc_shared((experts,), "float32")
            padi = T.alloc_shared((experts,), "int32")
            padb = T.alloc_shared((experts,), "int32")
            incl = T.alloc_shared((experts,), "float32")
            incli = T.alloc_shared((experts,), "int32")
            offi = T.alloc_shared((experts,), "int32")
            erampf = T.alloc_shared((experts,), "float32")
            one = T.alloc_shared((1,), "int32")

            for e in T.Parallel(experts):
                erampf[e] = T.cast(e, "float32")
                cnti[e] = T.cast(T.abs(erampf[e]) - erampf[e], "int32")  # zero, no fill
                before[e] = T.cast(T.abs(erampf[e]) - erampf[e], "int32")

            for ti in T.serial(tiles):
                T.copy(HIST[ti, 0], h)
                T.sync_threads()
                for e in T.Parallel(experts):
                    row[e] = before[e]
                T.copy(row, BEF[ti, 0])
                for e in T.Parallel(experts):
                    cnti[e] = cnti[e] + h[e]
                    before[e] = before[e] + h[e]

            for e in T.Parallel(experts):
                cntf[e] = T.cast(cnti[e], "float32")
                pad[e] = T.ceil(cntf[e] * (1.0 / block_size)) * block_size
            T.cumsum(pad, incl, dim=0)
            for e in T.Parallel(experts):
                incli[e] = T.cast(incl[e], "int32")
                padi[e] = T.cast(pad[e], "int32")
                padb[e] = T.cast(pad[e] * (1.0 / block_size), "int32")
                offi[e] = incli[e] - padi[e]
            T.copy(offi, OFF)
            T.copy(padb, PADB)

            # num_tokens_post_pad (one element; the host passes two so the copy is
            # not a whole-buffer WDMA).
            for j in T.Parallel(1):
                one[j] = incli[experts - 1]
            T.copy(one, CNT[0])

    return kernel


def _align_scatter_kernel(plan: MultiAlignPlan, numel: int, experts: int, block_size: int):
    """Grid pass: rank inside the chunk plus the earlier chunks, then scatter."""

    tiles, chunk, routes, padded, out_blocks = (
        plan.tiles,
        plan.chunk,
        plan.routes,
        plan.padded,
        plan.out_blocks,
    )
    blocks, per_tile = chunk // routes, plan.experts_per_tile

    @T.prim_func
    def kernel(
        TOP: T.Tensor((numel,), "int32"),
        ARP: T.Tensor((numel,), "int32"),
        SORTED: T.Tensor((padded,), "int32"),
        EXP: T.Tensor((out_blocks,), "int32"),
        OFF: T.Tensor((experts,), "int32"),
        PADB: T.Tensor((experts,), "int32"),
        BEF: T.Tensor((tiles, experts), "int32"),
    ):
        with T.Kernel(tiles, threads=32) as t:
            idsb = T.alloc_shared((routes,), "int32")
            idsf = T.alloc_shared((routes,), "float32")
            mask = T.alloc_shared((experts, routes), "float32")
            pre = T.alloc_shared((experts, routes), "float32")
            prei = T.alloc_shared((experts, routes), "int32")
            bci = T.alloc_shared((experts,), "int32")
            before = T.alloc_shared((experts,), "int32")
            offi = T.alloc_shared((experts,), "int32")
            padb = T.alloc_shared((experts,), "int32")
            eramp = T.alloc_shared((experts,), "int32")
            # The host passes the flat route ramp; each block stages only its own
            # chunk, so the emitted ramp arithmetic stays chunk-sized (building
            # ``j`` from a parallel loop would allocate f32 shadows of ``numel``).
            ramp = T.alloc_shared((chunk,), "int32")
            one = T.alloc_shared((1,), "int32")

            T.copy(OFF, offi)
            T.copy(PADB, padb)
            T.copy(BEF[t, 0], before)
            T.copy(ARP[t * chunk], ramp)
            for e in T.Parallel(experts):
                eramp[e] = T.cast(e, "int32")
            T.sync_threads()

            for blk in T.serial(blocks):
                T.copy(TOP[t * chunk + blk * routes], idsb)
                T.sync_threads()
                for r in T.Parallel(routes):
                    idsf[r] = T.cast(idsb[r], "float32")
                for e, r in T.Parallel(experts, routes):
                    mask[e, r] = T.if_then_else(T.cast(e, "float32") == idsf[r], 1.0, 0.0)
                T.cumsum(mask, pre, dim=1)
                for e, r in T.Parallel(experts, routes):
                    prei[e, r] = T.cast(pre[e, r], "int32")
                T.sync_threads()
                for r in T.serial(routes):
                    T.copy(ramp[blk * routes + r], one)
                    T.copy(one, SORTED[offi[idsb[r]] + before[idsb[r]] + prei[idsb[r], r] - 1])
                for e in T.Parallel(experts):
                    bci[e] = T.cast(pre[e, routes - 1], "int32")
                    before[e] = before[e] + bci[e]

            # expert_ids: this block owns the contiguous expert range
            # [t * per_tile, (t + 1) * per_tile). The host pre-filled the tail
            # (and any unwritten block) with the sentinel E.
            for j in T.serial(per_tile):
                T.copy(eramp[t * per_tile + j], one)
                for b in T.serial(padb[t * per_tile + j]):
                    T.copy(one, EXP[offi[t * per_tile + j] // block_size + b])

    return kernel


class _PermuteAlignCallable:
    """Run the align kernel; the host owns the padding sentinel."""

    def __init__(self, fn, device, numel, plan: AlignPlan, experts: int):
        self.fn = fn
        self.device = device
        self.numel = numel
        self.plan = plan
        self.experts = experts

    def __call__(self, topk_ids: torch.Tensor, **_writes):
        flat = topk_ids.reshape(-1).contiguous()
        # The sentinel of a padding slot is the route count; the kernel writes
        # only the live slots.
        sorted_ids = torch.full((self.plan.padded,), self.numel, dtype=torch.int32, device=self.device)
        # Blocks the kernel does not overwrite (past the live range) keep the
        # sentinel expert.
        expert_ids = torch.full((self.plan.out_blocks,), self.experts, dtype=torch.int32, device=self.device)
        count = torch.empty((2,), dtype=torch.int32, device=self.device)
        with device_guard(self.device):
            self.fn(flat, sorted_ids, expert_ids, count, self.plan.blocks)
        return sorted_ids, expert_ids, count[:1]


class _PermuteAlignMultiCallable:
    """Run the three-pass split; the host owns the scratch and the sentinel."""

    def __init__(self, hist_fn, offset_fn, scatter_fn, device, numel, plan: MultiAlignPlan, experts: int):
        self.hist_fn = hist_fn
        self.offset_fn = offset_fn
        self.scatter_fn = scatter_fn
        self.device = device
        self.numel = numel
        self.plan = plan
        self.experts = experts
        # The flat route index each scatter slot receives; constant per shape.
        self.ramp = torch.arange(numel, dtype=torch.int32, device=device)

    def __call__(self, topk_ids: torch.Tensor, **_writes):
        flat = topk_ids.reshape(-1).contiguous()
        plan = self.plan
        hist = torch.empty((plan.tiles, self.experts), dtype=torch.int32, device=self.device)
        before = torch.empty((plan.tiles, self.experts), dtype=torch.int32, device=self.device)
        offset = torch.empty((self.experts,), dtype=torch.int32, device=self.device)
        pad_blocks = torch.empty((self.experts,), dtype=torch.int32, device=self.device)
        # The sentinel of a padding slot is the route count; the kernel writes
        # only the live slots.
        sorted_ids = torch.full((plan.padded,), self.numel, dtype=torch.int32, device=self.device)
        # Blocks the kernel does not overwrite (past the live range) keep the
        # sentinel expert.
        expert_ids = torch.full((plan.out_blocks,), self.experts, dtype=torch.int32, device=self.device)
        count = torch.empty((2,), dtype=torch.int32, device=self.device)
        with device_guard(self.device):
            self.hist_fn(flat, hist)
            self.offset_fn(hist, before, offset, pad_blocks, count)
            self.scatter_fn(flat, self.ramp, sorted_ids, expert_ids, offset, pad_blocks, before)
        return sorted_ids, expert_ids, count[:1]


def _build_permute_align(*specs, **params):
    op = "MoEPermuteAlignFwdOp"
    topk = specs[0] if specs else None
    if topk is None:
        raise refuse(op, "input.missing", "topk_ids is required")
    if topk.dtype != torch.int32:
        raise refuse(op, "dtype.topk_ids", f"topk_ids must be int32; got {topk.dtype}")
    shape = tuple(int(value) for value in topk.shape)
    if len(shape) != 2:
        raise refuse(op, "shape.rank", f"topk_ids must be [T, K]; got shape {shape}")
    numel = shape[0] * shape[1]
    if numel < 2:
        raise refuse(op, "shape.routes", f"a {shape} call has fewer than two routes")
    experts = int(params.get("num_experts", 0))
    block_size = int(params.get("block_size", 64))
    if experts < 1:
        raise refuse(op, "param.num_experts", f"num_experts={experts} must be positive")
    device = topk.device
    facts = facts_of(device)
    if numel <= _ALIGN_MAX_TOTAL:
        plan = _align_plan(op, numel, experts, block_size, facts.spm_budget)
        fn = compile(_align_kernel(plan, numel, experts, block_size), device)
        return _PermuteAlignCallable(fn, device, numel, plan, experts)
    multi = _multi_align_plan(op, numel, experts, block_size, facts.spm_budget, facts.sm_count)
    hist_fn = compile(_align_hist_kernel(multi, numel, experts), device)
    offset_fn = compile(_align_offset_kernel(multi, experts, block_size), device)
    scatter_fn = compile(_align_scatter_kernel(multi, numel, experts, block_size), device)
    return _PermuteAlignMultiCallable(hist_fn, offset_fn, scatter_fn, device, numel, multi, experts)


BUILDERS = {"FusedTopKFwdOp": _build, "MoEPermuteAlignFwdOp": _build_permute_align}
