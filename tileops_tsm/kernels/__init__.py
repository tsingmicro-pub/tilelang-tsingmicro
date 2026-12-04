"""Every served op, as a builder table the registry publishes."""

from __future__ import annotations

from . import (
    attention,
    batchnorm,
    conv,
    elementwise,
    elementwise_extra,
    gemm,
    logical_extra,
    merge_states,
    moe,
    norm,
    pool,
    quantization,
    reduction,
    rope,
    select,
    softmax,
    ssd,
)

__all__ = ["BUILDERS", "REFUSALS"]

BUILDERS = {
    **attention.BUILDERS,
    **batchnorm.BUILDERS,
    **conv.BUILDERS,
    **elementwise.BUILDERS,
    **elementwise_extra.BUILDERS,
    **gemm.BUILDERS,
    **logical_extra.BUILDERS,
    **merge_states.BUILDERS,
    **moe.BUILDERS,
    **norm.BUILDERS,
    **pool.BUILDERS,
    **quantization.BUILDERS,
    **reduction.BUILDERS,
    **rope.BUILDERS,
    **select.BUILDERS,
    **ssd.BUILDERS,
    **softmax.BUILDERS,
}

# Ops a later wave will serve; until then the reason is stated instead of "not ported".
REFUSALS: dict[str, tuple[str, str]] = {}
