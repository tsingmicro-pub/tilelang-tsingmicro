# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""TX81 target parsing and normalization.

TVM has no ``tx81`` target kind. Use the generic ``ext_dev`` kind and the
``tx81`` key so the target is still explicit and does not collide with the
CUDA, ROCm, CPU, Ascend, Metal, or WebGPU backends.
"""

from __future__ import annotations

from tvm.target import Target

from tilelang.backend.target import (
    TargetLike,
    register_target_detector,
    register_target_normalizer,
)

from .runtime import device_available


def _make_tx81_target() -> Target:
    return Target({"kind": "ext_dev", "keys": ["tx81"]})


def target_is_tx81(target: Target) -> bool:
    """Return whether *target* selects the TX81 backend."""

    return target.kind.name == "ext_dev" and "tx81" in target.keys


def normalize_tx81_target(target: TargetLike) -> Target | None:
    """Accept ``tx81`` as the target name."""

    if isinstance(target, str) and target.strip() == "tx81":
        return _make_tx81_target()
    return None


def _detect_tx81_target() -> Target | None:
    """Select TX81 for ``target="auto"`` when a TX81 device is available."""

    return _make_tx81_target() if device_available() else None


# The TX81 backend is imported before the other backends, so its detector is
# the first one consulted by ``auto_detect_target``.
register_target_detector("tx81", _detect_tx81_target, override=True)
register_target_normalizer("tx81", normalize_tx81_target, override=True)
