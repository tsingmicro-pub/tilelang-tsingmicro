"""Register the ``tsm`` target with TileOPs and publish its builder table."""

from __future__ import annotations

import threading

from ._compat import ensure_tileops
from .device import DEVICE_TYPE, facts_of
from .errors import TsmEnvironmentError, refuse

__all__ = ["TARGET", "ensure_registered", "implementation_of", "registered_ops"]

TARGET = "tsm"

_LOCK = threading.RLock()
_REGISTERED = False
_IMPLEMENTATIONS: dict[str, str] = {}


def _detect(device) -> bool:
    return getattr(device, "type", None) == DEVICE_TYPE


def _facts(device):
    from tileops.backend import DeviceFacts

    facts = facts_of(device)
    return DeviceFacts(
        arch=facts.arch,
        sm_count=facts.sm_count,
        smem_budget=facts.smem_budget,
    )


def _refusing(op: str, code: str, reason: str):
    def build(*specs, **params):
        del specs, params
        raise refuse(op, code, reason)

    build.__name__ = f"refuse_{op}"
    return build


def _warm_device_trig() -> None:
    """Warm the device trig unit before any frequency table is built.

    On the first large-argument launch the device cos returns a few f32 ulps away
    from every later launch. A workload builds its reference table before this
    backend builds its own, so an un-warmed first call makes the two tables (and
    the rotations) disagree by more than the exact tolerance. One small and one
    large pass over cos/sin makes both sides use the stable path.
    """

    try:
        import torch
    except ImportError:
        return
    txda = getattr(torch, "txda", None)
    try:
        if txda is None or not txda.is_available() or txda.device_count() == 0:
            return
        device = torch.device(DEVICE_TYPE, txda.current_device())
        for length in (1024, 1 << 19):
            x = torch.linspace(0.0, 6.0, length, device=device, dtype=torch.float32)
            torch.cos(x)
            torch.sin(x)
        txda.synchronize()
    except Exception:  # a device that cannot run the warmup is not an error here
        return


def ensure_registered() -> None:
    """Publish the detector, device facts, and one builder per implemented op.

    Idempotent: a plugin imported twice, or a runner that imports the package after the
    plugin, must not register twice (TileOPs refuses a second claim).
    """
    global _REGISTERED
    if _REGISTERED:
        return
    with _LOCK:
        if _REGISTERED:
            return
        ensure_tileops()
        from tileops.backend import (
            register_detector,
            register_device_facts,
            register_kernel_builder,
        )
        from tileops.manifest import load_manifest

        from .kernels import BUILDERS
        from .support import refused as refusal_table

        register_detector(TARGET, _detect)
        register_device_facts(DEVICE_TYPE, _facts)
        manifest = load_manifest()
        unknown = sorted(op for op in BUILDERS if op not in manifest)
        if unknown:
            raise TsmEnvironmentError(f"tileops_tsm registers builders for ops this TileOPs does not have: {unknown}")
        for op, builder in BUILDERS.items():
            register_kernel_builder(op, TARGET, builder)
            _IMPLEMENTATIONS[op] = "kernel"
        refusals = refusal_table()
        for op, entry in manifest.items():
            if op in BUILDERS or entry.get("status") != "implemented":
                continue
            code, reason = refusals.get(
                op,
                (
                    "op.not_ported",
                    "this op has no TX81 kernel yet; it is scheduled for a later wave",
                ),
            )
            register_kernel_builder(op, TARGET, _refusing(op, code, reason))
            _IMPLEMENTATIONS[op] = f"refused:{code}"
        _REGISTERED = True
        _warm_device_trig()


def implementation_of(op: str) -> str:
    """How *op* is served: ``kernel`` or ``refused:<code>``."""
    ensure_registered()
    return _IMPLEMENTATIONS.get(op, "unknown")


def registered_ops() -> dict[str, str]:
    ensure_registered()
    return dict(_IMPLEMENTATIONS)
