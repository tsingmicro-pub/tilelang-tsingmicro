"""The ``txda`` device: facts, guards, and output allocation."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
from collections.abc import Iterator

import torch

from .errors import TsmEnvironmentError

__all__ = [
    "DEVICE_TYPE",
    "Facts",
    "SpmBudget",
    "allocate",
    "device_guard",
    "facts_of",
    "import_device",
    "require_device",
]

DEVICE_TYPE = "txda"
# Per-tile SPM capacity from the ``xta-spm-allocate`` pass (3 MiB minus reserved windows).
SPM_CAPACITY = 2_949_120
# Leave room for allocator alignment and liveness reuse never being perfect.
SPM_SAFE_FRACTION = 0.85


@dataclasses.dataclass(frozen=True)
class Facts:
    arch: int
    sm_count: int
    smem_budget: int

    @property
    def spm_budget(self) -> int:
        """Bytes a kernel plan may use per block."""
        return int(SPM_SAFE_FRACTION * min(self.smem_budget, SPM_CAPACITY))


@dataclasses.dataclass(frozen=True)
class SpmBudget:
    """What one block's staging buffers may occupy."""

    total: int

    def rows(self, bytes_per_row: int, cap: int = 64) -> int:
        """Largest divisor of the row count in ``[2, cap]`` whose tile fits."""
        return max(2, min(cap, self.total // max(1, bytes_per_row)))


def import_device() -> torch.txda:  # type: ignore[name-defined]
    """Import and return ``torch_txda``, or raise an actionable error."""
    try:
        import torch_txda  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment specific
        raise TsmEnvironmentError(f"torch_txda is not importable: {exc!r}") from exc
    return torch.txda


def require_device() -> None:
    """Fail unless at least one usable TX81 device exists."""
    txda = import_device()
    if not txda.is_available() or txda.device_count() == 0:
        raise TsmEnvironmentError("no TX81 device is available; set TXDA_VISIBLE_DEVICES to an allocated device")


@functools.cache
def _facts(index: int) -> Facts:
    txda = import_device()
    props = txda.get_device_properties(index)
    return Facts(
        arch=int(props.major) * 10 + int(props.minor),
        sm_count=int(props.multi_processor_count),
        smem_budget=int(getattr(props, "L2_cache_size", SPM_CAPACITY)),
    )


def facts_of(device: torch.device | None = None) -> Facts:
    """Device facts for *device* (the current TX81 device when omitted)."""
    txda = import_device()
    index = txda.current_device() if device is None else device.index
    if index is None:
        index = txda.current_device()
    return _facts(int(index))


@contextlib.contextmanager
def device_guard(device: torch.device | None) -> Iterator[None]:
    """Make *device* current for compile and launch, restoring the previous device."""
    txda = import_device()
    previous = txda.current_device()
    target = previous if device is None or device.index is None else int(device.index)
    if target != previous:
        txda.set_device(target)
    try:
        yield
    finally:
        if target != previous:
            txda.set_device(previous)


def allocate(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    init: str = "empty",
) -> torch.Tensor:
    """Allocate an output/scratch tensor on *device*."""
    if init == "empty":
        return torch.empty(shape, dtype=dtype, device=device)
    if init == "zero":
        return torch.zeros(shape, dtype=dtype, device=device)
    if init == "one":
        return torch.ones(shape, dtype=dtype, device=device)
    if init in ("pos_inf", "neg_inf"):
        value = float("inf") if init == "pos_inf" else float("-inf")
        return torch.full(shape, value, dtype=dtype, device=device)
    raise ValueError(f"unknown init {init!r}")
