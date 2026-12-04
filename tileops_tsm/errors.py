"""Refusals and environment errors of the TX81 target."""

from __future__ import annotations

__all__ = ["TsmEnvironmentError", "TsmUnsupported", "refuse"]


class TsmUnsupported(RuntimeError):
    """The TX81 target cannot serve one op call.

    Raised from a builder before anything is compiled, so a caller learns the op, the code and
    a concrete reason.  It is not a fallback signal: the target owns the op once selected.
    """

    def __init__(self, op: str, code: str, reason: str, **detail: object) -> None:
        self.op = op
        self.code = code
        self.reason = reason
        self.detail = detail
        suffix = "".join(f", {key}={value}" for key, value in detail.items())
        super().__init__(f"tsm cannot serve {op} ({code}{suffix}): {reason}")


class TsmEnvironmentError(RuntimeError):
    """The TX81 toolchain, device or TileOPs checkout is not usable."""


def refuse(op: str, code: str, reason: str, **detail: object) -> TsmUnsupported:
    """Return a refusal; callers ``raise`` it."""
    return TsmUnsupported(op, code, reason, **detail)
