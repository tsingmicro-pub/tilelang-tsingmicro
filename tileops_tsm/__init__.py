"""TileOPs target backend for the TX81 TileLang device.

Importing this package is cheap: it imports neither torch nor TileLang.  It does install the
Python 3.10 ``importlib.resources.abc`` shim and put the TileOPs checkout on ``sys.path``, so
a family module can be imported afterwards.  Call :func:`tileops_tsm.register` (or load the
pytest plugin, which does it) to publish the target; ops then build their kernels on the
TX81 TileLang backend.
"""

from __future__ import annotations

import contextlib

__all__ = ["TARGET", "TsmEnvironmentError", "TsmUnsupported", "register"]

TARGET = "tsm"


def _prepare_imports() -> None:
    """Install the 3.10 shim and make the TileOPs checkout importable.

    A missing checkout is not an error here: ``register()`` reports it with an actionable
    message, and tests that only import the package can still skip cleanly.
    """
    from ._compat import ensure_tileops

    with contextlib.suppress(RuntimeError):
        ensure_tileops()


_prepare_imports()


def __getattr__(name: str):
    if name == "TsmUnsupported":
        from .errors import TsmUnsupported

        return TsmUnsupported
    if name == "TsmEnvironmentError":
        from .errors import TsmEnvironmentError

        return TsmEnvironmentError
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def register() -> None:
    """Publish the detector, device facts and builders with TileOPs."""
    from .registry import ensure_registered

    ensure_registered()
