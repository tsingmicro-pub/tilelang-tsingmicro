"""Runtime compatibility: Python < 3.12 shims and locating the TileOPs checkout.

TileOPs declares Python >= 3.12, but the TX81 toolchain ships Python 3.10.  Its pure-Python
surface works on 3.10 once ``importlib.resources.abc`` (added in 3.11) is provided and
distribution metadata is not required.  This module installs that shim *before* any ``tileops``
import and puts the checkout on ``sys.path``.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.resources
import os
import sys
import types
from pathlib import Path

__all__ = ["ensure_tileops", "install_importlib_resources_abc", "tileops_root"]

_INSTALLED = False


def install_importlib_resources_abc() -> None:
    """Provide ``importlib.resources.abc`` on interpreters older than 3.11.

    ``importlib.resources`` is a module (not a package) there, so the submodule is synthesized
    and registered in ``sys.modules``; ``from importlib.resources.abc import Traversable``
    then resolves exactly as it does on 3.12.
    """
    global _INSTALLED
    if _INSTALLED:
        return
    try:
        importlib.import_module("importlib.resources.abc")
    except ImportError:
        module = types.ModuleType("importlib.resources.abc")
        module.Traversable = importlib.abc.Traversable
        module.TraversableResources = getattr(importlib.abc, "TraversableResources", object)
        sys.modules["importlib.resources.abc"] = module
        importlib.resources.abc = module
    _INSTALLED = True


def tileops_root() -> Path | None:
    """The TileOPs checkout: ``TILEOPS_ROOT``, else the sibling of this repository."""
    explicit = os.environ.get("TILEOPS_ROOT")
    if explicit:
        root = Path(explicit).expanduser().resolve()
        return root if root.is_dir() else None
    sibling = Path(__file__).resolve().parents[2] / "TileOPs"
    return sibling if sibling.is_dir() else None


def ensure_tileops() -> Path:
    """Make the TileOPs checkout importable and return its root.

    Raises:
        RuntimeError: The checkout is missing; the message names ``TILEOPS_ROOT``.
    """
    install_importlib_resources_abc()
    root = tileops_root()
    if root is None:
        raise RuntimeError(
            "the TileOPs checkout was not found; set TILEOPS_ROOT to its root directory "
            "(the directory holding pyproject.toml and src/tileops/)"
        )
    for path in (root / "src", root):
        entry = str(path)
        if entry not in sys.path:
            sys.path.insert(0, entry)
    return root
