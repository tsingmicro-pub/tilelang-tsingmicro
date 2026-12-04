# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Load the standalone tilelang_tsm_exchange native module.

The module is built separately from libtilelang. The loader checks an explicit
``TSM_MLIR_LIB`` path first, then the installed package library directory,
then the usual development build directories. It is kept free of relative
imports so the T0 tests can load it directly by path while the main TileLang
build is not yet available.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys
from pathlib import Path


def _iter_modules(directory: Path):
    if not directory.is_dir():
        return
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        yield from sorted(directory.glob(f"tilelang_tsm_exchange*{suffix}"))


def _candidates():
    explicit = os.environ.get("TSM_MLIR_LIB")
    if explicit:
        path = Path(explicit)
        if path.is_dir():
            yield from _iter_modules(path)
        else:
            yield path

    # Installed layout: tilelang/lib/tilelang_tsm_exchange*.so
    yield from _iter_modules(Path(__file__).resolve().parents[2] / "lib")

    # Development layout: <repo>/build/lib and friends.
    root = Path(__file__).resolve().parents[3]
    for directory in (
        root / "build" / "lib",
        root / "build" / "python",
        root / "build",
        root / "build-tsm-mlir" / "python",
        root / "src" / "tsingmicro" / "build",
    ):
        yield from _iter_modules(directory)


def load_native():
    """Return the loaded native module, raising ImportError when unavailable."""

    existing = sys.modules.get("tilelang_tsm_exchange")
    if existing is not None:
        return existing

    last_error: Exception | None = None
    for path in _candidates():
        if not path.is_file():
            continue
        try:
            spec = importlib.util.spec_from_file_location("tilelang_tsm_exchange", path)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules["tilelang_tsm_exchange"] = module
            spec.loader.exec_module(module)
            return module
        except Exception as error:  # noqa: BLE001 - report the last load failure
            last_error = error
            sys.modules.pop("tilelang_tsm_exchange", None)

    raise ImportError(
        "cannot load the tilelang_tsm_exchange native library; build it with TSM_USE_MLIR=ON or set TSM_MLIR_LIB to the resulting .so"
    ) from last_error
