# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""TileLang IR exchange layer: native builder loading and TIRX-to-xta emission.

The native module (`tilelang_tsm_exchange`) is built separately from
libtilelang and is loaded on demand, so importing the main TileLang package
does not require MLIR.
"""

from __future__ import annotations

from ._loader import load_native

_native = load_native()

TileBuilder = _native.TileBuilder
run_mlir_pipeline = _native.run_mlir_pipeline

__all__ = ["TileBuilder", "run_mlir_pipeline"]
