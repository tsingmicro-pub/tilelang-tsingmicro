# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""TsingMicro execution helpers: MLIR compilation and Kuiper loading/launch."""

from __future__ import annotations

from .compile import compile_kernel
from .kernels import GemmConfig, build_gemm_kernel, prepack_blocked, select_gemm_config
from .runtime import TxdaModule, current_stream, device_available

__all__ = [
    "TxdaModule",
    "compile_kernel",
    "current_stream",
    "device_available",
    "prepack_blocked",
    "GemmConfig",
    "select_gemm_config",
    "build_gemm_kernel",
]
