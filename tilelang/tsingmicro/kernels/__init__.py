# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""TX81 kernel builders and the rules that select them.

The GEMM builder and its measured tiling, and the blocked-weight prepack, live here. The
execution helpers (compile, runtime, codegen, backend registration) stay one level up.
"""

from __future__ import annotations

from .gemm import build_gemm_kernel
from .gemm_config import GemmConfig, select_gemm_config
from .prepack import prepack_blocked

__all__ = ["GemmConfig", "build_gemm_kernel", "prepack_blocked", "select_gemm_config"]
