# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""TX81 execution backend declaration."""

from __future__ import annotations

from tilelang.backend.execution_backend import ExecutionBackendSpec

from .target import target_is_tx81

TX81_EXECUTION_BACKENDS = [
    ExecutionBackendSpec(
        "txda",
        supports_target=target_is_tx81,
        enable_device_compile=True,
        enable_host_codegen=False,
    ),
]
