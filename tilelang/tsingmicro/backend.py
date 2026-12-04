# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""TX81 backend manifest."""

from __future__ import annotations

from tilelang.backend.device_codegen import DeviceCodegen
from tilelang.backend.module import BackendModule, register_backend
from tilelang.backend.pass_pipeline import PassPipeline

from . import codegen, execution_backend, pipeline
from .target import target_is_tx81

BACKEND = register_backend(
    BackendModule(
        name="tx81",
        target_kinds=("ext_dev",),
        supports_target=target_is_tx81,
        pipelines={
            "ext_dev": PassPipeline("ext_dev", pipeline.TX81PassPipelineBody),
        },
        device_codegens={
            "ext_dev": DeviceCodegen(
                "ext_dev",
                build=codegen.build_tx81,
                build_without_compile=codegen.emit_tx81,
            ),
        },
        execution_backends=execution_backend.TX81_EXECUTION_BACKENDS,
    )
)
