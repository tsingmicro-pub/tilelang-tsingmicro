# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""TX81 lowering pipeline.

The TX81 path deliberately keeps the high-level TIRX tile operations intact:
the ``xta`` emitter consumes them, and ``tsm-opt`` owns the instruction
selection after that. This pipeline only binds the target and marks the kernel
function as a device function so the shared host/device split selects it.
"""

from __future__ import annotations

from tvm import IRModule
from tvm.ir import CallingConv
from tvm.target import Target

from tilelang import tvm


def TX81PassPipelineBody(mod: IRModule, target: Target) -> IRModule:
    mod = tvm.tirx.transform.BindTarget(target)(mod)
    for global_var, func in list(mod.functions.items()):
        if func.attrs.get("calling_conv") != CallingConv.DEVICE_KERNEL_LAUNCH:
            mod[global_var] = func.with_attr("calling_conv", CallingConv.DEVICE_KERNEL_LAUNCH)
    return mod
