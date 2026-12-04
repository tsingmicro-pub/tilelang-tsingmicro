// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#include "tx81_run.h"

void __Leakyrelu(uint64_t *src, uint64_t *dst, uint32_t elem_count,
                 uint16_t fmt) {

  // Create command buffer.
  RcsActivation *cmd = g_intrinsic()->activation_pointer;
  RcsActivationInstr inst = {I_CGRA,
                             {
                                 0,
                             },
                             {
                                 0,
                             }};

  cmd->Leakyrelu(&inst, (uint64_t)src, (uint64_t)dst, elem_count,
                 (Data_Format)fmt);

  // Dispatch the command to accelerator
  RcsExecute(&inst);
}
