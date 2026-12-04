// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#include "tx81_run.h"

void __Count(uint64_t *src, uint32_t elem_count, uint16_t fmt) {

  // Create command buffer.
  RcsPeripheral *cmd = g_intrinsic()->peripheral_pointer;
  RcsPeripheralInstr inst = {I_CGRA,
                             {
                                 0,
                             },
                             {
                                 0,
                             }};
  ;

  cmd->Count(&inst, (uint64_t)src, elem_count, (Data_Format)fmt);

  // Dispatch the command to accelerator
  RcsExecute(&inst);
}
