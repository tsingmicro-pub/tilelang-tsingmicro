// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#include "tx81_run.h"

void __Bit2Fp(uint64_t *src, uint64_t *target, uint32_t elem_count,
              uint16_t fmt) {

  // Create command buffer.
  RcsPeripheral *cmd = g_intrinsic()->peripheral_pointer;
  RcsPeripheralInstr inst = {I_CGRA,
                             {
                                 0,
                             },
                             {
                                 0,
                             }};

  //   assert(elem_count % 8 == 0);

  cmd->Bit2Fp(&inst, (uint64_t)src, (uint64_t)target, elem_count,
              (Data_Format)fmt);

  // Dispatch the command to accelerator
  RcsExecute(&inst);
}
