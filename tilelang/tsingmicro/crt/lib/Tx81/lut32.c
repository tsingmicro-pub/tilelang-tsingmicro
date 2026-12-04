// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#include "tx81_run.h"

void __Lut32(uint64_t *src, uint64_t *dst, uint64_t *lut32,
             uint32_t src_elem_count, uint32_t lut_elem_count) {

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

  cmd->Lut32(&inst, (uint64_t)src, (uint64_t)dst, (uint64_t)lut32,
             src_elem_count, lut_elem_count);

  // Dispatch the command to accelerator
  RcsExecute(&inst);
}
