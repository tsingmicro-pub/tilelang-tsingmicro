// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#include "tx81_run.h"

void __RecipVV(uint64_t *src, uint64_t *dst, uint32_t elem_count,
               uint16_t fmt) {

  // Create command buffer.
  RcsArith *cmd = g_intrinsic()->arith_pointer;
  RcsArithInstr inst = {I_CGRA,
                        {
                            0,
                        },
                        {
                            0,
                        }};

  cmd->RecipVV(&inst, (uint64_t)src, (uint64_t)dst, elem_count,
               (Data_Format)fmt);

  // Dispatch the command to accelerator
  RcsExecute(&inst);
  // RcsWaitfinish();

  DEBUG_DUMP_F32_DATA(dst, 10, "__RecipVV");
}
