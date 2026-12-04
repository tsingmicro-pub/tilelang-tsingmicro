// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#include "tx81_run.h"

void __INT32_FP32(uint64_t *src, uint64_t *dst, uint32_t elem_count,
                  RND_MODE round) {

  // Create command buffer.
  RcsConvert *cmd = g_intrinsic()->convert_pointer;
  RcsConvertInstr inst = {I_CGRA,
                          {
                              0,
                          },
                          {
                              0,
                          }};

  cmd->INT32_FP32(&inst, (uint64_t)src, (uint64_t)dst, elem_count, round);

  // Dispatch the command to accelerator
  RcsExecute(&inst);
  // RcsWaitfinish();

  DEBUG_DUMP_F32_DATA(dst, 10, "__INT32_FP32");
}
