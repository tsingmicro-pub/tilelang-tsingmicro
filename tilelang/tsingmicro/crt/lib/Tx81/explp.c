// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#include "tx81_run.h"

void __Explp(uint64_t *src, uint64_t *dst, uint32_t elem_count, uint16_t fmt) {

  // Create command buffer.
  RcsTranscendental *cmd = g_intrinsic()->transcendental_pointer;
  RcsTranscendentalInstr inst = {I_CGRA,
                                 {
                                     0,
                                 },
                                 {
                                     0,
                                 }};

  cmd->Explp(&inst, (uint64_t)src, (uint64_t)dst, elem_count, (Data_Format)fmt);

  // Dispatch the command to accelerator
  RcsExecute(&inst);
}
