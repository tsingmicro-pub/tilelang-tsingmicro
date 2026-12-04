// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#include "tx81_run.h"

void __ArgMin(uint64_t *src, uint64_t *imm, uint64_t *dst0, uint64_t *dst1,
              uint32_t elem_count, uint16_t fmt) {

  volatile void *min_val =
      (volatile void *)get_spm_memory_mapping((uint64_t)dst0);
  volatile void *min_idx =
      (volatile void *)get_spm_memory_mapping((uint64_t)dst1);
  // Create command buffer.
  if (elem_count == 1) {
    volatile void *src_data =
        (volatile void *)get_spm_memory_mapping((uint64_t)src);
    *(uint32_t *)min_idx = 0;
    switch (fmt) {
    case Fmt_FP16:
    case Fmt_BF16:
      *(uint16_t *)min_val = *(uint16_t *)src_data;
      break;
    case Fmt_FP32:
    case Fmt_TF32:
      *(uint32_t *)min_val = *(uint32_t *)src_data;
      break;
    default:
      assert(0 && "ArgMax: Unsupport dtype");
    }
    return;
  }
  RcsPeripheral *cmd = g_intrinsic()->peripheral_pointer;
  RcsPeripheralInstr inst = {I_CGRA,
                             {
                                 0,
                             },
                             {
                                 0,
                             }};
  ;

  cmd->ArgMin(&inst, (uint64_t)src, elem_count, (Data_Format)fmt);

  // Dispatch the command to accelerator
  RcsExecute(&inst);

  RcsWaitfinish();

  switch (fmt) {
  case Fmt_FP16:
  case Fmt_BF16:
    *(uint16_t *)min_val = *(uint16_t *)&inst.param.wb_data0;
    break;
  case Fmt_FP32:
  case Fmt_TF32:
    *(uint32_t *)min_val = *(uint32_t *)&inst.param.wb_data0;
    break;
  default:
    assert(0 && "ArgMin: Unsupport dtype");
  }

  *(uint32_t *)min_idx = *(uint32_t *)&inst.param.wb_data1;

  RcsLogic *logic_cmd = g_intrinsic()->logic_pointer;
  RcsLogicInstr logic_inst = {I_CGRA,
                              {
                                  0,
                              },
                              {
                                  0,
                              }};

  logic_cmd->XorVV(&logic_inst, (uint64_t)src, (uint64_t)src, (uint64_t)imm,
                   elem_count, (Data_Format)fmt);
  RcsExecute(&logic_inst);

  // Dispatch the command to accelerator
  RcsWaitfinish();
}
