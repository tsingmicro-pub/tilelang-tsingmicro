// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#include "tx81_run.h"

void __MaskMove(uint64_t *src, uint64_t *target, uint32_t elem_count,
                uint64_t *mask, int32_t fmt) {

  RcsMaskDataMove *move = g_intrinsic()->maskdatamove_pointer;
  RcsMaskDataMoveInstr inst = {I_CGRA,
                               {
                                   0,
                               },
                               {
                                   0,
                               }};

  move->MaskMove(&inst, (uint64_t)src, (uint64_t)mask, (uint64_t)target,
                 elem_count, (Data_Format)fmt);

  RcsExecute(&inst);
}
