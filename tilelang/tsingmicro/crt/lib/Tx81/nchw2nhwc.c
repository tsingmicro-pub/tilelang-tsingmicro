// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#include "tx81_run.h"

void __Nchw2nhwc(uint64_t *src, uint64_t *dst, int32_t *src_shape,
                 int32_t *dst_shape, uint16_t fmt) {

  // Create command buffer.
  RcsDataMove *cmd = g_intrinsic()->datamove_pointer;
  RcsDataMoveInstr inst = {I_CGRA,
                           {
                               0,
                           },
                           {
                               0,
                           }};

  Data_Shape shape1 = {src_shape[0], src_shape[1], src_shape[2], src_shape[3]};
  Data_Shape shape2 = {dst_shape[0], dst_shape[1], dst_shape[2], dst_shape[3]};
  cmd->Nchw2nhwc(&inst, (uint64_t)src, shape1, (uint64_t)dst, shape2,
                 (Data_Format)fmt);

  // Dispatch the command to accelerator
  RcsExecute(&inst);
}
