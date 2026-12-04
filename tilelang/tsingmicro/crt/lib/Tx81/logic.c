// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#include "tx81_run.h"

void __AndVV(uint64_t *src0, uint64_t *src1, uint64_t *dst, uint32_t elem_count,
             uint16_t fmt) {

  // Create command buffer.
  RcsLogic *cmd = g_intrinsic()->logic_pointer;
  RcsLogicInstr inst = {I_CGRA,
                        {
                            0,
                        },
                        {
                            0,
                        }};

  cmd->AndVV(&inst, (uint64_t)src0, (uint64_t)src1, (uint64_t)dst, elem_count,
             (Data_Format)fmt);

  // Dispatch the command to accelerator
  RcsExecute(&inst);
}

void __OrVV(uint64_t *src0, uint64_t *src1, uint64_t *dst, uint32_t elem_count,
            uint16_t fmt) {

  // Create command buffer.
  RcsLogic *cmd = g_intrinsic()->logic_pointer;
  RcsLogicInstr inst = {I_CGRA,
                        {
                            0,
                        },
                        {
                            0,
                        }};

  cmd->OrVV(&inst, (uint64_t)src0, (uint64_t)src1, (uint64_t)dst, elem_count,
            (Data_Format)fmt);

  // Dispatch the command to accelerator
  RcsExecute(&inst);
}

void __XorVV(uint64_t *src0, uint64_t *src1, uint64_t *dst, uint32_t elem_count,
             uint16_t fmt) {

  // Create command buffer.
  RcsLogic *cmd = g_intrinsic()->logic_pointer;
  RcsLogicInstr inst = {I_CGRA,
                        {
                            0,
                        },
                        {
                            0,
                        }};

  cmd->XorVV(&inst, (uint64_t)src0, (uint64_t)src1, (uint64_t)dst, elem_count,
             (Data_Format)fmt);

  // Dispatch the command to accelerator
  RcsExecute(&inst);
}

void __BoolNotV(uint64_t *src, uint64_t *dst, uint32_t elem_count) {

  // Create command buffer.
  RcsLogic *cmd = g_intrinsic()->logic_pointer;
  RcsLogicInstr inst = {I_CGRA,
                        {
                            0,
                        },
                        {
                            0,
                        }};

  cmd->BoolNotV(&inst, (uint64_t)src, (uint64_t)dst, elem_count);

  // Dispatch the command to accelerator
  RcsExecute(&inst);
  RcsWaitfinish();
}

void __BoolAndV(uint64_t *src0, uint64_t *src1, uint64_t *dst,
                uint32_t elem_count) {

  // Create command buffer.
  RcsLogic *cmd = g_intrinsic()->logic_pointer;
  RcsLogicInstr inst = {I_CGRA,
                        {
                            0,
                        },
                        {
                            0,
                        }};

  cmd->BoolAndV(&inst, (uint64_t)src0, (uint64_t)src1, (uint64_t)dst,
                elem_count);

  // Dispatch the command to accelerator
  RcsExecute(&inst);
  // RcsWaitfinish();
}

void __BoolOrV(uint64_t *src0, uint64_t *src1, uint64_t *dst,
               uint32_t elem_count) {

  // Create command buffer.
  RcsLogic *cmd = g_intrinsic()->logic_pointer;
  RcsLogicInstr inst = {I_CGRA,
                        {
                            0,
                        },
                        {
                            0,
                        }};

  cmd->BoolOrV(&inst, (uint64_t)src0, (uint64_t)src1, (uint64_t)dst,
               elem_count);

  // Dispatch the command to accelerator
  RcsExecute(&inst);
  // RcsWaitfinish();
}

void __BoolXorV(uint64_t *src0, uint64_t *src1, uint64_t *dst,
                uint32_t elem_count) {

  // Create command buffer.
  RcsLogic *cmd = g_intrinsic()->logic_pointer;
  RcsLogicInstr inst = {I_CGRA,
                        {
                            0,
                        },
                        {
                            0,
                        }};

  cmd->BoolXorV(&inst, (uint64_t)src0, (uint64_t)src1, (uint64_t)dst,
                elem_count);

  // Dispatch the command to accelerator
  RcsExecute(&inst);
  // RcsWaitfinish();
}
