// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#include "op_gelu.h"

void __GeluNone(uint64_t *src, uint64_t *dst, uint32_t elem_count,
                uint16_t fmt) {

  op_gelu_none(src, dst, elem_count, (Data_Format)fmt);
}
