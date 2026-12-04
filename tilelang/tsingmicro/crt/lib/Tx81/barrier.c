// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#include "tx81_run.h"
#include <stdint.h>

// Full-cluster barrier: synchronizes all tiles on the chip.
void __Barrier() { RcsWaitfinish(); }

// Subgroup barrier: synchronizes a subset of tiles identified by
// `physical_ids`.  For the MVP this conservatively falls back to a
// full-cluster barrier.
void __BarrierSubgroup(const uint32_t *physical_ids, uint32_t count) {
  (void)physical_ids;
  (void)count;

  RcsWaitfinish();
}
