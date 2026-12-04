// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#include "tx81_run.h"

// Drop stale RISC-V data-cache lines for an SPM range before the CPU reads
// values an engine wrote (the outer-broadcast elementwise lowering, K78).
// The lowering loads from the raw SPM address, so invalidate that address;
// applying the mapping offset here would target a different alias.
void __SpmInvalidate(uint64_t addr, uint32_t bytes) {
  csi_dcache_invalid_range((unsigned long *)addr, bytes);
}
