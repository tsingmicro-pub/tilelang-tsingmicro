// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#include "tx81_run.h"

void __AtomicBarrierOut() {
#ifdef USE_SIM_MODE
#else
  atomic_barrier_out();

#endif
}
