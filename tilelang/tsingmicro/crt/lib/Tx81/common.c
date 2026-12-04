// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

#include "tx81_run.h"

// WORKAROUND for undefined symbols in libkcorert.a
int main(int argc, char **argv) { return 0; }

int get_app_version() { return 1; }

int nvram_get_val() { return 1; }
