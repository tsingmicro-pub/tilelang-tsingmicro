# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Isolated emitter worker (K29).

Reads an IRModule JSON from stdin, emits ``xta`` for its single device
function, and writes the text to ``argv[1]``. A native crash in the MLIR
builder only terminates this process; the parent reports it as an error.
"""

from __future__ import annotations

import sys
from pathlib import Path

from tvm import ir as tvm_ir


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: worker.py OUTPUT", file=sys.stderr)
        return 2
    module = tvm_ir.load_json(sys.stdin.read())
    functions = list(module.functions.values())
    if len(functions) != 1:
        print(f"expected one device function, got {len(functions)}", file=sys.stderr)
        return 2
    # Use the in-process emitter: emit_prim_func would re-enter the isolation
    # branch because the worker inherits TILELANG_TSM_ISOLATE.
    from tilelang.tsingmicro.emit.emitter import XtaEmitter

    Path(sys.argv[1]).write_text(XtaEmitter().emit(functions[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
