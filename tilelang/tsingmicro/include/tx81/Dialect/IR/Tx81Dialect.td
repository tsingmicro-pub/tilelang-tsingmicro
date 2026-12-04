// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- Tx81Dialect.td - Minimal TX81 instruction dialect ----*- tablegen -*-===//
//
// Only the operations needed by T1 are defined here. Add new ops when a test
// requires them.
//
//===----------------------------------------------------------------------===//

#ifndef TX81_DIALECT
#define TX81_DIALECT

include "mlir/IR/OpBase.td"

def Tx81_Dialect : Dialect {
  let name = "tx81";
  let cppNamespace = "::mlir::tx81";
  let summary = "Minimal TX81 instruction dialect";
  let description = [{
    The tx81 dialect is the instruction layer below the backend-neutral
    xta dialect. T1 defines only barrier, memset, memcpy, rdma1d, wdma1d,
    and program_id. Each operation maps directly to a TX81 CRT symbol.
  }];
}

class Tx81_Op<string mnemonic, list<Trait> traits = []>
    : Op<Tx81_Dialect, mnemonic, traits>;

#endif // TX81_DIALECT
