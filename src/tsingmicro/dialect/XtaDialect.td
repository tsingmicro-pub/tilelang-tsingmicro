// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- XtaDialect.td - xta dialect base --------------*- tablegen -*-===//
//
// Defines xta (X-form Tensor Accelerator), TileLang's backend-neutral
// tile-level MLIR dialect.
//
//===----------------------------------------------------------------------===//

#ifndef XTA_DIALECT
#define XTA_DIALECT

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"

def Xta_Dialect : Dialect {
  let name = "xta";
  let cppNamespace = "::mlir::xta";
  let summary = "Backend-neutral tile-level IR emitted by TileLang";
  let description = [{
    xta stands for X-form Tensor Accelerator: TileLang's core abstraction is
    applying layout transforms and pipeline schedules to tiles (tensor
    locals). The xta dialect is the MLIR interface layer for that abstraction.
    It represents tile-level operations at memref level and carries the
    scheduling intent that TileLang has already decided: memory space, layout,
    broadcast kind, accumulation, epilogue, and pipeline stage.

    The name is deliberately distinct from the TileLang project name so that
    this layer does not read as an official core dialect. Vendor-specific
    encodings do not belong here. Each backend lowers the dialect to its own
    instruction IR, for example xta -> tx81 for the TsingMicro TX81 target.
  }];
  let useDefaultAttributePrinterParser = 1;
}

class Xta_Op<string mnemonic, list<Trait> traits = []>
    : Op<Xta_Dialect, mnemonic, traits>;

class Xta_Attr<string name, string attrMnemonic, list<Trait> traits = []>
    : AttrDef<Xta_Dialect, name, traits> {
  let mnemonic = attrMnemonic;
}

#endif // XTA_DIALECT
