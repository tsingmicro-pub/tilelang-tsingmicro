// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- XtaAttrs.td - xta dialect attributes ------*- tablegen -*-===//
//
// Attributes shared by the TileLang tile-level IR.
//
//===----------------------------------------------------------------------===//

#ifndef XTA_ATTRS
#define XTA_ATTRS

include "XtaDialect.td"

def Xta_MemorySpace : I32EnumAttr<
    "MemorySpace", "TileLang memory space",
    [I32EnumAttrCase<"Global", 0, "global">,
     I32EnumAttrCase<"Shared", 1, "shared">,
     I32EnumAttrCase<"Local", 2, "local">,
     I32EnumAttrCase<"Register", 3, "register">]> {
  let cppNamespace = "::mlir::xta";
}


def Xta_BroadcastKind : I32EnumAttr<
    "BroadcastKind", "TileLang elementwise broadcast kind",
    [I32EnumAttrCase<"None", 0, "none">,
     I32EnumAttrCase<"Outer", 1, "outer">,
     I32EnumAttrCase<"Inner", 2, "inner">,
     I32EnumAttrCase<"Scalar", 3, "scalar">,
     I32EnumAttrCase<"Axes", 4, "axes">]> {
  let cppNamespace = "::mlir::xta";
}


def Xta_ElementwiseKindAttr : I32EnumAttr<
    "ElementwiseKind", "TileLang elementwise operation",
    [I32EnumAttrCase<"Add", 0, "add">,
     I32EnumAttrCase<"Sub", 1, "sub">,
     I32EnumAttrCase<"Mul", 2, "mul">,
     I32EnumAttrCase<"Div", 3, "div">,
     I32EnumAttrCase<"Max", 4, "max">,
     I32EnumAttrCase<"Min", 5, "min">,
     // Comparisons write a numeric mask: 1.0 for true and 0.0 for false in
     // the output element type (which must be f32). The hardware relation
     // instructions give no documented boolean byte encoding, so the value
     // form is used and the caller narrows or requantizes it.
     I32EnumAttrCase<"Eq", 6, "eq">,
     I32EnumAttrCase<"Ne", 7, "ne">,
     I32EnumAttrCase<"Lt", 8, "lt">,
     I32EnumAttrCase<"Le", 9, "le">,
     I32EnumAttrCase<"Gt", 10, "gt">,
     I32EnumAttrCase<"Ge", 11, "ge">]> {
  let cppNamespace = "::mlir::xta";
}


def Xta_UnaryKindAttr : I32EnumAttr<
    "UnaryKind", "TileLang unary operation",
    [I32EnumAttrCase<"Abs", 0, "abs">,
     I32EnumAttrCase<"Sqrt", 1, "sqrt">,
     I32EnumAttrCase<"Rsqrt", 2, "rsqrt">,
     I32EnumAttrCase<"Exp", 3, "exp">,
     I32EnumAttrCase<"Exp2", 4, "exp2">,
     I32EnumAttrCase<"Log2", 5, "log2">,
     I32EnumAttrCase<"Ln", 6, "ln">,
     I32EnumAttrCase<"Tanh", 7, "tanh">,
     I32EnumAttrCase<"Neg", 8, "neg">,
     I32EnumAttrCase<"Recip", 9, "recip">,
     I32EnumAttrCase<"Sigmoid", 10, "sigmoid">,
     I32EnumAttrCase<"Sin", 11, "sin">,
     I32EnumAttrCase<"Cos", 12, "cos">,
     // Erf runs as a scalar CPU loop over the SPM tile (the CRT table-based
     // implementation), not on the vector engine.
     I32EnumAttrCase<"Erf", 13, "erf">,
     // Rounding kinds lower to one f32->int32 conversion (with the matching
     // RND_MODE) plus an int32->f32 conversion.
     I32EnumAttrCase<"Floor", 14, "floor">,
     I32EnumAttrCase<"Ceil", 15, "ceil">,
     I32EnumAttrCase<"Trunc", 16, "trunc">,
     I32EnumAttrCase<"Round", 17, "round">]> {
  let cppNamespace = "::mlir::xta";
}


def Xta_ReduceKindAttr : I32EnumAttr<
    "ReduceKind", "TileLang reduce operation",
    [I32EnumAttrCase<"Sum", 0, "sum">,
     I32EnumAttrCase<"Avg", 1, "avg">,
     I32EnumAttrCase<"Max", 2, "max">,
     I32EnumAttrCase<"Min", 3, "min">,
     I32EnumAttrCase<"Mul", 4, "mul">]> {
  let cppNamespace = "::mlir::xta";
}


def Xta_AtomicKindAttr : I32EnumAttr<
    "AtomicKind", "TileLang atomic operation",
    [I32EnumAttrCase<"Add", 0, "add">,
     I32EnumAttrCase<"Min", 1, "min">,
     I32EnumAttrCase<"Max", 2, "max">,
     I32EnumAttrCase<"Mul", 3, "mul">]> {
  let cppNamespace = "::mlir::xta";
}


def Xta_EpilogueKind : I32EnumAttr<
    "EpilogueKind", "TileLang GEMM epilogue kind",
    [I32EnumAttrCase<"None", 0, "none">,
     I32EnumAttrCase<"Relu", 1, "relu">,
     I32EnumAttrCase<"Bias", 2, "bias">,
     I32EnumAttrCase<"Scale", 3, "scale">]> {
  let cppNamespace = "::mlir::xta";
}


def Xta_LayoutAttr : Xta_Attr<"Layout", "layout"> {
  let summary = "TileLang buffer layout intent";
  let description = [{
    A layout intent carried from TileLang layout inference. The first version
    records only the layout kind; shape, padding, and swizzle parameters are
    added when the SPM allocation pass starts consuming them.
  }];
  let parameters = (ins "StringAttr":$kind);
  let assemblyFormat = "`<` $kind `>`";
}

#endif // XTA_ATTRS
