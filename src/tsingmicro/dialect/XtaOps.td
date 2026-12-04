// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- XtaOps.td - xta dialect operations --------*- tablegen -*-===//
//
// Tile-level operations shared by all TileLang backends.
//
//===----------------------------------------------------------------------===//

#ifndef XTA_OPS
#define XTA_OPS

include "XtaDialect.td"
include "XtaAttrs.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Xta_ProgramIdOp : Xta_Op<"program_id", [Pure]> {
  let summary = "Program id of the current launch instance";
  let description = [{
    Returns the program id along one launch axis. Backends map this to their
    own program or block id primitive.
  }];
  let arguments = (ins I32Attr:$axis);
  let results = (outs I32:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
  let hasVerifier = 1;
}

def Xta_AllocOp : Xta_Op<"alloc", [Pure]> {
  let summary = "Allocate a tile buffer";
  let description = [{
    Allocates a tile buffer with an optional memory space, alignment, and
    layout intent. The result type carries the shape and element type.
  }];
  let arguments = (ins OptionalAttr<Xta_MemorySpace>:$memory_space,
                        OptionalAttr<I64Attr>:$alignment,
                        OptionalAttr<Xta_LayoutAttr>:$layout);
  let results = (outs AnyMemRef:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
  let hasVerifier = 1;
}

def Xta_SyncOp : Xta_Op<"sync"> {
  let summary = "Synchronize tile work";
  let description = [{
    A backend-neutral tile synchronization point. Each backend lowers it to
    its native barrier, fence, or wait primitive. A scope attribute can be
    added when a backend needs to distinguish tile, block, device, or pipeline
    synchronization.
  }];
  let assemblyFormat = "attr-dict";
}

def Xta_CopyOp : Xta_Op<"copy"> {
  let summary = "Copy between tile buffers";
  let description = [{
    Copies a tile between two memrefs. The source and destination memory
    spaces determine whether the backend emits a DMA transfer or a local copy.
  }];
  let arguments = (ins AnyMemRef:$src,
                        AnyMemRef:$dst,
                        OptionalAttr<Xta_LayoutAttr>:$layout);
  let assemblyFormat = "$src `,` $dst attr-dict `:` type($src) `to` type($dst)";
  let hasVerifier = 1;
}

def Xta_CopyRegionOp : Xta_Op<"copy_region"> {
  let summary = "Copy a strided region between a buffer and a contiguous tile";
  let description = [{
    Copies `extents` elements starting at the flat element offsets
    `src_offset` / `dst_offset`. One side is a contiguous tile in the layout
    implied by `extents` (the SPM tile), the other side is a region of a
    row-major buffer whose element strides are `src_strides` / `dst_strides`.
    The lowering emits one strided DMA descriptor, so a tiled GEMM can stage
    `A[by*block_M, k*block_K]` and store `C[by*block_M, bx*block_N]` without
    splitting the transfer into per-row copies.

    The side that is contiguous must have strides equal to the row-major
    strides of `extents`; the other side carries the buffer's own strides.
    Unlike `copy`, which moves whole buffers, this op carries an explicit start
    offset per side, so it expresses `A[by*block_M, k*block_K]`.
  }];
  let arguments = (ins AnyMemRef:$src,
                        AnyMemRef:$dst,
                        I64:$src_offset,
                        I64:$dst_offset,
                        DenseI64ArrayAttr:$extents,
                        DenseI64ArrayAttr:$src_strides,
                        DenseI64ArrayAttr:$dst_strides,
                        OptionalAttr<Xta_LayoutAttr>:$layout);
  let assemblyFormat =
      "$src `,` $dst `,` $src_offset `,` $dst_offset attr-dict `:` type($src) `,` type($dst) `,` type($src_offset) `,` type($dst_offset)";
  let hasVerifier = 1;
}

def Xta_Copy1dOp : Xta_Op<"copy_1d"> {
  let summary = "Copy a run-time number of contiguous elements";
  let description = [{
    Copies `count` contiguous elements from `src_offset` / `dst_offset` (flat
    element offsets) in `src` / `dst`. Unlike `copy`, the element count is an
    SSA value, so a partial tail tile can be moved without overrunning the
    buffer: the caller passes `min(tile, remaining)`. Both sides must be
    contiguous; one side is SPM and the other is a global region of a row-major
    buffer. `count` is i32, matching the DMA descriptors.
  }];
  let arguments = (ins AnyMemRef:$src,
                        AnyMemRef:$dst,
                        I64:$src_offset,
                        I64:$dst_offset,
                        I32:$count,
                        OptionalAttr<Xta_LayoutAttr>:$layout);
  let assemblyFormat =
      "$src `,` $dst `,` $src_offset `,` $dst_offset `,` $count attr-dict `:` type($src) `,` type($dst) `,` type($src_offset) `,` type($dst_offset) `,` type($count)";
  let hasVerifier = 1;
}

def Xta_LoadScalarOp : Xta_Op<"load_scalar"> {
  let summary = "Read one integer element into a scalar";
  let description = [{
    Loads element `offset` of `src` on the RISC-V CPU and returns it as i64.
    A value that a kernel only learns at run time (a varlen segment boundary,
    for example) can then bound a loop or a condition. `shared` marks an SPM
    source, whose range is invalidated before the load (K28); a global source
    is a plain DDR read.
  }];
  let arguments = (ins AnyMemRef:$src,
                        I64:$offset,
                        BoolAttr:$shared);
  let results = (outs I64:$result);
  let assemblyFormat = "$src `,` $offset attr-dict `:` type($src) `,` type($offset) `->` type($result)";
  let hasVerifier = 1;
}

def Xta_FillOp : Xta_Op<"fill"> {
  let summary = "Fill a tile buffer with a scalar value";
  let description = [{
    Fills the destination buffer with a scalar value of the buffer's element
    type. The backend lowers this to its native fill operation.
  }];
  let arguments = (ins AnyMemRef:$dst, AnyType:$value);
  let assemblyFormat = "$dst `,` $value attr-dict `:` type($dst) `,` type($value)";
  let hasVerifier = 1;
}

def Xta_ElementwiseOp : Xta_Op<"elementwise"> {
  let summary = "Elementwise binary operation on tile buffers";
  let description = [{
    Applies one binary arithmetic operation element-wise. The inputs are
    buffers, or one buffer plus a scalar `value` attribute for scalar
    broadcast. The `broadcast` attribute records whether a second buffer is
    full-shape, an outer broadcast, an inner broadcast, or a general
    broadcast whose operand occupies the output axes listed in `axes`.
  }];
  let arguments = (ins Variadic<AnyMemRef>:$inputs,
                        AnyMemRef:$output,
                        Xta_ElementwiseKindAttr:$op,
                        OptionalAttr<Xta_BroadcastKind>:$broadcast,
                        OptionalAttr<AnyAttr>:$value,
                        OptionalAttr<DenseI64ArrayAttr>:$axes);
  let assemblyFormat = "`ins` `(` $inputs `)` `,` $output attr-dict `:` type($inputs) `->` type($output)";
  let hasVerifier = 1;
}

def Xta_UnaryOp : Xta_Op<"unary"> {
  let summary = "Elementwise unary operation on a tile buffer";
  let description = [{
    Applies one unary arithmetic operation element-wise. Input and output have
    the same shape and a floating-point element type; vector unary operations
    have no broadcast form.
  }];
  let arguments = (ins AnyMemRef:$input,
                        AnyMemRef:$output,
                        Xta_UnaryKindAttr:$op);
  let assemblyFormat = "$input `,` $output attr-dict `:` type($input) `->` type($output)";
  let hasVerifier = 1;
}

def Xta_ReduceOp : Xta_Op<"reduce"> {
  let summary = "Reduce a tile buffer along one axis";
  let description = [{
    Reduces the source buffer along `axis` and writes the result to the
    destination buffer. The destination has the source shape with the reduced
    axis removed (a 1-D source reduces to a one-element destination). Only
    full-buffer, overwrite (clear) reductions are supported.
  }];
  let arguments = (ins AnyMemRef:$src,
                        AnyMemRef:$dst,
                        Xta_ReduceKindAttr:$kind,
                        I32Attr:$axis);
  let assemblyFormat = "$src `,` $dst attr-dict `:` type($src) `,` type($dst)";
  let hasVerifier = 1;
}

def Xta_PadOp : Xta_Op<"pad"> {
  let summary = "Change the innermost lane width of a tile buffer";
  let description = [{
    Views the source as `lanes` rows of `inner` elements, where
    `lanes = numel(src) / inner`, and writes the destination as the same
    number of rows of `numel(dst) / lanes` elements. A wider destination pads
    each row: the whole destination is first filled with `fill` and the source
    elements are then copied at the row start. A narrower destination crops
    each row. The destination may have any rank; only the row width and the
    row count have to agree.

    The reduce lowering uses this to give an engine reduce a tier-sized
    trailing extent (padding) and to remove the padded lanes afterwards
    (cropping).
  }];
  let arguments = (ins AnyMemRef:$src,
                        AnyMemRef:$dst,
                        I64Attr:$inner,
                        OptionalAttr<AnyAttr>:$fill);
  let assemblyFormat = "$src `,` $dst attr-dict `:` type($src) `to` type($dst)";
  let hasVerifier = 1;
}

def Xta_CumsumOp : Xta_Op<"cumsum"> {
  let summary = "Inclusive cumulative sum along the innermost axis";
  let description = [{
    Computes the inclusive prefix sum of the source along its innermost axis,
    or the suffix sum when `reverse` is non-zero. The destination may alias the
    source. Only the last axis is supported.
  }];
  let arguments = (ins AnyMemRef:$src,
                        AnyMemRef:$dst,
                        I32Attr:$axis,
                        I32Attr:$reverse);
  let assemblyFormat = "$src `,` $dst attr-dict `:` type($src) `,` type($dst)";
  let hasVerifier = 1;
}

def Xta_GemmOp : Xta_Op<"gemm"> {
  let summary = "Tile-level matrix multiply accumulate";
  let description = [{
    Computes ``dst = op(A) * op(B)`` (optionally accumulating into ``dst``)
    for tile buffers. ``m``, ``n``, and ``k`` are the logical GEMM dimensions;
    without transposes A is ``MxK``, B is ``KxN``, and C is ``MxN``. When
    ``accumulate`` is false the operation overwrites ``dst``; when it is true
    it reads the previous ``dst`` and adds the new product, matching the
    TileLang ``clear_accum=False`` semantics. The TX81 subset requires static
    f16/bf16 inputs, an f32 accumulator, whole-buffer SPM operands, and
    power-of-two M in ``[4, 256]`` with N and K in ``[4, 1024]``. M is a
    non-channel axis, so it has no alignment constraint and needs no relayout.
    The N and K upper bound keeps the blocked channel layout at most CX = 16
    blocks of 64; per-tile SPM capacity rejects combinations that do not fit.
    All four transpose combinations are supported. Each operand whose own
    channel extent (A: K or M, B: N or K, C: N) exceeds 64 is re-laid through
    channel normalization, and C is dechannel-normalized when N > 64.
  }];
  let arguments = (ins AnyMemRef:$src_a,
                        AnyMemRef:$src_b,
                        AnyMemRef:$dst,
                        I64Attr:$m,
                        I64Attr:$n,
                        I64Attr:$k,
                        BoolAttr:$transpose_a,
                        BoolAttr:$transpose_b,
                        BoolAttr:$accumulate,
                        // A K-loop chain keeps the blocked C scratch across
                        // iterations: only the first GEMM seeds it from the
                        // row-major accumulator (c_prime) and only the last one
                        // dechannel-normalizes it back (c_drain). Absent means
                        // true, i.e. the single-GEMM behaviour.
                        OptionalAttr<BoolAttr>:$c_prime,
                        OptionalAttr<BoolAttr>:$c_drain);
  let assemblyFormat = "$src_a `,` $src_b `,` $dst attr-dict `:` type($src_a) `,` type($src_b) `,` type($dst)";
  let hasVerifier = 1;
}

def Xta_AtomicOp : Xta_Op<"atomic"> {
  let summary = "Tile-region read-modify-write against a global buffer";
  let description = [{
    Atomically combines a tile buffer into a global destination. The TX81
    lowering brackets the DDR read, SPM update, and DDR write with the
    hardware atomic barriers so cooperating tiles cannot interleave.
  }];
  let arguments = (ins AnyMemRef:$src,
                        AnyMemRef:$dst,
                        Xta_AtomicKindAttr:$kind);
  let assemblyFormat = "$src `,` $dst attr-dict `:` type($src) `,` type($dst)";
  let hasVerifier = 1;
}


def Xta_YieldOp : Xta_Op<"yield", [Pure, Terminator, HasParent<"LoopOp">]> {
  let summary = "Terminates an xta.loop body";
  let assemblyFormat = "attr-dict";
}

def Xta_LoopOp : Xta_Op<"loop", [SingleBlock, RecursiveMemoryEffects]> {
  let summary = "Serial loop with a run-time trip count";
  let description = [{
    Runs the body `upper` times (from zero, step one) keeping the induction
    variable in a block argument. A constant trip count is unrolled by the
    emitter instead; this op exists for a bound that is only known at run time,
    such as an integer kernel parameter or `ceil(n / tile)`. The body is a
    single block `^bb0(%i: i64)` ended by `xta.yield`.

    The lowering turns the op into `scf.for`; the final pipeline converts that
    to `cf` and `llvm` branches. All state crosses iterations through tile
    buffers, so the loop carries no SSA results.
  }];

  let arguments = (ins I64:$upper);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$upper attr-dict `:` type($upper) $body";
  let hasVerifier = 1;
  let skipDefaultBuilders = 1;
  let builders = [OpBuilder<(ins "::mlir::Value":$upper)>];
}

def Xta_SelectOp : Xta_Op<"select"> {
  let summary = "Per-lane select of two tile buffers";
  let description = [{
    Writes the true buffer where the condition is nonzero and the false buffer
    elsewhere. All four operands are whole f32 tile buffers of the same static
    shape; the condition holds 1.0 for true and 0.0 for false (the mask a
    comparison writes). The <PII:product_2:硬件型号编码> lowering copies the false buffer into the
    destination and then runs one masked data move from the true buffer, which
    is exact for NaN and infinities because the unselected lane is never read.
  }];
  let arguments = (ins AnyMemRef:$condition,
                        AnyMemRef:$true_value,
                        AnyMemRef:$false_value,
                        AnyMemRef:$output);
  let assemblyFormat = "$condition `,` $true_value `,` $false_value `,` $output attr-dict `:` type($condition) `,` type($true_value) `,` type($false_value) `,` type($output)";
  let hasVerifier = 1;
}

#endif // XTA_OPS
