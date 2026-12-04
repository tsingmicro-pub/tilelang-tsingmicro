// Copyright (c) 2026 TsingMicro Tech. All rights reserved.
//
// SPDX-License-Identifier: MIT

//===- Tx81Ops.td - Minimal TX81 operations ----------------*- tablegen -*-===//
//
// T1 operation set. Addresses are i64 SPM/DDR addresses; counts, formats, and
// program ids are i32. No custom pointer or tile types are defined.
//
//===----------------------------------------------------------------------===//

#ifndef TX81_OPS
#define TX81_OPS

include "Tx81Dialect.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Tx81_BarrierOp : Tx81_Op<"barrier"> {
  let summary = "TX81 tile barrier";
  let assemblyFormat = "attr-dict";
}

def Tx81_MemsetOp : Tx81_Op<"memset"> {
  let summary = "Fill a contiguous TX81 buffer";
  let arguments = (ins I64:$dst, I32:$value, I32:$count, I32Attr:$fmt);
  let assemblyFormat =
      "$dst `,` $value `,` $count attr-dict `:` type($dst) `,` type($value) `,` type($count)";
}

def Tx81_MemcpyOp : Tx81_Op<"memcpy"> {
  let summary = "Copy between two contiguous TX81 buffers";
  let arguments = (ins I64:$src, I64:$dst, I32:$count, I32Attr:$fmt);
  let assemblyFormat =
      "$src `,` $dst `,` $count attr-dict `:` type($src) `,` type($dst) `,` type($count)";
}

// Moves the lanes whose mask element is nonzero; the other destination lanes
// keep their previous value. The mask is a per-lane 0/1 buffer in `fmt`
// (produced either by a relation or by bit2fp), so a select is one memcpy of
// the false value followed by this masked move.
def Tx81_MaskMoveOp : Tx81_Op<"mask_move"> {
  let summary = "Copy the lanes selected by a per-lane mask";
  let arguments = (ins I64:$src, I64:$target, I32:$count, I64:$mask,
                        I32Attr:$fmt);
  let assemblyFormat =
      "$src `,` $target `,` $count `,` $mask attr-dict `:` type($src) `,` type($target) `,` type($count) `,` type($mask)";
}

def Tx81_Rdma1dOp : Tx81_Op<"rdma1d"> {
  let summary = "Contiguous DDR to SPM transfer";
  let arguments = (ins I64:$src, I64:$dst, I32:$count, I32Attr:$fmt);
  let assemblyFormat =
      "$src `,` $dst `,` $count attr-dict `:` type($src) `,` type($dst) `,` type($count)";
}

def Tx81_Wdma1dOp : Tx81_Op<"wdma1d"> {
  let summary = "Contiguous SPM to DDR transfer";
  let arguments = (ins I64:$src, I64:$dst, I32:$count, I32Attr:$fmt);
  let assemblyFormat =
      "$src `,` $dst `,` $count attr-dict `:` type($src) `,` type($dst) `,` type($count)";
}

// A 4-D strided DMA descriptor: `count` elements per innermost run, advanced
// by three (stride, iteration) pairs. The CRT entry points are __Rdma4d and
// __Wdma4d; they take the innermost count first, then the outer pairs from the
// innermost out. A tiled GEMM uses one of these per staged tile row-block.
def Tx81_Rdma4dOp : Tx81_Op<"rdma4d"> {
  let summary = "Strided DDR to SPM transfer";
  let arguments = (ins I64:$src, I64:$dst, I32:$count, DenseI64ArrayAttr:$strides,
                        DenseI64ArrayAttr:$iterations, I32Attr:$fmt);
  let assemblyFormat =
      "$src `,` $dst `,` $count attr-dict `:` type($src) `,` type($dst) `,` type($count)";
}

def Tx81_Wdma4dOp : Tx81_Op<"wdma4d"> {
  let summary = "Strided SPM to DDR transfer";
  let arguments = (ins I64:$src, I64:$dst, I32:$count, DenseI64ArrayAttr:$strides,
                        DenseI64ArrayAttr:$iterations, I32Attr:$fmt);
  let assemblyFormat =
      "$src `,` $dst `,` $count attr-dict `:` type($src) `,` type($dst) `,` type($count)";
}

def Tx81_ProgramIdOp : Tx81_Op<"program_id"> {
  let summary = "Program id along one launch axis";
  let arguments = (ins I32Attr:$axis);
  let results = (outs I32:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
}

// The CT engine only does vector arithmetic in floating point. Integer
// elementwise is lowered as int -> f32, CT op, f32 -> int.
def Tx81_Int8ToFp32Op : Tx81_Op<"int8_fp32"> {
  let summary = "Convert a contiguous int8 vector to f32";
  let arguments = (ins I64:$src, I64:$dst, I32:$count, I32Attr:$zero_point);
  let assemblyFormat =
      "$src `,` $dst `,` $count attr-dict `:` type($src) `,` type($dst) `,` type($count)";
}

class Tx81_RoundConvertOp<string mnemonic> : Tx81_Op<mnemonic> {
  let arguments = (ins I64:$src, I64:$dst, I32:$count, I32Attr:$rnd);
  let assemblyFormat =
      "$src `,` $dst `,` $count attr-dict `:` type($src) `,` type($dst) `,` type($count)";
}

def Tx81_Int32ToFp32Op : Tx81_RoundConvertOp<"int32_fp32"> {
  let summary = "Convert a contiguous int32 vector to f32";
}
def Tx81_Fp32ToInt8Op : Tx81_RoundConvertOp<"fp32_int8"> {
  let summary = "Convert a contiguous f32 vector to int8";
}
def Tx81_Fp32ToInt32Op : Tx81_RoundConvertOp<"fp32_int32"> {
  let summary = "Convert a contiguous f32 vector to int32";
}
def Tx81_Fp32ToFp16Op : Tx81_RoundConvertOp<"fp32_fp16"> {
  let summary = "Convert a contiguous f32 vector to f16";
}
def Tx81_Fp32ToBf16Op : Tx81_RoundConvertOp<"fp32_bf16"> {
  let summary = "Convert a contiguous f32 vector to bf16";
}

// The narrow-float widening conversions take no rounding mode.
class Tx81_WidenConvertOp<string mnemonic> : Tx81_Op<mnemonic> {
  let arguments = (ins I64:$src, I64:$dst, I32:$count);
  let assemblyFormat =
      "$src `,` $dst `,` $count attr-dict `:` type($src) `,` type($dst) `,` type($count)";
}

def Tx81_Fp16ToFp32Op : Tx81_WidenConvertOp<"fp16_fp32"> {
  let summary = "Convert a contiguous f16 vector to f32";
}
def Tx81_Bf16ToFp32Op : Tx81_WidenConvertOp<"bf16_fp32"> {
  let summary = "Convert a contiguous bf16 vector to f32";
}

class Tx81_BinaryVVOp<string mnemonic> : Tx81_Op<mnemonic> {
  let arguments = (ins I64:$src0, I64:$src1, I64:$dst, I32:$count,
                        I32Attr:$fmt);
  let assemblyFormat =
      "$src0 `,` $src1 `,` $dst `,` $count attr-dict `:` type($src0) `,` type($src1) `,` type($dst) `,` type($count)";
}

def Tx81_AddVVOp : Tx81_BinaryVVOp<"addvv"> {
  let summary = "Add two contiguous vectors";
}
def Tx81_SubVVOp : Tx81_BinaryVVOp<"subvv"> {
  let summary = "Subtract two contiguous vectors";
}
def Tx81_MulVVOp : Tx81_BinaryVVOp<"mulvv"> {
  let summary = "Multiply two contiguous vectors";
}
def Tx81_DivVVOp : Tx81_BinaryVVOp<"divvv"> {
  let summary = "Divide two contiguous vectors";
}
def Tx81_MaxVVOp : Tx81_BinaryVVOp<"maxvv"> {
  let summary = "Element-wise maximum of two contiguous vectors";
}
def Tx81_MinVVOp : Tx81_BinaryVVOp<"minvv"> {
  let summary = "Element-wise minimum of two contiguous vectors";
}

class Tx81_BinaryVSOp<string mnemonic> : Tx81_Op<mnemonic> {
  let arguments = (ins I64:$src0, I32:$value, I64:$dst, I32:$count,
                        I32Attr:$fmt);
  let assemblyFormat =
      "$src0 `,` $value `,` $dst `,` $count attr-dict `:` type($src0) `,` type($value) `,` type($dst) `,` type($count)";
}

def Tx81_AddVSOp : Tx81_BinaryVSOp<"addvs"> {
  let summary = "Add a scalar to a contiguous vector";
}
def Tx81_SubVSOp : Tx81_BinaryVSOp<"subvs"> {
  let summary = "Subtract a scalar from a contiguous vector";
}
def Tx81_MulVSOp : Tx81_BinaryVSOp<"mulvs"> {
  let summary = "Multiply a contiguous vector by a scalar";
}
def Tx81_DivVSOp : Tx81_BinaryVSOp<"divvs"> {
  let summary = "Divide a contiguous vector by a scalar";
}
def Tx81_MaxVSOp : Tx81_BinaryVSOp<"maxvs"> {
  let summary = "Element-wise maximum of a vector and a scalar";
}
def Tx81_MinVSOp : Tx81_BinaryVSOp<"minvs"> {
  let summary = "Element-wise minimum of a vector and a scalar";
}

// Relation instructions write the comparison result as a numeric 1.0 / 0.0 in
// `fmt`. The CRT also exposes Bool-prefixed entries, but their mask encoding
// is not documented; the value form is what the backend lowers to.
class Tx81_RelationVVOp<string mnemonic> : Tx81_Op<mnemonic> {
  let arguments = (ins I64:$src0, I64:$src1, I64:$dst, I32:$count,
                        I32Attr:$fmt);
  let assemblyFormat =
      "$src0 `,` $src1 `,` $dst `,` $count attr-dict `:` type($src0) `,` type($src1) `,` type($dst) `,` type($count)";
}

def Tx81_EqVVOp : Tx81_RelationVVOp<"eqvv"> {
  let summary = "Element-wise equality of two contiguous vectors";
}
def Tx81_NeVVOp : Tx81_RelationVVOp<"nevv"> {
  let summary = "Element-wise inequality of two contiguous vectors";
}
def Tx81_LtVVOp : Tx81_RelationVVOp<"ltvv"> {
  let summary = "Element-wise less-than of two contiguous vectors";
}
def Tx81_LeVVOp : Tx81_RelationVVOp<"levv"> {
  let summary = "Element-wise less-or-equal of two contiguous vectors";
}
def Tx81_GtVVOp : Tx81_RelationVVOp<"gtvv"> {
  let summary = "Element-wise greater-than of two contiguous vectors";
}
def Tx81_GeVVOp : Tx81_RelationVVOp<"gevv"> {
  let summary = "Element-wise greater-or-equal of two contiguous vectors";
}

class Tx81_RelationVSOp<string mnemonic> : Tx81_Op<mnemonic> {
  let arguments = (ins I64:$src0, I32:$value, I64:$dst, I32:$count,
                        I32Attr:$fmt);
  let assemblyFormat =
      "$src0 `,` $value `,` $dst `,` $count attr-dict `:` type($src0) `,` type($value) `,` type($dst) `,` type($count)";
}

def Tx81_EqVSOp : Tx81_RelationVSOp<"eqvs"> {
  let summary = "Element-wise equality of a vector and a scalar";
}
def Tx81_NeVSOp : Tx81_RelationVSOp<"nevs"> {
  let summary = "Element-wise inequality of a vector and a scalar";
}
def Tx81_LtVSOp : Tx81_RelationVSOp<"ltvs"> {
  let summary = "Element-wise less-than of a vector and a scalar";
}
def Tx81_LeVSOp : Tx81_RelationVSOp<"levs"> {
  let summary = "Element-wise less-or-equal of a vector and a scalar";
}
def Tx81_GtVSOp : Tx81_RelationVSOp<"gtvs"> {
  let summary = "Element-wise greater-than of a vector and a scalar";
}
def Tx81_GeVSOp : Tx81_RelationVSOp<"gevs"> {
  let summary = "Element-wise greater-or-equal of a vector and a scalar";
}

class Tx81_UnaryVVOp<string mnemonic> : Tx81_Op<mnemonic> {
  let arguments = (ins I64:$src, I64:$dst, I32:$count, I32Attr:$fmt);
  let assemblyFormat =
      "$src `,` $dst `,` $count attr-dict `:` type($src) `,` type($dst) `,` type($count)";
}

def Tx81_AbsVVOp : Tx81_UnaryVVOp<"absvv"> {
  let summary = "Element-wise absolute value of a contiguous vector";
}
def Tx81_SqrtVVOp : Tx81_UnaryVVOp<"sqrtvv"> {
  let summary = "Element-wise square root of a contiguous vector";
}
def Tx81_RsqrtVVOp : Tx81_UnaryVVOp<"rsqrtvv"> {
  let summary = "Element-wise reciprocal square root of a contiguous vector";
}

// The transcendental and activation units share the vector-vector operand
// layout of the arithmetic unary operations; only the CRT entry differs.
def Tx81_ExpOp : Tx81_UnaryVVOp<"exp"> {
  let summary = "Element-wise natural exponential (transcendental unit)";
}
def Tx81_Exp2Op : Tx81_UnaryVVOp<"exp2"> {
  let summary = "Element-wise 2^x (transcendental unit)";
}
def Tx81_Log2Op : Tx81_UnaryVVOp<"log2"> {
  let summary = "Element-wise base-2 logarithm (transcendental unit)";
}
def Tx81_LnOp : Tx81_UnaryVVOp<"ln"> {
  let summary = "Element-wise natural logarithm (transcendental unit)";
}
def Tx81_TanhOp : Tx81_UnaryVVOp<"tanh"> {
  let summary = "Element-wise hyperbolic tangent (activation unit)";
}
def Tx81_SigmoidOp : Tx81_UnaryVVOp<"sigmoid"> {
  let summary = "Element-wise logistic sigmoid (activation unit)";
}
def Tx81_SinOp : Tx81_UnaryVVOp<"sin"> {
  let summary = "Element-wise sine (transcendental unit)";
}
def Tx81_CosOp : Tx81_UnaryVVOp<"cos"> {
  let summary = "Element-wise cosine (transcendental unit)";
}
def Tx81_ErfOp : Tx81_UnaryVVOp<"erf"> {
  let summary = "Element-wise error function (scalar CPU table path)";
}
def Tx81_NegVVOp : Tx81_UnaryVVOp<"negvv"> {
  let summary = "Element-wise negation of a contiguous vector";
}
def Tx81_RecipVVOp : Tx81_UnaryVVOp<"recipvv"> {
  let summary = "Element-wise reciprocal of a contiguous vector";
}

class Tx81_ReduceOp<string mnemonic> : Tx81_Op<mnemonic> {
  let arguments = (ins I64:$src, I64:$dst, I32Attr:$dim,
                        I64ArrayAttr:$shape, I32Attr:$fmt);
  let assemblyFormat =
      "$src `,` $dst attr-dict `:` type($src) `,` type($dst)";
}

def Tx81_ReduceSumOp : Tx81_ReduceOp<"reduce_sum"> {
  let summary = "Reduce a contiguous vector along one axis";
}
def Tx81_ReduceAvgOp : Tx81_ReduceOp<"reduce_avg"> {
  let summary = "Average a contiguous vector along one axis";
}
def Tx81_ReduceMaxOp : Tx81_ReduceOp<"reduce_max"> {
  let summary = "Maximum of a contiguous vector along one axis";
}
def Tx81_ReduceMinOp : Tx81_ReduceOp<"reduce_min"> {
  let summary = "Minimum of a contiguous vector along one axis";
}
def Tx81_ReduceMulOp : Tx81_ReduceOp<"reduce_mul"> {
  let summary = "Product of a contiguous vector along one axis";
}

def Tx81_SpmInvalidateOp : Tx81_Op<"spm_invalidate"> {
  let summary = "Invalidate RISC-V data-cache lines for an SPM range";
  let description = [{
    Drops stale CPU data-cache lines for an SPM range before the lowering
    loads the values the CPU wrote from an engine. The range is explicit so
    the barrier pass can order it against pending engine writes (K78).
  }];
  let arguments = (ins I64:$addr, I32:$bytes);
  let assemblyFormat =
      "$addr `,` $bytes attr-dict `:` type($addr) `,` type($bytes)";
}

def Tx81_AtomicBarrierInOp : Tx81_Op<"atomic_barrier_in"> {
  let summary = "Enter the cross-tile atomic critical section";
  let assemblyFormat = "attr-dict";
}

def Tx81_AtomicBarrierOutOp : Tx81_Op<"atomic_barrier_out"> {
  let summary = "Leave the cross-tile atomic critical section";
  let assemblyFormat = "attr-dict";
}

def Tx81_CumsumOp : Tx81_Op<"cumsum"> {
  let summary = "CRT pad-buffer cumsum (exclusive + totals)";
  let arguments = (ins I64:$src, I64:$exclusive, I64:$total, I64:$scratch,
                        I32Attr:$rank, I32Attr:$axis, I64ArrayAttr:$shape,
                        I32Attr:$pad, I32Attr:$fmt, I32Attr:$reverse);
  let assemblyFormat =
      "$src `,` $exclusive `,` $total `,` $scratch attr-dict `:` type($src) `,` type($exclusive) `,` type($total) `,` type($scratch)";
}

def Tx81_GemmOp : Tx81_Op<"gemm"> {
  let summary = "TX81 GEMM instruction";
  let description = [{
    Tile-level GEMM executed by the TX81 NE engine. ``dims`` is
    ``[M, K, N]``. ``en_psum`` enables accumulation into ``psum`` (normally
    the same SPM buffer as ``dst``). The engine polarity is
    ``en_trans_a == transpose_A`` and ``en_trans_b == !transpose_B``: the
    native right operand is stored ``[N, K]``. Bias, axis scale, and relu are
    disabled in v1.
  }];
  let arguments = (ins I64:$src_a, I64:$src_b, I64:$dst, I64:$psum,
                        I64ArrayAttr:$dims, I32Attr:$en_psum,
                        I32Attr:$en_trans_a, I32Attr:$en_trans_b,
                        I32Attr:$batch_a, I32Attr:$batch_b,
                        I32Attr:$relu, I32Attr:$en_bias,
                        I32Attr:$en_neg_scale, I32Attr:$en_pos_scale,
                        I32Attr:$src_fmt, I32Attr:$dst_fmt);
  let assemblyFormat =
      "$src_a `,` $src_b `,` $dst `,` $psum attr-dict `:` type($src_a) `,` type($src_b) `,` type($dst) `,` type($psum)";
}

def Tx81_ChannelNormOp : Tx81_Op<"channel_norm"> {
  let summary = "Reorder (N,H,W,C) data into the engine blocked channel layout";
  let description = [{
    Wraps the CRT ``__ChannelNorm`` helper. The source is row-major
    ``(n, h, w, c)`` and the destination is ``(c/64, n*h*w, 64)`` followed by
    a ``c % 64`` remainder block. The TX81 GEMM engine reads its operands in
    the blocked channel layout, so a GEMM normalizes each operand whose own
    channel extent exceeds 64 through this operation. ``c0_align`` is the
    padded remainder width and is 0 when the channel extent is a multiple of
    64. ``bit_width`` is the
    element width in bits (16 for f16/bf16). This is an internal GEMM
    lowering detail; the frontend does not expose a channel-norm operation.
  }];
  let arguments = (ins I64:$src, I64:$dst, I64ArrayAttr:$shape,
                        I32Attr:$c0_align, I32Attr:$bit_width);
  let assemblyFormat = "$src `,` $dst attr-dict `:` type($src) `,` type($dst)";
}

def Tx81_DechannelNormOp : Tx81_Op<"dechannel_norm"> {
  let summary = "Reorder the engine blocked channel layout back to (N,H,W,C)";
  let description = [{
    Wraps the CRT ``__DechannelNorm`` helper, the inverse of
    ``__ChannelNorm``. The source is ``(c/64, n*h*w, 64)`` (plus a
    ``c % 64`` remainder block) and the destination is row-major
    ``(n, h, w, c)``. A GEMM with N > 64 makes the engine write its C
    accumulator in the blocked ``(N/64, M, 64)`` layout, so the result is
    dechannel-normalized back into the row-major C fragment. ``c0_align`` is
    the padded remainder width and is 0 when the channel extent is a multiple
    of 64. ``bit_width`` is the element width in bits (32 for the f32
    accumulator). This is an internal GEMM lowering detail; the frontend does
    not expose a dechannel-norm operation.
  }];
  let arguments = (ins I64:$src, I64:$dst, I64ArrayAttr:$shape,
                        I32Attr:$c0_align, I32Attr:$bit_width);
  let assemblyFormat = "$src `,` $dst attr-dict `:` type($src) `,` type($dst)";
}

def Tx81_Nchw2NhwcOp : Tx81_Op<"nchw2nhwc"> {
  let summary = "Re-lay an NCHW tensor into NHWC with the DataMove unit";
  let description = [{
    Wraps the CRT ``__Nchw2nhwc`` helper (``RcsDataMove::Nchw2nhwc``). The
    source shape is given in NCHW order ``[n, c, h, w]`` and the destination
    shape in NHWC order ``[n, h, w, c]``. For an int8 GEMM operand stored
    [K, W] row-major, ``src_shape = [K/128, 128, 1, W]`` and
    ``dst_shape = [K/128, 1, W, 128]`` turn the source into the engine's
    blocked ``(K/128, W, 128)`` layout in one instruction; the 16/32-bit
    formats use 64 instead of 128. This is an experimental path: the compiler
    does not emit it, because the transform only accepts a row-major source
    for tier widths and the TDMA engine times out in the integrated pipeline
    (K69). It is kept for the vendor reproducer; see
    docs/compiler_internals/tsm_mlir_tx81_dma.md.
  }];
  let arguments = (ins I64:$src, I64:$dst, I64ArrayAttr:$src_shape,
                        I64ArrayAttr:$dst_shape, I32Attr:$fmt);
  let assemblyFormat =
      "$src `,` $dst attr-dict `:` type($src) `,` type($dst)";
}

def Tx81_GatherScatterOp : Tx81_Op<"gatherscatter"> {
  let summary = "Strided SPM copy with explicit iteration counts";
  let arguments = (ins I64:$src, I64:$dst, I32Attr:$bytes,
                        I32Attr:$src_stride_n, I32Attr:$src_stride_h,
                        I32Attr:$src_stride_w, I32Attr:$src_iter_n,
                        I32Attr:$src_iter_h, I32Attr:$src_iter_w,
                        I32Attr:$dst_stride_n, I32Attr:$dst_stride_h,
                        I32Attr:$dst_stride_w, I32Attr:$dst_iter_n,
                        I32Attr:$dst_iter_h, I32Attr:$dst_iter_w);
  let assemblyFormat =
      "$src `,` $dst attr-dict `:` type($src) `,` type($dst)";
}

#endif // TX81_OPS
