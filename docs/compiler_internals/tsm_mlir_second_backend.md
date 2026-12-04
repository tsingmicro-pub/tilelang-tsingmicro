# Second Backend Spike: `xta` to Host MLIR

Status: complete (CPU target). This is the `P` phase of
[`tsm_mlir_tx81_backend.md`](tsm_mlir_tx81_backend.md).

## Purpose

The plan asks for a minimal second lowering from the `xta` interface layer, for
copy and elementwise, to prove that the interface is not TX81-specific and that
unsupported operations fail with a clear diagnostic. The original candidates
were `hivm` (Ascend) and `nvvm`; this checkout has no Ascend or NVIDIA
toolchain, so the spike lowers `xta` to **host MLIR** (`memref`/`scf`/`arith`/
`math`) and executes it with `mlir-runner`. The point is the interface
contract, not a production CPU backend.

The same `xta` module that the TX81 backend consumes is fed to the CPU pass.
No TX81 operation, attribute, or CRT symbol appears in the interface IR; the
generic test checks that.

## Pass

`--xta-to-cpu` (`tilelang/tsingmicro/lib/Conversion/XtaToCpu/XtaToCpu.cpp`)
rewrites the supported subset of `xta` to standard MLIR:

| `xta` operation | CPU lowering |
| --- | --- |
| `xta.alloc` | `memref.alloc` with the same type and alignment |
| `xta.copy` | `memref.copy` (equal shapes and element types) |
| `xta.fill` | nested `scf.for` + `memref.store` of the scalar |
| `xta.elementwise` | nested `scf.for`, `memref.load/store`, `arith` op, with none/scalar/inner/outer/axes broadcast |
| `xta.unary` | nested loops plus `math`/`arith`; f32 only |
| `xta.program_id` | `arith.constant 0` (the CPU target is single-threaded) |
| `xta.sync` | erased (no-op) |

Every other `xta` operation (`reduce`, `gemm`, `atomic`, `cumsum`, `pad`, and
so on) fails the pass with an explicit message naming the operation and the
supported subset. `xta-to-cpu` also rejects:

- a non-`row_major` layout intent on `xta.alloc`/`xta.copy`;
- a non-identity memref layout or a dynamic shape;
- mismatched copy shapes or element types;
- broadcast shapes that do not match the output prefix/suffix/axes;
- a non-f32 `xta.unary` (the spike maps unary through `math`, which is wired for
  f32 here).

These diagnostics are the capability contract the plan asks for: a backend
either consumes an `xta` feature or says so.

## Running

```bash
# 1. Lower the interface IR (the input is the emitter's output).
build-tsm-opt/bin/tsm-opt kernel.mlir --xta-to-cpu -o cpu.mlir

# 2. Finish the standard MLIR pipeline.
$LLVM_SYSPATH/bin/mlir-opt cpu.mlir \
  --pass-pipeline='builtin.module(convert-scf-to-cf,convert-cf-to-llvm,convert-arith-to-llvm,convert-index-to-llvm,convert-math-to-llvm,finalize-memref-to-llvm,convert-func-to-llvm,reconcile-unrealized-casts)' \
  -o llvm.mlir

# 3. Execute. `-e main` needs an entry point with no arguments; the smoke
#    tests generate one that returns a single f32 checksum.
$LLVM_SYSPATH/bin/mlir-runner llvm.mlir -e main --entry-point-result=f32 \
  --shared-libs=$LLVM_SYSPATH/lib/libmlir_runner_utils.so,$LLVM_SYSPATH/lib/libmlir_c_runner_utils.so
```

The tests are in
`testing/python/tsingmicro/test_tsingmicro_second_backend.py`. They emit real
TileLang kernels to `xta`, lower and run them, and compare a checksum computed
from a `flat_index + 0.5` input pattern. Covered: copy, fill, scalar
elementwise, inner/outer/axes broadcast, `exp` unary, the two capability
diagnostics, and the genericity check (`xta` IR contains no `tx81.` operation
or `__` CRT symbol).

## What it proves

- The emitter's `xta` output is a complete, self-contained interface: the CPU
  pass needs no TX81 attribute, dialect, or runtime knowledge.
- The broadcast model (including the explicit `axes` map) is expressible by an
  independent lowering; the CPU pass implements the same index mapping.
- Capability boundaries are explicit: an unsupported op or layout fails with a
  diagnostic instead of being silently miscompiled.
- A vendor backend can follow the same pattern: map `xta.copy` to a DMA/load,
  `xta.elementwise`/`xta.unary` to vendor vector ops, `xta.alloc` to the tile
  address space, and reject the rest until implemented.

## Non-goals

- A production CPU backend: allocations are never freed, there is no
  multi-threading, and the pass is not wired into `tilelang.compile`.
- Numeric coverage beyond f32 for unary, dynamic shapes, and the tile
  operations (reduce/GEMM/atomic/scan) that remain TX81-only.
- Performance: the nested `scf` loops are a correctness reference, not a tuned
  CPU kernel.
