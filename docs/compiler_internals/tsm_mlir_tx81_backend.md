# TSM MLIR TX81 Backend Development Plan

Status: Draft for approval.
Last updated: 2026-11-03.

This document records the architecture decisions and the development and test plan
for a native TileLang backend for the TsingMicro TX81 accelerator. The backend
lowers TileLang TIRx to a TileLang-owned MLIR dialect, then to the TX81
instruction dialect, LLVM, a RISC-V ELF, and finally the TX81 runtime.

## Goals and Non-Goals

### Goals

- Remove the Python dependency on Triton and FlagTree. TileLang must work with
  only the TX81 toolchain, CRT, `torch_txda`, and the TX81 runtime.
- Own the performance-relevant lowering. TileLang decisions about tile shape,
  layout, broadcasting, SPM placement, and pipelining must survive to the
  instruction-selection layer instead of being reconstructed from generic
  `linalg`.
- Define a backend-neutral TSM MLIR interface layer that other chip
  backends can consume.
- Make construction and lowering errors visible early: typed builders, ODS
  verifiers, and an explicit verify step.
- Keep the already working TX81 instruction and binary tail: `tx81` dialect,
  barrier and DMA passes, `tx81` to LLVM, exported symbols, CRT, RISC-V
  toolchain, and the Kuiper runtime.

### Non-Goals

- Tx82 support. Its compiler stack is different, so it should be a separate
  backend.
- A complete second-chip backend. Only a minimal cross-backend spike is in
  scope, to prove that the interface layer is not TX81-specific.
- Changes to the TX81 runtime, CRT, or Kuiper API.
- Changes to upstream TVM or TIRx.

## Architecture

### Layering

```text
TileLang TIRx
  |
  v
xta dialect          TileLang-wide interface layer
  |                       backend-neutral, memref-level
  |                       copy / gemm / reduce / elementwise / atomic / scan /
  |                       gather / barrier / fence / pipeline / alloc /
  |                       program_id
  |
  +-- TX81 backend
  |     xta -> tx81   instruction selection owned by TileLang
  |     tx81 -> LLVM -> RISC-V ELF
  |     -> CRT -> Kuiper launch
  |
  +-- Other backends (later)
        xta -> hivm / <vendor dialect>
```

### Naming and Ownership

| Object | Name |
| --- | --- |
| TileLang interface dialect | `xta` (X-form Tensor Accelerator; `xta.gemm`, `xta.copy`, ...) |
| TileLang C++ namespace | `mlir::xta` |
| Generic MLIR library | `tilelang_tsm_exchange*.so` |
| Python package | `tilelang/tsingmicro/emit/` |
| Generic C++ sources | `src/tsingmicro/` (project `TsmInterfaceMLIR`) |
| TX81 backend sources | `tilelang/tsingmicro/` (project `TsingMicroMLIR`) |
| Python execution adapter | `tilelang/tsingmicro/` |
| Target kind | `ext_dev` with key `tx81` (TVM has no native `tx81` kind); `target="tx81"` or `target="auto"` with a TX81 device |
| Backend manifest | `tx81` in `tilelang/tsingmicro/backend.py` |
| JIT adapter | `tilelang/jit/adapter/txda/` |
| TX81 backend library | `libtsm_tx81_mlir.so` |
| TX81 instruction dialect | `tx81` (renamed from `tx`) |
| Removed | `mk` dialect and the MagicKernel pipeline |

### Decision Record

| Decision | Choice | Rationale |
| --- | --- | --- |
| Interface dialect name | `xta` | X-form Tensor Accelerator: a standalone IR brand that does not claim the TileLang project name, avoids the Triton `tl` convention and the TIR `tl.tileop` namespace, and is unambiguous for upstream review. |
| Instruction dialect name | `tx81` (was `tx`) | Clearly separates the TileLang interface layer from the TX81 instruction layer; consistent with `arch = "tx81"`. |
| MagicKernel (`mk`) | Remove | TileLang emits semantic tile operations directly; no reconstruction through `linalg` and `mk`. |
| Construction | C++ `TileBuilder` exposed through pybind | Typed op construction, ODS verifiers, one `MLIRContext`, no text parse between construction and passes. |
| Pipeline execution | In-process in the same DSO | Zero text handoff between build and passes; parallel compilations with per-thread contexts. |
| Interface layer level | Memref-level, no tensor | TIRx is already memref- and buffer-level; tensor form and bufferization were artifacts of the FlagTree pass order. |
| Vendor-specific hints | Generic `xta.hints` dictionary in v1 | Keeps the core dialect clean and flexible; a typed hint dialect can follow once the hint surface stabilizes. |
| Pipeline intent | Core `xta.stages` and `xta.roles` attributes | `T.Pipelined` is part of the TileLang language, so the intent belongs in the interface layer, not in a backend hint. |
| Reference path | Keep the old MagicKernel path disabled by default until T7 | Provides a working oracle during bring-up; it is not part of the release path and is removed at T7. |
| Build configuration | Separate `tilelang_tsm_exchange*.so` and `libtsm_tx81_mlir.so`; TX81-only builds use `USE_LLVM=OFF` | Avoids loading two LLVM versions into one process and keeps non-TX81 imports free of MLIR. |

### Why Not Reuse MagicKernel

The previous adapter entered the FlagTree pipeline at CoreIR (standard MLIR plus
tensor-form `linalg`). The downstream `LinalgToMK` pass then reconstructed tile
operations from `linalg` shapes. That reconstruction is the source of several
performance and correctness problems:

- Broadcasting is encoded as projection indexing maps by TileLang but as a
  `broadcastDims` attribute by the FlagTree pattern. The pattern never fires,
  and `MKToTx81` falls back to scalar loops.
- Elementwise fusion is constrained by the one-operation-per-`linalg.generic`
  rule.
- Tensor bridges and bufferization add SPM traffic on every tile operation.
- Pipeline depth is clamped to two stages.
- SPM allocation has no bank or swizzle model, and TileLang layouts are rejected
  at the boundary.

Owning the code does not restore the information that was lost at the boundary.
The interface layer must carry TileLang's intent explicitly.

### Why Keep the TX81 Instruction Tail

The `tx81` dialect, barrier and DMA passes, `tx81` to LLVM lowering, exported
symbols, CRT, and the Kuiper launch path are already validated. The plan keeps
them and replaces only the front half: `mk`, `LinalgToMK`, `LinalgFusion`,
bufferization, `MKPipeline`, and `AllocateSharedMemory`.

## The `xta` Dialect

`xta` stands for X-form Tensor Accelerator. TileLang's core abstraction is
applying layout transforms and pipeline schedules to tiles (tensor locals), so
the interface IR gets a standalone name rather than reusing the project name.

### Design Principles

- Use standard `memref`, `index`, and scalar types; do not define custom tensor
  types.
- Use `scf` for control flow and `arith` for index arithmetic.
- Use the dialect only for tile semantics and scheduling intent.
- Express performance intent explicitly: layout, broadcast kind, memory space,
  accumulate, epilogue, pipeline stage.
- Keep vendor encodings out of the core dialect. The TX81 lowering produces
  `nhwc_shape`, `channel_block`, `psum`, formats, and addresses.
- Fail early with an actionable diagnostic when a backend cannot support an
  operation, layout, or attribute.

### Core Operations

```mlir
xta.program_id {axis} : i32

xta.alloc() {shape, elem, memory_space = #xta.memory_space<"shared">,
                  align, layout} : memref<...>
xta.copy %src, %dst {layout}
xta.fill %dst, %value
xta.transpose %src, %dst {perm}

xta.gemm %A, %B, %C {m, n, k, transpose_a, transpose_b,
                          accumulate, epilogue}
xta.reduce %src, %dst {axis, kind}
xta.elementwise %ins, %outs {broadcast = [...]} { region }
xta.atomic %dst, %src {kind}
xta.scan %src, %dst {axis, kind}
xta.gather %src, %indices, %dst

xta.sync
xta.fence {deps}
scf.for ... attributes {xta.stages = 2,
                        xta.roles = ["load", "compute", "store"]}

// Run-time trip count (a symbolic serial loop). The body is one block
// ^bb0(%i: i64) ended by xta.yield; the lowering turns it into scf.for.
xta.loop %upper : i64 { ^bb0(%i: i64): ... xta.yield }

// Run-time element count and a CPU scalar read (Phase 4b).
xta.copy_1d %src, %dst, %src_offset, %dst_offset, %count
xta.load_scalar %src, %offset : memref<...>, i64 -> i64
```

### Core Attributes

- `#xta.memory_space<"global" | "shared" | "local" | "register">`
- `#xta.layout<row_major | padded | swizzled, ...>`
- `#xta.broadcast<none | outer | inner | scalar>`
- `#xta.epilogue<none | relu | bias | scale>`
- `xta.stages` and `xta.roles`
- `xta.hints`, a namespaced dictionary for backend-specific hints

### Verifier Responsibilities

- Operation, operand, result, dtype, and rank checks.
- GEMM and reduce semantic constraints.
- Elementwise region allowlist and broadcast consistency.
- Memory space and layout legality.
- Pipeline stage and role dependency closure.
- Backend capability checks before lowering, with a clear error for unsupported
  forms.

## Backend Design

### TX81 Lowering

```text
xta.gemm          -> tx81.gemm
xta.reduce        -> tx81.reduce_*
xta.elementwise   -> one or more tx81 vector operations
xta.copy          -> tx81.rdma / tx81.wdma / tx81.memcpy
xta.fill          -> tx81.memset
xta.transpose     -> tx81.transpose
xta.atomic        -> tx81.atomic_barrier_in/out plus computation
xta.scan          -> tx81.cumsum
xta.gather        -> tx81.gatherscatter
xta.sync/fence -> tx81.barrier
xta.loop          -> scf.for (later converted to cf and llvm branches)
xta.copy_1d       -> tx81.rdma1d/wdma1d/memcpy with the SSA count
xta.load_scalar   -> spm_invalidate (SPM source) + llvm.load on the CPU
```

### Owned Scheduling Passes

- `xta-spm-allocate`: liveness, slot, bank, and capacity-aware SPM
  allocation.
- `xta-pipeline`: expand stage and role annotations into multi-buffered
  loops.
- `xta-sync-plan`: derive barriers and fences from DMA and compute
  dependencies.
- `xta-to-tx81`: instruction selection.

### Reused Tail

- `tx81-insert-barrier`
- `tx81-resolve-dma-base-addr`
- `Tx81MemrefToLLVM`
- `Tx81ToLLVM` and `ExportKernelSymbols`
- CRT, RISC-V toolchain, and Kuiper runtime

Two de-Triton changes are required in the tail:

- `tt.get_program_id` becomes `xta.program_id`.
- `triton::declareTx81Function` becomes a TileLang-owned utility.

### Execution

- `tilelang_tsm_exchange*.so` owns the `xta` dialect, the C++ builder, and the
  generic pass pipeline.
- `libtsm_tx81_mlir.so` owns the `tx81` dialect and the TX81 lowering
  passes.
- A new `txda` execution adapter compiles and launches through Kuiper:
  `txModuleLoad`, `txModuleGetFunction`, and `txLaunchKernel`, with a generated
  per-signature host launcher and a stream from `torch.txda`.
  Status: implemented in `tilelang/jit/adapter/txda/`; the `tx81` manifest in
  `tilelang/tsingmicro/backend.py` declares it.
- Keep `tsm-opt` as a debug and isolation tool. In-process mode is the default
  when `USE_LLVM=OFF`; subprocess mode is the fallback for unified wheels and
  crash isolation.

### Builder

- `TileBuilder` is a C++ class holding the `MLIRContext`, the module, the
  `OpBuilder`, and an opaque `ValueHandle` table.
- Python calls typed methods through pybind; the emitter keeps its TIR traversal
  in Python.
- `ValueHandle` is an integer or opaque handle. Do not pass `mlir.ir.Value`
  objects across DSOs.
- `verify_and_print()` runs `mlir::verify` and prints the module. Verification
  runs after each function by default and after each operation in debug mode.
- `run_pipeline()` runs the registered passes on the same module.

## Work Breakdown

### T0: Dialect and Builder Skeleton (3 to 4 weeks)

Deliverables:

- `src/tsingmicro/dialect/XtaDialect.td`
- `src/tsingmicro/dialect/XtaAttrs.td`
- `src/tsingmicro/dialect/XtaOps.td`
- `src/tsingmicro/dialect/XtaDialect.cpp`
- `src/tsingmicro/builder/TileBuilder.{h,cpp}`
- `src/tsingmicro/python/TsmIR.cpp`
- `src/tsingmicro/CMakeLists.txt`
- `tilelang/tsingmicro/emit/__init__.py`
- `tilelang/tsingmicro/emit/builder.py`
- `testing/python/tsingmicro/test_dialect_t0.py`

Initial operation set: `program_id`, `alloc`, `barrier`, `copy`.

Exit criteria:

- An `xta` module can be constructed, verified, and round-tripped.
- Invalid operations, attributes, and types produce diagnostics with source
  locations.
- Importing TileLang does not import Triton.

T0 progress on 2026-11-03:

- The dialect TableGen files and a standalone C++ dialect library build.
- The C++ `TileBuilder` owns the context, module, and function, and
  exposes `program_id`, `alloc`, `copy`, `barrier`, `verify_and_print`, and
  `run_pipeline`.
- The pybind module `tilelang_tsm_exchange` builds with RTTI on the binding
  translation unit, hidden visibility, and `-Bsymbolic-functions`.
- The Python loader in `tilelang/tsingmicro/emit/` resolves the native module through
  `TSM_MLIR_LIB` or the build directories.
- `TSM_MLIR_ONLY=1` enables a light import path so `tilelang.tsingmicro.emit` can be
  used without a full compiler build or the TVM submodule.
- Five T0 tests pass: construction and verification, unknown dtype rejection,
  invalid value handle rejection, a standard `canonicalize` pipeline, and the
  main-package light import path.

The main CMake build now has a `TSM_USE_MLIR` option that builds the MLIR
layer as a separate shared library and installs it under `tilelang/lib`. The
option is named `TSM_USE_MLIR` rather than `USE_MLIR` because TVM already
defines `USE_MLIR` for its own build. The full main build and all T0 tests pass; the wheel contains
`tilelang/lib/tilelang_tsm_exchange*.so` and imports successfully after installation.

Live task status and progress are tracked in
[`tsm_mlir_tx81_progress.md`](tsm_mlir_tx81_progress.md).

### T1: TX81 Skeleton and Memory/Copy End to End (4 to 6 weeks)

Deliverables:

- Rename the `tx` dialect namespace to `tx81`; update goldens, tests, and docs.
- Build the TX81 toolchain library from owned sources.
- De-Triton the tail: `xta.program_id` and the function declaration helper.
- Lower `copy`, `fill`, `sync`, `program_id`, and `alloc`.
- SPM allocator v0: a bump allocator that writes `allocation.offset` (`xta-spm-allocate`).
- `txda` execution adapter and generated launcher (`tilelang/tsingmicro`).
- Device copy and fill tests through Kuiper.

Exit criteria:

- Copy, fill, and vector add run on hardware and match the reference.
- Artifacts are RISC-V ELF and execution provenance checks pass.
- No Triton import in the compile or runtime path.

#### T1.1/T1.2 Minimal tx81 Instruction Layer

Principle: add only the operations and passes that T1 actually executes. Do not
vendor the full TSM/FlagTree instruction toolchain.

Minimal op set for T1:

| `xta` to `tx81` | CRT symbol | Purpose |
| --- | --- | --- |
| `tx81.barrier` | `__Barrier()` | tile barrier |
| `tx81.memset` | `__Memset` | fill |
| `tx81.rdma` / `tx81.wdma` | `__Rdma` / `__Wdma` | DDR to SPM and SPM to DDR copy |
| `tx81.memcpy` | `__Memcpy` | SPM to SPM copy |
| `tx81.program_id` | `__get_pid` | runtime-provided program id |

- Types are i64 addresses plus i32 shapes, strides, rank, and format. No custom
  pointer or tile types.
- Verifiers check operand arity, rank, format, address space, and alignment.
- `tx81-to-llvm` lowers each op to its CRT call and declares the function
  locally. No Triton utilities are involved.

Not added until a test needs them:

- `tx81.gemm`, `tx81.reduce_*`, vector math, conversions, gather, atomic, scan
- `Tx81MemrefToLLVM`, the `Address` dialect, and `KernelArgBuffer`
- `tx81-insert-barrier` and `tx81-resolve-dma-base-addr`
- `ExportKernelSymbols`; add it only if the Kuiper loader requires the
  `_dynsym_` records

Do not vendor:

- MagicKernel, `MKToTx81`, `MKPipeline`, `AllocateSharedMemory`
- The Linalg/Triton conversion passes
- The 158-operation `tx` dialect and the 3k-line `Tx81ToLLVM`

Reuse only:

- The CRT sources vendored at `tilelang/tsingmicro/crt`, built as the CMake
  `vr` target (`cmake/Tx81Crt.cmake`); the symbol contract is `__Rdma`,
  `__Wdma`, `__Memset`,
  `__Memcpy`, `__Barrier`, the vector arithmetic, and the int/f32 converts
- The TX81 ODS and conversion sources under `tilelang/tsingmicro/include`
  and `tilelang/tsingmicro/lib` that TsingMicro provides for TileLang
- `__get_pid` from the runtime
- Xuantie/LLVM 22 and Kuiper

These TX81 materials use the MIT License (same terms as TileLang); see
`tilelang/tsingmicro/LICENSE`.

Build and verification:

- `tilelang/tsingmicro/` contains only the minimal dialect, lowering, and
  `tsm-opt`.
- `libtsm_tx81_mlir.so` registers the minimal dialect and pass.
- `tsm-opt` parses and verifies the five operations.
- FileCheck checks the CRT call emission.
- `rg "triton|mk::" tilelang/tsingmicro` is empty.
- A host-side `tx81` module lowers to LLVM; the device test starts in T1.6.

No Terapines MLIR source is copied. The reused TX81 surface is the CRT plus
the TX81 ODS/conversion tree under MIT. Estimated effort: 1 to 2 weeks,
because the full toolchain is not vendored.

#### T1.1–T1.7 Completed Work

T1.1/T1.2 through T1.7 are complete: the minimal `tx81` instruction layer,
`xta` fill/lowering, the SPM bump allocator, TX81 compile and Kuiper launch,
`TileBuilder` kernel-parameter support, and the `xta`/TSM renames. The
`tsm_mlir_tx81_progress.md` board records the per-task evidence and the
verified baseline.

#### T1.8–T1.10 Remaining T1 Work

T1.1/T1.2 cover the minimal instruction layer; the remaining T1 work closes
the path from TileLang TIRX to a launched kernel.

**T1.8 TIRX to `xta` emitter (implemented)**

- Add `tilelang/tsingmicro/emit/emitter.py` with an entry point that accepts a
  `tirx.PrimFunc` and returns the verified module text.
- Bind `PrimFunc.params` and `buffer_map` to `buffer_param` and
  `scalar_param`.
- Lower `tl.tileop.copy`, `tl.tileop.fill`, `tirx.tvm_storage_sync`,
  `T.Kernel` grid variables, and TIR allocations.
- T1 scope: static shapes, identity layouts, whole-buffer regions, and
  straight-line bodies. Reject unsupported loops, branches, and partial
  regions with actionable diagnostics.
- Test with real TileLang kernels and run the emitted IR through
  `tsm-opt --xta-spm-allocate --xta-to-tx81`.

Exit criteria: a real copy/fill kernel emits verified `xta` IR and reaches
`tx81.rdma1d`, `tx81.wdma1d`, or `tx81.memset`.

Status: implemented on 2026-11-03. The progress board records the emitter
tests and the verified baseline; T1.9 is the next task.

**T1.9 Kernel-argument lowering (implemented)**

- Treat entry-block memref arguments as global buffers.
- Load addresses from the Kuiper `void *args` buffer (8-byte slots).
- Support copies between kernel buffers and SPM and remove the temporary DDR
  base for parameter buffers.

Exit criteria: a kernel with global buffer parameters runs through `txda`.

Status: implemented on 2026-11-03. The kernel ABI is `(i64)`, parameter
pointers are loaded from 8-byte slots in the Kuiper argument buffer, and the
progress board records the FileCheck and on-device tests.

**T1.10 Backend and JIT registration (implemented)**

- Publish a TX81 `BackendModule` and pipeline: emit `xta`,
  `xta-spm-allocate`, `xta-to-tx81`, `tx81-to-llvm`, and RISC-V ELF.
- Declare compatibility with the `txda` execution adapter and wire
  `tilelang.jit`.

Exit criteria: a real TileLang kernel launches through `tilelang.jit` on the
TX81 device and matches the reference.

Status: implemented on 2026-11-03. `tilelang.compile(..., target="tx81",
execution_backend="txda")`, `tilelang.compile(..., execution_backend="txda")`,
and `tilelang.compile(...)` all work; the TX81 detector is consulted first for
auto targets. The progress board records the device result.

### T2: Elementwise and Broadcasting (3 to 4 weeks)

Deliverables:

- `xta.elementwise` builder and region.
- Broadcast attributes for none, outer, inner, and scalar.
- Dtype dispatch for f16, bf16, f32, i8, and i32.
- Lowering to vector and vector-scalar TX81 operations.

Exit criteria:

- Rank 1 to 5, broadcasting, dtype matrix, and tail cases pass.
- Broadcast elementwise no longer falls back to scalar loops.

Status: T2.1 implemented on 2026-11-03 for f16/bf16/f32 with none, scalar,
inner, and outer broadcast. T2.2 adds i8/i32 (plus rank-3 broadcast).

Compute categories: elementwise and reduce belong to the CT class and run on
the CT vector engine; GEMM and convolution belong to the NE class and run on
the neural engine. The TX81 CT engine has no integer vector arithmetic, so
integer elementwise is CT compute routed through f32:

1. `xta-spm-allocate` reserves an f32 shadow buffer for every input and for the
   output of an integer `xta.elementwise`.
2. `xta-to-tx81` emits `tx81.int8_fp32` / `tx81.int32_fp32`, the f32
   `tx81.*vv` / `tx81.*vs` operation, then `tx81.fp32_int8` /
   `tx81.fp32_int32`.
3. `tx81-to-llvm` lowers those to the CRT `__INT8_FP32`, `__INT32_FP32`,
   `__FP32_INT8`, and `__FP32_INT32` vector conversions.

TileLang needs a precision knob that balances exactness against speed, like
Triton's `PRECISION_MODE` (0 high performance, 1 balanced, 2 high precision).
The current integer path is mode 0. This is the high-performance policy used
by the reference Triton backend. Integer division is rejected rather than
routed through f32,
because f32 division loses low bits above 2^24 and the reference remainder
correction is not implemented yet. Mode 1 keeps i64 exact and mode 2 keeps
i32/i64 exact; those
modes need an exact integer elementwise path, which is not implemented because
core scalar SPM stores are not coherent with the CT/DMA queues on this
runtime. Rank 3 broadcast (1-D and 2-D prefix/suffix) is verified on device.
Unary operations, fused region expressions, and rank 4 to 5 remain.

### T3: Reduce, Atomic, Scan, and Gather (4 to 6 weeks)

Deliverables:

- `xta.reduce` to `tx81.reduce_*`.
- `xta.atomic` to the TX81 barrier-protected atomic sequence.
- `xta.scan` to `tx81.cumsum`.
- `xta.gather` to `tx81.gatherscatter`.
- Layout, axis, and power-of-two constraints handled by the backend.

Exit criteria:

- Softmax, RMSNorm, LayerNorm, and attention components pass.
- Multi-block atomics and barrier visibility pass.
- Dynamic shapes and non-contiguous inputs pass.

### T4: GEMM (4 to 6 weeks)

Deliverables:

- `xta.gemm` builder with M, N, K, transpose, accumulate, and epilogue.
- `xta-to-tx81` GEMM mapping: dims, formats, transposes, psum, epilogue,
  and channel layout.
- K tiling, accumulator lifetime, and power-of-two and layout constraints.
- W8A8 fallback through int8 to f32 conversion.

Exit criteria:

- FP16 and BF16 GEMM match the reference.
- At least 18 tile configurations autotune successfully.
- FP16 GEMM is not slower than the current baseline; target is at least 1.1x
  the FlagGems median.

### T5: SPM Allocation (3 to 4 weeks)

Deliverables:

- `xta-spm-allocate` with liveness, slot, bank, and budget modeling.
- Padded and swizzled layout support.
- Capacity checks before lowering.
- Reuse, alignment, and multi-buffer slot modeling.

Exit criteria:

- Capacity, reuse, and bank tests pass.
- Large tiles and two-stage buffers do not overflow.
- Allocation policy is explainable and tunable.

### T6: Pipeline and Sync (4 to 6 weeks)

Deliverables:

- Expand `xta.stages` and `xta.roles` into multi-buffered loops.
- `xta-pipeline`, starting with two stages and then extending depth.
- `xta-sync-plan` for DMA-to-compute and compute-to-DMA dependencies.
- Correct prologue and epilogue.

Exit criteria:

- One-stage and two-stage numerics pass.
- Large-shape GEMM shows a measurable speedup.
- Repeated-run and stress tests pass.

### T7: Remove MagicKernel and Harden (2 to 3 weeks)

Deliverables:

- Delete the `mk` path, `mk-to-tx81`, `MKPipeline`, `AllocateSharedMemory`, and
  `LinalgToMK`.
- Finish the `tx` to `tx81` rename.
- Bump the cache epoch; old caches and text are rejected.
- Documentation, examples, CI, and wheel packaging.
- Full host and hardware regression.

Exit criteria:

- `rg "import triton|from triton" tilelang/` is empty.
- No `mk.` operations remain in the TileLang backend path.
- The full test suite and performance gates pass.

### P: Second Backend Spike (2 to 3 weeks, parallel)

Implement a minimal `xta` to `hivm` (Ascend) or `xta` to `nvvm`
lowering for copy and elementwise only. The goal is to prove that the interface
layer is backend-neutral. Unsupported operations, layouts, and attributes must
fail with a clear diagnostic.

## Test Plan

### Host Tests

- Dialect construction and verification for every operation and attribute.
- Builder API: value handles, regions, locations, and error propagation.
- Round-trip parse, verify, and print stability.
- `xta` to `tx81` golden tests per operation.
- Capability checks for unsupported operations, layouts, and dtypes.
- Independence: a subprocess with Triton blocked imports TileLang; no `mk`
  symbols are present.
- Cache identity includes the dialect, builder, and toolchain fingerprints.

### Hardware Tests

- Numeric comparison for every operation and dtype.
- Dynamic shapes, dynamic grids, non-contiguous inputs, and tails.
- SPM capacity, banks, and reuse.
- Multi-block atomics and barrier visibility.
- GEMM with K tiling, transpose, accumulate, epilogue, and W8A8.
- Softmax, RMSNorm, LayerNorm, attention, and paged attention.
- Repeated-run stability, negative controls, and execution provenance.

### Performance Tests

- FP16 and BF16 GEMM best-versus-best against FlagGems.
- Elementwise, softmax, and normalization against FlagGems.
- Compile latency for the in-process `xta` to `tx81` path.
- Autotuning parallelism with one builder and context per thread.
- A/B runs in separate processes with separate caches on an idle device.

### Genericity Tests

- The second-backend smoke test for copy and elementwise.
- `xta` golden tests contain no TX81-specific operations or attributes.

## Estimates and Milestones

| Phase | Critical path | Estimated person-weeks |
| --- | --- | --- |
| T0 | Dialect, builder, library skeleton | 6 to 10 |
| T1 | TX81 skeleton and copy | 8 to 12 |
| T2 | Elementwise | 6 to 8 |
| T3 | Reduce, atomic, scan, gather | 8 to 12 |
| T4 | GEMM | 8 to 12 |
| T5 | SPM allocation | 6 to 8 |
| T6 | Pipeline and sync | 8 to 12 |
| T7 | Remove MagicKernel and harden | 4 to 6 |
| P | Second-backend spike | 4 to 6, parallel |
| Total | | 54 to 78 person-weeks, about 13 to 19 person-months |

With two to three engineers the plan is about six to nine months. With three to
four engineers working in parallel it is about four to six months.

Milestones:

```text
M0  T0 complete: xta modules construct, verify, and round-trip
M1  T1 complete: copy, fill, and add on hardware with no Triton
M2  T2 and T3: elementwise and reduce components pass
M3  T4: GEMM on hardware with a performance baseline
M4  T5 and T6: SPM allocation and pipelining pass
M5  T7: MagicKernel removed, full regression and performance gates pass
```

## Risks and Mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Removing MagicKernel removes the working fallback | No runnable baseline while the new path is incomplete | Keep the old path as a reference and fallback, disabled by default, until T7 |
| Instruction selection is a large new surface | Schedule risk | Reference the existing `MKToTx81` and `Tx81ToLLVM` semantics without copying code; deliver operation groups in stages |
| TX81 CRT / ODS / conversion licensing blocked reuse | Cannot ship vendor materials | Resolved: TsingMicro provides the CRT, TX81 ODS, and conversion sources for TileLang under MIT (same terms as TileLang); see `tilelang/tsingmicro/LICENSE` |
| DSO and ABI conflicts with more than one LLVM in the process | Crashes or hard-to-diagnose failures | Separate library, hidden visibility, `-Bsymbolic-functions`, `RTLD_LOCAL` with `RTLD_DEEPBIND`; TX81-only builds use `USE_LLVM=OFF` |
| In-process MLIR abort kills Python | Poor developer experience | Keep the subprocess fallback and crash reproducer; keep `tsm-opt` |
| Over-generalizing the `xta` dialect for TX81 | Interface becomes TX81-specific | Run the second-backend spike early; put vendor hints in namespaced attributes |
| Tx82 uses a different stack | TX81 investments do not transfer | Isolate all TX81-specific code in the `tx81` backend |
| Hardware availability | Regression gaps | Keep host tests always on; run hardware tests on a dedicated runner; report every skipped validation |

## Build Automation

The MLIR layer has a one-click build script:

```bash
./build_tsm_mlir.sh                 # full build (default)
./build_tsm_mlir.sh --test          # full build + T0 tests
./build_tsm_mlir.sh --editable      # full build + editable install
./build_tsm_mlir.sh --whl --test    # wheel + wheel import verification
./build_tsm_mlir.sh --check-only    # verify the LLVM/MLIR paths
```

The script prints the `llvm-config` version, the resolved MLIR/LLVM paths, and
the ccache version when available. The full build uses Ninja's incremental
graph plus ccache, so unchanged files are not recompiled.
The implementation lives in `maint/scripts/build_tsm_mlir.sh`; the repository
root has a thin wrapper.
The main build defaults to
`-DUSE_CUDA=OFF -DUSE_ROCM=OFF -DUSE_ASCEND=OFF -DUSE_LLVM=OFF`; set
`EXTRA_CMAKE_ARGS` to change the backend set. Wheels target the build
interpreter (`cp310` today) because the MLIR pybind module is not stable-ABI;
the MLIR C++ sources are excluded from the wheel.

## Test Automation

One-click test runner:

```bash
./run_tsm_mlir_tests.sh                 # project host suites + summary
./run_tsm_mlir_tests.sh --build         # build/install, then test
./run_tsm_mlir_tests.sh --scope all     # every discovered testing/ suite
./run_tsm_mlir_tests.sh --device        # include device/GPU tests
./run_tsm_mlir_tests.sh --suite testing/tsingmicro --txda-device 26  # pin TX81 device
./run_tsm_mlir_tests.sh --include-cuda  # run CUDA cases even without CUDA
./run_tsm_mlir_tests.sh --list          # show discovered suites
```

The runner discovers `test_*.py` files at run time, so new cases under the
project roots (`tsm_mlir`, `backend`, `target`, and the future `tx81` and
`tsingmicro` suites) are included automatically. `--scope all` discovers every
top-level suite under `testing/`. pytest JUnit XML is collected under
`build/test-results`; every executed case is printed with `PASS`, `SKIP`, or
`ENV` for the project scope, and the run ends with a per-suite table.
`--no-cases` prints only the table; `--cases` forces the case list for
`--scope all`.

When CUDA is unavailable, CUDA and CuTeDSL cases are filtered out by name
before the run. `--include-cuda` runs them anyway. Failures caused only by
other missing hardware or runtime packages are reported as `ENV` and do not
fail the run.

## Repository Layout

```text
src/tsingmicro/
  dialect/        XtaDialect.td, XtaOps.td, XtaAttrs.td, dialect code
  builder/        TileBuilder.{h,cpp}
  python/         TsmIR.cpp (pybind)
  transforms/     backend-neutral verification and legalization
  CMakeLists.txt

tilelang/tsingmicro/
  LICENSE         MIT for TX81 CRT / ODS / conversion (and TileLang glue)
  include/tx81/   tx81 dialect and conversion headers
  lib/            tx81 dialect and conversions
  bin/            tsm-opt driver
  test/           FileCheck cases
  crt/            vendored TX81 CRT sources (CMake `vr` target)
  __init__.py     execution helpers
  compile.py      MLIR to RISC-V ELF
  runtime.py      Kuiper load and launch
  target.py       tx81 target normalization
  pipeline.py     TX81 pass pipeline
  codegen.py      TIRX to xta to RISC-V ELF
  execution_backend.py  txda execution declaration
  backend.py      TX81 BackendModule
  CMakeLists.txt

cmake/Tx81Crt.cmake      vendored CRT integration (`vr` target)
tilelang/jit/adapter/txda/   JIT adapter and cache dispatch
tilelang/tsingmicro/emit/   Python builder, loader, and TIRX-to-xta emitter
testing/python/tsingmicro/   TX81 host and hardware tests
testing/tsingmicro/       MLIR fixtures used by the Python tests
docs/compiler_internals/        This document and future design notes
```

## Resolved Decisions

All launch-blocking decisions are resolved:

- Vendor hints use the generic `xta.hints` dictionary in v1. A typed hint
  dialect is deferred until the hint surface stabilizes.
- Pipeline intent is expressed with core `xta.stages` and `xta.roles`
  attributes.
- The old MagicKernel path is retained as a disabled reference and fallback
  until T7, and is not part of the release path.
- `tilelang_tsm_exchange*.so` and `libtsm_tx81_mlir.so` are built as separate
  libraries and loaded on demand.
- TX81 CRT, ODS, and conversion sources that TsingMicro provides for TileLang
  are MIT-licensed, matching the repository root `LICENSE`. The local copy is
  `tilelang/tsingmicro/LICENSE`.

There are no open decisions blocking T0.

## License

Repository code is MIT (`LICENSE` at the repo root). The TX81 CRT
(`tilelang/tsingmicro/crt`), TX81 ODS (`tilelang/tsingmicro/include`), and
conversion/lowering sources (`tilelang/tsingmicro/lib`) that TsingMicro
provides for TileLang use the same MIT terms; see
`tilelang/tsingmicro/LICENSE`.

## References

- `tilelang_tx81` reference tree: the previous TileLang-on-TX81 adapter and its
  design notes, capability matrix, and analysis log.
- `triton_tx81_v3.6` reference tree: the TX81 compiler pipeline, CoreIR API,
  and `tx` dialect. Its CRT is vendored under `tilelang/tsingmicro/crt`, so
  the TX81 runtime no longer reads this tree.
- `tilelang-mlir-ascend` reference tree: C++ `OpBuilder` codegen and external
  vendor compiler integration.
- `tilelang/backend/README.md`: the current TileLang backend architecture.
- `tilelang/tsingmicro/LICENSE`: MIT terms for the TX81 materials used by this
  backend.
