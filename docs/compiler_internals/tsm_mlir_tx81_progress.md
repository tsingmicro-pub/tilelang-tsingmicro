# TSM MLIR TX81 Backend Progress

Status board for the plan in
[`tsm_mlir_tx81_backend.md`](tsm_mlir_tx81_backend.md).

Last updated: 2026-11-17.

## Overall Status

| Phase | Status | Notes |
| --- | --- | --- |
| T0: dialect, builder, library skeleton | Complete | Standalone, in-tree, full main, and wheel builds pass; the module is in `build/lib` and inside the wheel; all T0 tests pass. |
| T1: TX81 skeleton and copy | Complete for the instruction/runtime path | T1.1–T1.6 are implemented: minimal `tx81`, the `xta` dialect, SPM allocator, `xta-to-tx81`, Kuiper compile/load/launch, and device copy/fill tests. T1.7 adds kernel parameters (memref and scalar function arguments) to `TileBuilder`, the prerequisite for the TIR-to-`xta` emitter. |
| T1.8: TIRX to `xta` emitter | Complete | `tilelang/tsingmicro/emit/emitter.py` handles parameters, allocations, whole-buffer copy/fill, sync, and block program ids; 5 emitter tests pass. |
| T1.9: kernel-argument lowering | Complete | `xta-to-tx81` loads memref parameter pointers from the Kuiper `void *args` buffer; FileCheck and on-device copy/fill tests pass. |
| T1.10: TX81 backend and JIT | Complete | `tilelang/tsingmicro/backend.py` registers the `tx81` backend on `ext_dev` targets. Explicit `target="tx81"` and omitted targets both work; the TX81 detector runs first in auto detection. |
| T1.11: TX81 JIT disk cache | Complete | `TxdaKernelCache` persists the emitted `xta` MLIR, tsm-opt output, LLVM IR, and the ELF under `~/.tilelang/cache`; the key includes the TX81 sources and toolchain stamps. |
| T2: elementwise and broadcasting | In progress | T2.1 float elementwise and none/scalar/inner/outer broadcast are implemented. T2.2 adds i8/i32 through f32 CT conversion and verifies rank-3 broadcast. T2.3a adds float abs/sqrt/rsqrt; T2.3b adds fused expression trees and rank-4/5 plus non-divisible tail coverage. The unary surface now also covers neg/recip/exp/exp2/log2/ln/tanh (sigmoid is expanded), scalar left operands, and f16/bf16 widening, with softmax and RMSNorm device-verified end to end. Precision modes 1/2 remain. |
| T3: reduce, atomic, scan, gather | Complete | T3.1 reduce, T3.2 tile-region atomics (cross-16-tile barrier), and T3.3 cumsum are implemented. T3.4 gather is not required: TileLang has no generic gather frontend (only CUDA TMA gather4). |
| T4: GEMM | In progress | T4.1a minimal GEMM, T4.1b K > 64 via channel normalization, T4.1c N > 64, T4.2 transposes, T4.3a accumulation, T4.4a M up to 256, T4.4b transposes combined with K/N > 64, T4.4c padded remainder channels (`c0_align != 0`), T4-E M/N/K/channel up to 16384 plus int8 remainder K blocks, T4.5 256-byte SPM bank-word alignment, T4.6 tile-level bias/scale/relu epilogues, T4-A int8 (W8A8) with an int32 accumulator, T4-A2 f32 inputs (TF32 mode), T4-B int8 128-wide channel norm plus native-layout materialization, the int8 int32-to-f32 dequant epilogue, int8 requantization, and f32 -> f16/bf16 requantization are implemented and device-verified. Remaining T4 work is performance-only (fused epilogue, int8 transpose fast path) plus extents above the engine's 16384 limit. |
| T5: SPM allocation | Complete | T5.1: scratch (elementwise f32 shadows, reduce/cumsum/atomic, GEMM channel-norm and transpose) is reserved from one arena with a fresh cursor per xta op, so sequential ops reuse it instead of summing. T5.2: shared `xta.alloc` buffers are allocated by liveness (first use → last syntactic use) with a free list, so buffers with disjoint lifetimes share an SPM region. `InsertBarrier` splits async gap groups whose SPM ranges alias (`gap-alias-sync`), which also fixes the latent gather-scatter → memcpy read race; cross-engine SPM hazards remain covered by NCC. |
| T6: pipeline and sync | Complete | The unified `--tx81-insert-barrier` pass owns the channel-norm/gather-scatter barriers and runs in the default device pipeline (`codegen.device_passes()`); the async gather-scatter entry is the default (`TSM_ASYNC_GATHER_SCATTER=1`). Design and rollout are in `tsm_mlir_tx81_barrier_sync.md`. The codegen pass list is the single source of truth: the adapter fallback, cache keys, and tests all call `device_passes()`. |
| T7: remove MagicKernel and harden | Complete | This checkout has no Triton or `mk` dependency (zero Triton imports and zero `mk.` ops under `tilelang/`), so the MagicKernel removal is already in effect. K29 hardening is available: `TILELANG_TSM_ISOLATE=1` runs the native emitter in a subprocess and reports a crash as `EmitError`; the default stays in-process for JIT latency. The kernel cache key includes the git version, so stale caches cannot be reused across changes. |
| P: second-backend spike | Complete | `--xta-to-cpu` lowers the shared `xta` interface (alloc/copy/fill/elementwise/unary/program_id/sync) to host memref/SCF/arith/math and rejects everything else with an explicit diagnostic; the same emitted `xta` module that the TX81 backend consumes runs on the CPU through `mlir-runner`. Design and limits: `tsm_mlir_second_backend.md`; tests: `test_tsingmicro_second_backend.py`. |

Known limitations and bugs are tracked in
[Known Limitations and Bugs](#known-limitations-and-bugs); update the status
there when an item is fixed.

## T1 Completed Work

Recorded at the T1.8 working-tree baseline; the last pushed commit before
T1.8 is `4a1b662d`.

| Task | Status | Evidence |
| --- | --- | --- |
| T1.1/T1.2 minimal `tx81` instruction layer | DONE | `tilelang/tsingmicro` builds; `tsm-opt` lowers to the CRT symbols; FileCheck passes. |
| T1.3 `xta.fill` and verifiers | DONE | Builder fill test; ODS verifiers for alloc, copy, fill, and program_id. |
| T1.4 `xta` to `tx81` lowering | DONE | `xta-spm-allocate` and `xta-to-tx81`; FileCheck for memset, memcpy, rdma, wdma, barrier, and program_id. |
| T1.5 SPM allocator v0 | DONE | Sequential aligned offsets, capacity check, and `allocation.offset`. |
| T1.6 TX81 compile and Kuiper launch | DONE | RISC-V ELF path and device copy/fill on device 26. |
| T1.7 builder kernel parameters | DONE | `buffer_param` and `scalar_param`; 10 T0 tests pass. |
| T1.8 TIRX to `xta` emitter | DONE | `tilelang/tsingmicro/emit/emitter.py`; 5 emitter tests; the alloc kernel lowers through `tsm-opt` to `tx81`. |
| T1.9 kernel-argument lowering | DONE | `xta-to-tx81` rewrites the ABI to `(i64)` and loads memref pointers from 8-byte argument slots; FileCheck and device test pass. |
| T1.10 TX81 backend and JIT | DONE | `tx81` `BackendModule` on `ext_dev` + `tx81` key; emitter/tsm-opt ELF codegen; `txda` JIT adapter; `tilelang.compile(..., target="tx81", execution_backend="txda")` passes on device 26. |
| T2.1 float elementwise and broadcast | DONE | `xta.elementwise` + builder/emitter; `tx81.addvv`/`addvs`/... lowering; none/scalar/inner/outer broadcast on f16/bf16/f32; device tests pass. |
| T2.2 integer elementwise and rank-3 broadcast | DONE | i8/i32 are converted to f32 for CT vector arithmetic, then converted back; rank-3 inner/outer broadcast passes on device. |
| T2.3a unary elementwise | DONE | `xta.unary` abs/sqrt/rsqrt lowers to `tx81.absvv`/`sqrtvv`/`rsqrtvv` and `__AbsVV`/`__SqrtVV`/`__RsqrtVV`; f32 device tests and an f16 abs test pass. |
| T2.3b fused elementwise expressions | DONE | Expression trees in one `T.Parallel` store lower to existing `xta.elementwise`/`xta.unary` ops; K15 reuses each node's temporary in place, and K16 evaluates scalar/unary on a broadcast operand in its small shape. Device tests cover 1-D/2-D, unary, nested trees, broadcast+scalar, and i32. |
| T2.3b rank 4-5 and tail coverage | DONE | Rank-4/5 inner and outer broadcast plus non-divisible sizes (3x5, 7) pass in emitter and device tests; the rank-generic lowering needed no changes. |
| T3.1 reduce | DONE | `xta.reduce` lowers `T.reduce_sum/max/min` to `tx81.reduce_*`; the innermost axis uses an SPM scratch window plus `tx81.gatherscatter` to compact the engine's 16-byte-padded output. f32 `clear=True` device tests pass. |
| T3.3 scan (cumsum) | DONE | `xta.cumsum` lowers `T.cumsum` over the innermost axis to `__CumsumPad` (exclusive + totals) plus `tx81.addvv` for the inclusive result. f32 1-D/rank-2/rank-3 device tests pass, including in-place output. |
| T3.2 tile-region atomics | DONE | `xta.atomic` brackets DDR->SPM RMW with `__AtomicBarrierIn/Out`; f32 add/min/max and a 16-tile atomic add pass on device. The `txda` adapter now forwards the static `T.Kernel` grid extents. |
| T3.4 gather | N/A | TileLang has no generic gather frontend; not required. `tx81.gatherscatter` remains for internal stride copies. |
| T1.11 TX81 JIT disk cache | DONE | Cache entries hold `xta.mlir`, `tx81.mlir`, `llvm.mlir`, `kernel.ll`, `kernel.so`, and `params.json`; a disk hit skips tsm-opt and the ELF runs on device. |
| Dialect rename to `xta` | DONE | `xta.*` operations and attributes, `XtaDialect`, and `xta-*` passes. |
| TSM structural rename | DONE | `tsm_mlir`, `TileBuilder`, `tsm-opt`, `tsm-mlir`, `tilelang.tsingmicro.emit`, and `TSM_USE_MLIR`. |
| Build and test robustness | DONE | `tsm-opt` builds outside the main build; the runner auto-builds it; clean full build passes. |

Verified baseline:

- `./build_tsm_mlir.sh --main --full` succeeds and includes `tsm-opt`.
- `./build_tsm_mlir.sh --standalone --test` reports 10 passed.
- Project suite: 76 tests, 73 pass, 3 skip, 0 fail.

## T4 Completed Work

| Task | Status | Evidence |
| --- | --- | --- |
| T4.0 GEMM constraints | DONE | `tsm_mlir_tx81_gemm_constraints.md` records the confirmed slot order, `__Gemm` ABI, channel alignment, and the minimal 64³ configuration. |
| T4.1a minimal GEMM | DONE | `xta.gemm` + `TileBuilder::gemm` + emitter recognition of `tl.tileop.gemm`; `xta-to-tx81` emits `tx81.gemm` with `dims = [M, K, N]`; `tx81-to-llvm` emits the 19-argument `__Gemm` call. f16 and bf16, 16³ and 64³, pass on device 24 against a CPU reference. |
| T4.1b GEMM K > 64 | DONE | `xta-spm-allocate` reserves `M*K` elements for A (`gemm_a_scratch`); `xta-to-tx81` emits `tx81.channel_norm` (CRT `__ChannelNorm`, A as NHWC `n=1,h=1,w=M,c=K`, `c0_align=0`) plus a barrier, then points `__Gemm` at the blocked scratch. `tx81-to-llvm` calls `__ChannelNorm(src, dst, n, h, w, c, c0_align, bit_width)`. Transposed A/B with K > 64 were rejected at this stage (T4.4b lifts that restriction). Device 24: f16 16x16x128, 64x64x128, and 64x64x256 pass against a CPU reference; K = 16/64 and all transpose cases are unchanged. |
| T4.2 GEMM transposes and channel edges | DONE | All four `transpose_A`/`transpose_B` combinations pass on device 24 (f16 32x16x64, plus bf16 with both transposes) against a CPU reference. The verifier and emitter validate transposed stored shapes (`A = [K,M]`, `B = [N,K]`), enforce the operand-specific channel axis as a power of two in `[4,64]`. `enTransA == transpose_A`, `enTransB == !transpose_B` verified in lowering tests and on device. |
| T4.3a GEMM accumulation | DONE | The verifier and emitter accept `clear_accum=False` and forward `accumulate = !clear_accum`; `xta-to-tx81` maps it to `enPsum` with `psum = dst`. Device 24: two sequential GEMMs into one C fragment (`A1·B1 + A2·B2`) and a pre-initialized C (`C_in + A·B`) pass against a CPU reference on f16 16³. `en_psum = 0/1` confirmed in lowering tests. |
| T4.4a GEMM M up to 256 | DONE | The verifier and emitter accept M as a power of two in `[4, 256]`. M is a non-channel axis, so no layout work was added; only the range and SPM checks changed, and SPM capacity errors now report the requested bytes, capacity, and GEMM M/N/K. The per-tile (16 tiles x 3 MiB) peak check covers every reservation path and rejects oversized allocations/scratch before launch. Device 24: f16 128x16x16, 128x64x64, 256x16x16, and 128x128x16 (combined with the N > 64 path) pass against a CPU reference; M = 512 is rejected. |
| T4.4b GEMM transposes with K/N > 64 | DONE | Channel norm is now decided per operand from its own channel extent: A uses K (M when transposed), B uses N (K when transposed), and C uses N. Extents <= 64 are consumed directly; larger ones are re-laid through `__ChannelNorm` with NHWC `(w,c)` = `(M,K)`/`(K,M)` for A and `(K,N)`/`(N,K)` for B, and C is dechannel-normalized when N > 64. Scratch sizes are the stored element counts (`M*K`, `K*N`, `M*N` f32), independent of the transposes. The verifier/emitter replace the blanket transpose rejections with per-operand channel-range checks. Device 24: transA K=128 M=16 (no norm), transB N=128 K=16 (C dechannel only), transA K=128 N=128 (B norm), transA+transB 16x128x128 (B channel K=128 norm), transB K=128 N=16 (A and B norms), the previously rejected transA/transB N=128 cases, and a transposed N=128 accumulation case all pass against a CPU f32 reference with `atol=1e-3`. |
| T4-C f32 -> f16/bf16 requantization | DONE | A root f16/bf16 cast in a tile store is treated as a conversion store: the emitter evaluates the enclosed expression in f32, `xta-spm-allocate` reserves an f32 shadow for the narrow output (`f32_scratch`, last slot), and `lowerElementwise` computes in the f32 vector format and narrows with `tx81.fp32_fp16`/`tx81.fp32_bf16` (`__FP32_FP16`/`__FP32_BF16`, RND_NEAREST_EVEN). The elementwise verifier accepts f32 inputs with an f16/bf16 output and rejects mixed f16/bf16 plus f32 inputs. Device 24: 16x16x16, 64x64x64, and 16x128x128 (C dechannel) in f16 and bf16 match Torch's RNE cast element for element; lowering tests pin both conversion ops and `fmt = 5`. |
| T4-D padded remainder channels | DONE | Channel extents may be any value in `[4, 1024]` (M any value in `[4, 256]`); extents that do not match an alignment tier (4/8/16/32/64) are split into whole blocks plus a padded remainder block. `channelAlignTier`/`alignedChannelExtent`/`needsChannelNorm` in `xta-to-tx81` and `xta-spm-allocate` decide the norm and reserve the aligned scratch size, `tx81.channel_norm`/`tx81.dechannel_norm` receive the computed `c0_align`, and the CRT `__DechannelNorm` remainder offsets are fixed (`cx*h*w*base` source, `cx*base` dense destination). int8 keeps whole 128-wide K blocks (native-layout materialization) but accepts a partial N. Device 24: f16 K/N/M partial extents (70/50/100/1000), bf16 and f32, accumulation, epilogue, and int8 partial N match CPU references; lowering tests pin `c0_align` 8/64 and the padded shapes. |
| T4-E extended extents and int8 remainder K | DONE | M/N/K and every channel extent may now be any value in `[4, 16384]`, the NE instruction limit; the per-tile SPM check remains the gate. The int8 native layout supports remainder K blocks: `materializeNative` emits one gather-scatter for all whole 128-wide blocks plus one for `[remainder, W]` into the padded `(1, W, c0)` block, and the transpose scratch reserves `W*aligned(K)`. Device 24: f16 M=1024, K=2048/4096/1500 (1500 pads to 1536), N=2048, transposed A M=1020 (pads to 1024); int8 K=50/70/100/150/200/5000 through the norm, materialized-B, and materialized-A paths match exact int32 references. Lowering tests pin `c0_align = 32` and one gather-scatter per whole block plus the remainder. |

## Next Stage Task Board

Baseline: T2.1 is complete in the working tree; the project suite is at
76 tests (73 pass, 3 skip, 0 fail).

Status values: `NEXT` is the immediate task, `TODO` is queued, `BLOCKED`
waits on a predecessor, and `DONE` is verified.

### T1.8 TIRX to `xta` emitter (DONE)

Goal: turn a real TileLang TIRX `PrimFunc` into verified `xta` MLIR.

- [x] Add `tilelang/tsingmicro/emit/emitter.py` with an `emit_prim_func(func)` entry
  point.
- [x] Map `func.params` and `func.buffer_map` to `buffer_param` and
  `scalar_param`.
- [x] Keep `tir.Var` and `tir.Buffer` to `ValueHandle` mappings.
- [x] Lower `tl.tileop.copy` and `tl.tileop.fill` calls.
- [x] Lower `tirx.tvm_storage_sync("shared")` to `xta.sync`.
- [x] Lower `T.Kernel` grid variables to `xta.program_id`.
- [x] Lower TIR allocations from `alloc_shared`, `alloc_global`, and
  `alloc_local` to `xta.alloc`.
- [x] Map TIR storage scopes to `MemorySpace` and validate static shapes and
  identity layouts.
- [x] Reject unsupported loops, branches, and partial regions with actionable
  errors.
- [x] Add `testing/python/tsingmicro/test_emitter_t1.py` using real TileLang
  kernels.
- [x] Run the emitted IR through `tsm-opt --xta-spm-allocate --xta-to-tx81`.

Acceptance: a real TileLang copy/fill kernel emits a module that verifies and
reaches `tx81.rdma1d`, `tx81.wdma1d`, or `tx81.memset`.

### T1.9 Kernel-argument lowering (DONE)

- [x] Treat entry-block memref arguments as global buffers.
- [x] Load argument addresses from the Kuiper `void *args` buffer (8-byte
  slots).
- [x] Support `xta.copy` between kernel buffers and SPM.
- [x] Remove the temporary DDR base for parameter buffers.
- [x] Add FileCheck coverage for `func.func @kernel(%A: memref<...>, ...)`.
- [x] Add a device copy/fill test using kernel parameters.

Acceptance: a kernel with global buffer parameters lowers to `tx81` and runs
through `txda` on device 26.

### T1.10 TX81 backend and JIT registration (DONE)

- [x] Add the TX81 `BackendModule` with target kind, pipeline, and codegen
  hooks.
- [x] Pipeline: emit `xta`, `xta-spm-allocate`, `xta-to-tx81`,
  `tx81-to-llvm`, and RISC-V ELF.
- [x] Declare execution compatibility with the `txda` adapter.
- [x] Wire `tilelang.jit` to return a `TxdaModule`.
- [x] Add an end-to-end kernel test that launches on device 26.

Acceptance: a real TileLang copy kernel runs through `tilelang.jit` and
matches the reference. The TX81 backend matches TVM's generic `ext_dev` kind
with the `tx81` key because TVM has no native `tx81` kind.

### T1.11 TX81 JIT disk cache (DONE)

Goal: reuse TX81 kernels across processes while keeping the intermediate IR
available for inspection.

- [x] Route the `txda` execution backend through the shared `KernelCache`
  key/memory/disk logic instead of compiling on every request.
- [x] Persist `xta.mlir`, the pure `tx81` output (`tx81.mlir`), `llvm.mlir`,
  `kernel.ll`, `kernel.so`, `params.json`, and `manifest.json`.
- [x] Run tsm-opt twice so the pure `tx81` dialect is captured before
  `--tx81-to-llvm`; the post-`--tx81-to-llvm` module stays temporary.
- [x] Keep the shared cache's host-source slot with a one-line note, and
  rename the kernel source to `xta.mlir`.
- [x] Load a cached ELF through `TxdaKernelAdapter.from_database` without
  emitting or running tsm-opt.
- [x] Add a TX81 toolchain stamp to the key: TX81 Python sources, `tsm-opt`,
  `libvr.a`, the TX81 runtime static libraries, and LLVM tool metadata.
- [x] Write the extra IR files from `TxdaKernelCache` without changing the
  shared `KernelCache` save flow.

Acceptance: a second process compiles the same kernel from disk, and the loaded
ELF runs correctly on device.

### T2 Elementwise and broadcasting (IN PROGRESS)

T2.1 float path:

- [x] Add the `xta.elementwise` operation and builder/emitter support.
- [x] Add broadcast attributes: none, outer, inner, and scalar.
- [x] Lower add/sub/mul/div/max/min to `tx81.addvv`/`addvs`/... and CRT calls.
- [x] Test f16/bf16/f32 none/scalar/inner/outer on the device.
- [x] Cover rank 1 and rank 2 kernels.

T2.2 integer path and rank-3 broadcast:

- [x] Classify elementwise as CT-class compute (CT vector engine); GEMM/conv
  are NE-class.
- [x] Route integer elementwise through f32: `xta-spm-allocate` reserves f32
  shadows, `xta-to-tx81` emits int -> f32, the f32 vector op, and f32 -> int.
- [x] Lower the conversions to `__INT8_FP32`, `__INT32_FP32`, `__FP32_INT8`,
  and `__FP32_INT32`.
- [x] Test i8/i32 none and rank-3 inner/outer broadcast on the device.
- [x] Drop the core scalar SPM loop: its stores are not coherent with the
  CT/DMA queues, so a following WDMA can copy stale SPM.

T2.3a unary path:

- [x] Add the `xta.unary` operation with an abs/sqrt/rsqrt kind.
- [x] Recognize `T.abs`, `T.sqrt`, and `T.rsqrt` stores in one `T.Parallel`
  nest.
- [x] Lower to `tx81.absvv`/`sqrtvv`/`rsqrtvv` and
  `__AbsVV`/`__SqrtVV`/`__RsqrtVV` for f16, bf16, and f32.
- [x] Test f32 abs/sqrt/rsqrt and f16 abs on the device.

T2.3b fused expression trees:

- [x] Evaluate arbitrary arithmetic/unary expression trees in one
  `T.Parallel` store.
- [x] Materialize intermediate results in full-shape SPM temporaries and reuse
  the existing `xta.elementwise`/`xta.unary` lowering.
- [x] Scale a broadcast operand by a scalar (and apply a unary) on the
  operand's own small shape (K16); only combining two broadcast operands
  still zero-fills one side and adds the other.
- [x] Test fused 1-D/2-D, unary, nested trees, broadcast+scalar, and i32 on the
  device.
- [x] Cover rank-4/5 inner/outer broadcast and non-divisible tail sizes on the
  device; no lowering change was required.
- [x] Cover odd element counts (3x5 and 7) that are not multiples of the vector
  width.

Remaining (T2.3b):

- [x] Add transcendental and activation unaries: `exp`, `exp2`, `log2`, `ln`,
  `tanh`, `sigmoid`, `neg`, and `recip` (K18/K76); the legalized sigmoid
  arithmetic folds back to the single hardware op.
- [x] Rewrite a scalar left operand of a non-commutative operation
  (`c - x` -> `neg` + add, `c / x` -> `recip` + multiply) instead of silently
  swapping the operands (K80).
- [x] Widen an f16/bf16 input used by an f32 expression into an f32 shadow.
- [x] Device-verify softmax and RMSNorm end to end in f32/f16/bf16
  (`test_tsingmicro_softmax_norm.py`).
- [x] Support a non-contiguous broadcast operand through an explicit
  output-axis map (K71).
- [ ] Add a TileLang-level precision knob (equivalent to Triton's
  `PRECISION_MODE` 0/1/2) that trades speed for integer exactness. Mode 0 is
  the current f32 CT path. Modes 1 (balanced, i64 exact) and 2 (high precision,
  i32/i64 exact) need an exact integer elementwise path; the core scalar
  fallback is not DMA-coherent on this runtime.

Acceptance for the float path: broadcast elementwise kernels pass without a
scalar-loop fallback. Integer coverage now uses the same vector path after an
f32 conversion; fused-region coverage remains.

### T3 Reduce, Atomic, Scan, Gather (IN PROGRESS)

T3.1 reduce:

- [x] Recognize `T.reduce_sum/max/min` on shared buffers, including the
  generated shared -> fragment -> shared wrapper.
- [x] Add `xta.reduce` with sum/avg/max/min/mul kinds and map every axis.
- [x] Reserve a 16-byte-per-output SPM scratch window for innermost-axis
  reductions and compact it with `tx81.gatherscatter`.
- [x] Lower `tx81.reduce_*` and `tx81.gatherscatter` to the CRT.
- [x] Test 1-D full reduce, rank-2 both axes, rank-3 middle/last axes, max,
  min, and the `clear=False` rejection.
- [x] Accept f16/bf16 with a `4 * elementBytes` slot (K45).
- [x] Expand multi-axis `dim=(i, j, ...)` into a single-axis chain (K49).
- [x] Pad a non-tier channel extent to the next tier before the reduce and
  crop it afterwards (K73/K81), so non-tier trailing products up to 64 and
  non-tier innermost extents below 64 are expressible.
- [x] Issue a reduced extent above 64 once per leading row (K77).

T3.3 scan (cumsum):

- [x] Recognize `T.cumsum` on shared buffers for the innermost axis.
- [x] Reserve exclusive/total/scratch SPM windows and lower to
  `__CumsumPad`; add the source back for an inclusive result.
- [x] Support in-place output.
- [x] Test f32 1-D, rank-2 out-of-place/in-place, and rank-3 on the device.
- [x] Reverse cumsum via a mirrored Hillis-Steele suffix scan.
- [x] Non-innermost axes via a strided per-lane scan (K74).

T3.2 tile-region atomics:

- [x] Recognize `T.atomic_add/min/max` on tile regions and lower to
  `xta.atomic`.
- [x] Bracket the DDR->SPM RMW with `__AtomicBarrierIn/Out`; add the
  barrier/rdma/vector/wdma sequence.
- [x] Forward the static `T.Kernel` grid extents in the `txda` adapter.
- [x] Test f32 add/min/max and a 16-tile atomic add on the device.
- [ ] Element-form atomics (`T.atomic_add(dst[i], value)`) are rejected.

T3.4 gather:

- [x] Not required: TileLang exposes no generic `T.gather`/index-gather
  frontend (only CUDA `T.tma_gather4`). The existing
  `tx81.gatherscatter` stride copy stays available for internal use such as
  reduce compaction.

### T4 GEMM (IN PROGRESS)

T4.1a minimal GEMM:

- [x] Add `xta.gemm` (M/N/K i64, transpose flags, accumulate flag) with a
  verifier for static shapes, shape relations, f16/bf16 inputs, and the f32
  accumulator.
- [x] Add `TileBuilder::gemm` and its pybind binding.
- [x] Recognize `tl.tileop.gemm` slots 0-12 in the emitter and reject
  transposes, non-power-of-two/out-of-range dimensions, int8, and f32 inputs.
- [x] Lower `xta.gemm` to `tx81.gemm` with `dims = [M, K, N]`,
  `enPsum = !clear_accum`, `enTransA` unchanged, and `enTransB` inverted.
- [x] Lower `tx81.gemm` to the 19-argument `__Gemm` CRT call, with `dims` in an
  int32 array, `srcBias = psum = dst`, `batch = 1`, and bias/scale/relu off.
- [x] Keep `xta-spm-allocate` unchanged: v1 operands are already in SPM and no
  scratch is required.
- [x] Device-verify f16 64³, f16 16³, f16 32x16x64, and bf16 64³ against a
  CPU reference.

T4.2 transposes and channel edges:

- [x] Accept `transpose_A`/`transpose_B` in `GemmOp::verify`; validate stored
  shapes `A = [K,M]` / `B = [N,K]` when transposed and `C = [M,N]` always.
- [x] Enforce every consumed channel axis (A: K or M, B: N or K, C: N) as a
  power of two in `[4, 64]` with operand-specific diagnostics.
- [x] Pass the actual transpose flags from the emitter instead of rejecting
  them; keep the `clear_accum=True`-only restriction.
- [x] Confirm the engine mapping `enTransA == transpose_A`,
  `enTransB == !transpose_B` in lowering tests.
- [x] Device-verify all four transpose combinations on f16 32x16x64 and bf16
  32x16x64 with both transposes, plus rejection tests for an invalid B
  channel extent, an invalid transposed A channel extent, and accumulation.

T4.1b K > 64 via channel normalization:

- [x] Reserve `M*K` elements of SPM in `xta-spm-allocate` and record
  `gemm_a_scratch` on `xta.gemm` for K > 64.
- [x] Add `tx81.channel_norm` (src, dst, shape `[n,h,w,c]`, `c0_align`,
  `bit_width`) and lower it to `__ChannelNorm`; the A matrix maps to NHWC
  `n=1, h=1, w=M, c=K`, and `c0_align = 0` because K % 64 == 0.
- [x] In `xta-to-tx81`, emit channel norm plus a barrier for K > 64 and point
  `__Gemm` at the blocked `(K/64, M, 64)` scratch; leave K <= 64 unchanged.
- [x] Allow K as a power of two in `[4, 256]` while keeping M/N in `[4, 64]`;
  reject non-power-of-two K and `transpose_A`/`transpose_B` when K > 64.
- [x] Device-verify f16 16x16x128, 64x64x128, and 64x64x256 against a CPU
  reference, and add emitter/lowering checks for `tx81.channel_norm` and
  `llvm.call @__ChannelNorm`.

T4.3a accumulation:

- [x] Remove the `accumulate = true` rejection from `GemmOp::verify`.
- [x] Accept `clear_accum=False` in the emitter and forward
  `accumulate = !clear_accum`.
- [x] Confirm the lowering `enPsum = accumulate` with `psum = dst`.
- [x] Device-verify two sequential GEMMs into one C fragment and a
  pre-initialized accumulator against a CPU reference.
- [x] Add emitter/lowering checks for `accumulate = true` and `en_psum = 1`.

T4.4a M up to 256:

- [x] Extend the verifier and emitter M range from `[4, 64]` to `[4, 256]`;
  M is a non-channel axis, so no layout transform is needed.
- [x] Keep N and K in `[4, 256]`, transposes limited to N, K <= 64, and the
  transposed channel-axis limits at `[4, 64]` unchanged.
- [x] Report the requested bytes, capacity, and GEMM M/N/K when the SPM
  allocation or GEMM scratch reservation exceeds capacity; check the peak
  per function (= per tile), never across the 16 tiles.
- [x] Add rejection tests for an oversized shared allocation and for a
  scratch-only overflow, and document the 16-tile x 3 MiB constraint and its
  reference-backend comparison.
- [x] Device-verify f16 128x16x16, 128x64x64, 256x16x16, and 128x128x16
  against a CPU reference; add an M = 512 rejection test.

T4.4b transposes with K/N > 64:

- [x] Replace the blanket "reject transposes when K > 64 or N > 64" checks in
  `GemmOp::verify`, the emitter, `xta-spm-allocate`, and `xta-to-tx81` with
  per-operand channel checks: the channel extent must be a power of two in
  `[4, 64]` (direct) or a multiple of 64 up to 1024 (channel norm).
- [x] Compute A/B/C norms from each operand's channel extent and stored shape:
  A `(w,c) = (M,K)` or `(K,M)`, B `(w,c) = (K,N)` or `(N,K)`, C `(M,N)`.
- [x] Reserve A/B/C scratch only when the corresponding operand needs it;
  keep every reservation under the per-tile capacity check.
- [x] Keep the `enTransA = transpose_A`, `enTransB = !transpose_B` mapping and
  `dims = [M,K,N]`; keep the no-transpose N/K <= 64 fast paths unchanged.
- [x] Add emitter/lowering checks for the exact norm count and shapes in each
  transpose combination, and device-verify all required combinations plus
  transposed N=128 accumulation against a CPU reference.

T4.5 SPM bank-word alignment:

- [x] Confirm the hardware rule: every SPM pointer the NE reads or writes
  (A, B, C/psum) and every channel-norm scratch must be 256-byte aligned
  (SPM bank word = 2048 bit); document the manual/datasheet evidence and the
  Triton backend's matching `alignment = 256` pass.
- [x] Align every SPM allocation to at least 256 bytes in the emitter
  (`_alignment` returns `max(data_alignment, 256)`), and align
  `gemm_a/b/c_scratch` reservations to 256 bytes in `xta-spm-allocate`.
- [x] Reject misaligned GEMM operands in `xta-spm-allocate` with a clear
  error instead of silently computing on a misaligned bank word.
- [x] Device-verify 4³, 8³, 16³, 64³, a 64-byte bias buffer allocated before
  C (with an add-bias epilogue), and 64-byte buffers that shift the A, B, and
  B+C scratch start. All of these failed before the change.
- [x] Add lowering tests that assert 256-aligned allocation offsets/scratch
  and a rejection test for a hand-modified 64-byte-aligned GEMM.

T4.6 GEMM epilogues:

- [x] Support bias, scale, and relu as a tile elementwise pass on the C
  fragment after `T.gemm` (`c = max(c * scale + bias[j], 0)`); do not use the
  engine's fused bias/scale/relu parameters.
- [x] Confirm no explicit `T.sync_threads()` is needed: the NCC SPM busy-bank
  tracking orders the async GEMM before the CT elementwise pass.
- [x] Device-verify relu, bias, scalar scale, per-column scale, bias+relu,
  and scale+bias+relu on 16³ and 64³, plus bias+relu / full on N > 64
  (dechannel path), K > 64, and all transpose combinations.
- [x] Add emitter/lowering coverage (`test_emit_gemm_epilogue_sequence`,
  `test_gemm_epilogue_device`) and document the pattern and the unused engine
  epilogue parameters (K59).

T6.1 unified barrier-insertion pass (research):

- [x] Establish the barrier cost model: `tx81.barrier` -> `__Barrier` ->
  `RcsWaitfinish()` drains the worker's CT/NE/RDMA/WDMA/TDMA/SCALAR queues,
  so every barrier costs an overlap window; the synchronous `__GatherScatter`
  is safe but expensive for the same reason.
- [x] Record the hardware ordering model (NCC §6.1.1.5): queue-internal order,
  round-robin across queues, dependency release; SPM 48 logical banks and DMA
  16-entry address history; same-worker SPM ordering is hardware-guaranteed,
  cross-worker is not.
- [x] Study the Triton `tx81-insert-barrier` reference: interval-based membar
  analysis, suppression of tx/x tx and CPU/CPU pairs, DDR WDMA->RDMA hazards,
  loop-carried and kernel-entry rules.
- [x] Inventory the current hand-placed barriers in `XtaToTx81.cpp` and note
  that a pass must run at the tx81 level to see channel norm, gather-scatter,
  and fill staging.
- [x] Write the design proposal in `tsm_mlir_tx81_barrier_sync.md` (hazard
  rules R1-R8, migration plan, open questions). The finalized insertion
  rules (sync vs async gather-scatter, consecutive gap ops, dedup, gap-end)
  are the single source of truth in §5.3.
- [x] Implement the analysis-only pass (P1): `--tx81-insert-barrier` reports
  gap and DDR hazards with SPM intervals and engine classes
  (`test_tsingmicro_barrier.py`).
- [x] Implement insertion (P2): `analysis-only=false` inserts barriers at the
  reported points, deduplicating against an existing barrier directly before
  the sync point.
- [x] Remove the hand-placed lowering barriers (reduce gather-scatter, GEMM
  norm/dechannel) and enable the pass in the default pipeline (P3). The
  producer-side rule keeps the GEMM→dechannel barrier.
- [x] Cover the RISC-V CPU (SCALAR) SPM access: the outer-broadcast
  elementwise lowering reads SPM with `llvm.load`, bypassing the NCC queues.
  The pass now inserts a `cpu-sync` barrier before such a load when it
  overlaps a pending engine write. The address-disjoint concurrency
  assumption needs an experiment (K66).
- [x] Audit every tx81 op against the CRT queue/wait behavior and the manual
  rules (`tsm_mlir_tx81_barrier_sync.md` §5.6): same-queue and same-worker
  SPM hazards rely on the NCC; the async gather-scatter family is the only
  known gap. Found and fixed that `__Memcpy` is also an async gather-scatter
  command and must keep the gap barrier. Cross-worker access is limited to
  the atomic critical section (`__AtomicBarrierIn/Out`); `__Barrier` cannot
  synchronize workers.
- [x] Evaluate the async gather-scatter entry under the pass (P4): added the
  `--tx81-to-llvm=async-gather-scatter` switch (env `TSM_ASYNC_GATHER_SCATTER`,
  included in the cache key) and the matching `gather-scatter-async` pass
  option. The pass now inserts a gap barrier only for the async entry; the
  synchronous `__GatherScatter` already waits. Removed `analysis-only`. The
  full project suite passes in both modes, but the default stays synchronous
  because the Triton hang was observed only at flash-attn scale, which the
  current kernels do not cover.

T4-A int8 (W8A8) basics:

- [x] Accept int8 inputs with an int32 accumulator in the verifier, emitter,
  and lowering (`srcFmt = INT8`, `dstFmt = INT32`).
- [x] int8 uses the engine-native layouts only: A stored `[M, K]` and the
  right operand stored `[N, K]` (`transpose_B=True`). Reject `transpose_A`
  and row-major `[K, N]` B with actionable errors.
- [x] int8 channel checks use the 128-element alignment base for A/B; C is
  int32 and keeps the 64 base (N > 64 dechannel is reused).
- [x] Device-verify 16x16x16, 64x64x64, 16x16x128, and 16x128x128 against an
  exact int32 CPU reference; assert `src_fmt = 0` / `dst_fmt = 4` in
  lowering tests and keep the row-major-B / transposed-A rejections.

T4-A2 f32 (TF32) inputs:

- [x] Accept f32 inputs with an f32 accumulator in the verifier, emitter, and
  lowering; map the engine `srcFmt` to TF32 (6) and keep `dstFmt = FP32 (5)`.
- [x] Keep the 64-element channel base (32-bit format) and the existing
  channel-norm/dechannel paths (`bit_width = 32`); all four transposes are
  supported.
- [x] Device-verify 16³, 64³, K=128, N=128, and the three transpose
  combinations with exact integer inputs, plus a random-float case within
  the TF32 tolerance (2e-2). Assert `src_fmt = 6` / `dst_fmt = 5`.

T4-B int8 128-wide norm and native-layout materialization:

- [x] Allow int8 channel extents that are multiples of 128 up to 1024 and
  route them through the 128-wide channel norm (`bit_width = 8`); device
  verify K=256/512/1024 and N=128 with K=256.
- [x] Materialize transposed A `[K, M]` and row-major `[K, N]` B into the
  native blocked `(K/128, W, 128)` layout with one gather-scatter; the GEMM
  then uses `en_trans_a = en_trans_b = 0`. Reserve `M*K` / `N*K` bytes of
  A/B transpose scratch at 256-byte alignment.
- [x] Device-verify row-major B, transposed A, both together, and the
  dechannel combinations (exact int32 reference).
- [x] Quantized epilogue: support the int32 accumulator dequantized to f32
  with a per-column scale and bias through a tile elementwise pass. The
  emitter accepts an int->f32 `Cast`; `xta-spm-allocate` reserves f32 shadows
  for integer inputs and the lowering emits `tx81.int32_fp32` before the
  f32 vector ops. Device-verify 16³, 16x128x128, and 64³ against a CPU
  reference.
- [x] Requantize the f32 epilogue result to int8: the emitter treats a root
  int8 `Cast` as a conversion store (evaluating the enclosed expression in
  f32), and the integer lowering emits `tx81.fp32_int8` after the f32 math
  (truncation / RND_ZERO, hardware saturation). Device-verify 16³,
  16x128x128, and 64³ against a truncating CPU reference.
- [x] f32 -> f16/bf16 requantization (T4-C: `tx81.fp32_fp16`/`fp32_bf16`).
- [ ] Faster int8 native-layout copy (see the performance backlog entry:
  the hardware `Nchw2nhwc` layout transform).

Queued performance work (recorded 2026-11-05):

- [ ] The int8 native-layout materialization copies each element with a
  1-byte-block gather-scatter, which is slow. A faster path exists in
  `tx81-intrisic`: `RcsDataMove::Nchw2nhwc` (opcode `T_T_nchw2nhwc`) is a
  hardware layout transform. Viewing B `[K, N]` as NCHW with
  `(n = K/128, c = 128, h = 1, w = N)` and the destination as NHWC with
  `(n = K/128, h = 1, w = N, c = 128)` produces exactly the blocked
  `(K/128, N, 128)` layout in one instruction (a single block when K <= 128,
  where the result is the row-major `[N, K]`). The same mapping applies to a
  transposed A `[K, M]`. Needs a CRT `__Nchw2nhwc` wrapper, a txt op plus
  lowering, barrier-gap classification, and device verification.
- [ ] `RcsDataMove::TensorNom` (opcode `T_T_channelnorm`,
  `__datamove_tensornom`) is a hardware channel-norm. The CRT
  `__ChannelNorm`/`__DechannelNorm` currently compose gather-scatter calls;
  they could switch to `TensorNom` after confirming its shape convention,
  which would also speed up the normal channel-norm paths.
- [ ] `__Transpose` itself stays unusable for matrix transposes (K68).

Queued task: `__Transpose` (DataMove H/W transpose) support:

- [ ] Scope: the CRT `__Transpose` transposes the H/W axes of an NHWC
  `[N, H, W, C]` tensor while keeping the channel vector contiguous. The
  descriptor uses `get_aligned_ck(C, fmt)` (tiers 4/8/16/32/64/128 and their
  multiples), so C must be aligned; it is not a general matrix transpose
  and cannot materialize the int8 GEMM native layout (K68).
- [ ] Re-add a `tx81.transpose` op + `__Transpose` lowering, with verifier
  checks for the aligned channel tier, 16-bit dimensions, fmt, and
  non-overlapping src/dst.
- [ ] Recognize the frontend pattern (`dst[i,j] = src[j,i]` or a transposed
  `T.copy` region) on NHWC buffers with an aligned channel; reject otherwise.
- [ ] Classify the async DataMove as a barrier gap (same rule as
  gather-scatter) and reserve 256-byte-aligned SPM for src/dst.
- [ ] Device tests: `[H,W,C] -> [W,H,C]` for C = 4/8/16/64 (f16/f32/int8),
  plus unaligned-C and oversized-dimension rejections; document the
  distinction from a matrix transpose.

Remaining (T4.1a+):

- [ ] Performance only: fuse the bias/scale/relu epilogue into `__Gemm`
  (K59) and replace the int8 gather-scatter materialization with a
  hardware path once the vendor fixes the int8 transpose (K67/K68) and the
  TDMA layout transform contract/timeout (K69, `tsm_mlir_tx81_dma.md`).
- [ ] Extents above the NE instruction limit of 16384 are rejected; they
  also do not fit the per-tile SPM budget.

Update this board and append a progress-log entry whenever a task starts,
finishes, or changes scope.

## T0 Checklist

- [x] `xta` dialect TableGen definitions
- [x] C++ dialect library with `program_id`, `alloc`, `copy`, `barrier`
- [x] C++ `TileBuilder` with `ValueHandle`, `verify_and_print`, `run_pipeline`
- [x] pybind module `tilelang_tsm_exchange`
- [x] Python loader `tilelang/tsingmicro/emit/`
- [x] `TSM_MLIR_ONLY=1` light import path
- [x] Main CMake `TSM_USE_MLIR` option and separate shared library
- [x] Install target `tilelang/lib`
- [x] Loader searches the installed `tilelang/lib`
- [x] pybind11 added to build and development requirements
- [x] In-tree `add_subdirectory` simulation builds and imports
- [x] TVM submodule initialized at `4211874e9e4b8770fd20ad0d98ab80afd1df5028`
- [x] Full main build with the TVM submodule (`TSM_USE_MLIR=ON`)
- [x] Wheel packaging verification

## T0 Test Status

| Test | Status |
| --- | --- |
| C++ dialect smoke test (`xta-dialect-test`) | Passing |
| Python builder construction and verification | Passing |
| Unknown dtype rejection | Passing |
| Invalid value handle rejection | Passing |
| Standard `canonicalize` pipeline | Passing |
| Main-package light import | Passing |
| Kernel buffer parameters | Passing |
| Kernel scalar parameter | Passing |
| Invalid buffer parameter rejection | Passing |
| Invalid scalar parameter rejection | Passing |

Current Python result: 10 passed.

## Progress Log

### 2026-11-13: GEMM 性能复测（K85 之后）

- `tsm_mlir_tx81_gemm_perf.md` 新增 §6：commit `52930095` 上重测 f16/bf16/f32
  各 6 个 shape，口径与 §3 的旧基线完全一致（best-vs-best、22 个 tile 配置
  扫描、TileLang 侧融合 ReLU）。
- f16 中位加速 1.66x → **2.23x**、bf16 1.66x → **1.77x**；f32 1.57x → 1.56x。
  最大变化是 1024³ f16 1.1854 → 0.7273 ms（-39%，该 shape 的 K 循环只有
  2 步，K85 收益接近理论上限）；大 shape 稳定提升 8–11%。
- 三张卡（24/25/26）并行，各自独立 `TILELANG_CACHE_DIR`（冷缓存）与独立
  `FLAGGEMS_DB_URL`，互不干扰。

### 2026-11-13: K85 — keep the blocked GEMM accumulator across the K loop

The tiled GEMM re-primed and dechannel-normalized its C scratch on every K
step, so a 4-step loop paid four `__ChannelNorm` + four `__DechannelNorm`
plus the barriers around them.

- `xta.gemm` gained optional `c_prime` / `c_drain` (absent means true, i.e.
  the single-GEMM behaviour). The emitter sets `c_prime = (index == 0)` and
  `c_drain = (index == last)` for a GEMM that accumulates inside an unrolled
  loop whose body is exactly one GEMM and never clears that GEMM's output;
  anything else keeps the per-step form.
- `XtaSpmAllocate` reserves the chained accumulator at the top of the SPM and
  caps the per-op scratch arena below it, so no other op's scratch can be
  aliased over it.
- 2048-cubed tile `(256,512,512)`: `channel_norm` 12 -> 9, `dechannel` 4 -> 1,
  `barrier` 12 -> 6; latency 1.1515 -> 1.0005 ms (+15.1%). 4096-cubed
  7.6960 -> 6.9500 ms (+10.7%).
- Enabled by default; `TSM_BLOCKED_ACCUM=0` restores the per-step form and is
  recorded in the kernel cache key.
- Validation: the full TX81 suite 581 passed (1948 s, device 24,
  `TSM_ASYNC_GATHER_SCATTER=1`) with the chain switched on, and
  `test_tsingmicro_gemm.py` 203 passed with the new default and a cold cache.
- Design notes: `tsm_mlir_tx81_gemm_layout_native.md` §4ter, which also
  records why the companion idea (staging straight into the blocked layout)
  cannot work: RDMA/WDMA are packed on the SPM side and the only two-sided
  engine is SPM-to-SPM.

### 2026-11-13: Kcore firmware review — corrected worker/tile model

Reviewed `tx81_kcore/tx8-yoc-rt-thread-smp` (firmware) to settle how a
command reaches a specific tile.

- **Correction**: the "3 workers" reading was wrong. Each of the 16 tiles
  (4x4 per chip) runs its own kcore firmware instance on its own RISC-V
  C908 (dual hardware-thread SMP), with its own SPM, ringbuffer and NCC.
  Tile and worker are 1:1 (`doc/design.md` §2.3).
- The instruction's `I_WORKER0/1/2` bits select a register window inside the
  tile (`NCC_ADDR + (workerid % 3) << 20`), not a tile; TileLang, Triton and
  the firmware all leave them at 0.
- Block dispatch is a static partition, not a scheduler: `get_blocks()` in
  `triton_dev.c` gives each tile `total/16` blocks (or one block for
  `tile < total` when there are fewer than 16), then loops `__set_pid(x,y,z)`
  plus the kernel body per block.
- Consequences for the compiler: parallelism is capped at min(blocks, 16);
  a grid with fewer than 16 blocks leaves tiles idle; `__Barrier` drains only
  the local tile, so barriers never synchronize across tiles.

Updated `tsm_mlir_tx81_worker_tile_model.md` (chip/tile topology diagrams,
the command path, and a block-to-tile partition table with per-grid examples)
and corrected the stale paragraph in `tsm_mlir_tx81_barrier_sync.md` §2.

Device 24 validation of the 512-cubed `copy_region` offset fix: the previously
wrong tiles `(256,512,512)`, `(128,512,512)` and `(256,512,256)` are exact, and
the full TX81 suite is **581 passed, 0 failed, 0 skipped** (1947 s).

### 2026-11-13: Worker/tile model and native GEMM layout design docs

- New [`tsm_mlir_tx81_worker_tile_model.md`](tsm_mlir_tx81_worker_tile_model.md):
  the worker / command-queue / tile hierarchy, with a diagram and tables.
  Facts backed by source: instructions carry a 2-bit worker id
  (`OP_INSTR_WORKER`, bits 8-9, `set_ncc_reg` windows by `workerid % 3`) but
  no tile id; `__Barrier` is `RcsWaitfinish`, a whole-worker drain with no
  per-queue wait primitive; 16 tiles each own 3 MiB of SPM and capacity is
  checked per tile. Explicitly lists what is still unconfirmed (block-to-tile
  mapping, how many blocks share a worker, whether block command streams
  interleave) and the grid-scaling experiment that would settle it.
- New [`tsm_mlir_tx81_gemm_layout_native.md`](tsm_mlir_tx81_gemm_layout_native.md):
  plan to remove the compiler-introduced layout transforms from the K loop
  instead of gambling on the NCC dependency window. Staging writes the
  blocked layout directly through the existing 4-D descriptor, and the
  accumulator stays blocked across the loop; with no gather-scatter in the
  loop, no gap rule fires and the barriers disappear by construction.
- Fixed a real correctness bug found during the 512-cubed investigation:
  `xta.copy_region`'s fully-contiguous branch used the buffer base address and
  dropped the (dynamic) start offset, so a tile spanning the whole matrix made
  every block write block 0. The offset is now folded in before the branch.
  Device 24: the previously wrong tiles are exact and four regression tests
  were added.

### 2026-11-12: Runtime-allocated outputs (K26)

- `TxdaKernelAdapter` now allocates output parameters: an eager `T.empty()`
  return or `out_idx=` makes the caller omit them, and the adapter allocates
  with the parameter's shape/dtype on the input's device, launches, and
  returns the tensor (a list for multiple outputs).
- `out=` reuses a caller buffer and validates its shape and dtype, which keeps
  allocation out of a timing loop. The output may appear before the inputs in
  the signature; inputs are matched in parameter order.
- Symbolic output shapes are rejected with an explicit message (the emitter
  requires static shapes); pass the buffer explicitly in that case.
- Tests: `test_jit_allocates_returned_output`,
  `test_jit_out_reuses_a_caller_buffer`, `test_jit_out_validates_shape_and_dtype`,
  `test_jit_allocates_output_before_inputs`, `test_jit_allocates_multiple_outputs`,
  `test_jit_checks_the_input_count`. Device 23: 14 passed in
  `test_tsingmicro_jit.py`, both cold and with a warm disk cache.
- This also removes the benchmark's asymmetry: FlagGems' `torch.mm` allocates
  its output per call, so a future `out_idx`-based comparison can match it
  exactly (`tsm_mlir_tx81_gemm_perf.md` §2).

### 2026-11-12: GEMM 性能基线（TileLang vs FlagGems）

- 新增 [`tsm_mlir_tx81_gemm_perf.md`](tsm_mlir_tx81_gemm_perf.md)：设备 23 上
  f16/bf16/f32 各 6 个 shape 的 best-vs-best 基线（TileLang 扫 22 个 tile
  配置，FlagGems 用自身 autotune）。
- 结论：1024³ 及以上 TileLang 领先 1.19x–3.81x（中位 1.5x–1.9x），2048³ 最大
  （约 3.8x）；512³ 两者持平（0.98x–1.23x）且噪声大，首轮出现的 bf16 0.26x /
  f32 0.78x 未能复现，判为测量干扰。
- 大 shape 的稳定赢家是单 stage、大 block_K 的 `(256,512,512,1)`（f16/bf16）
  与 `(256,512,256,1)`（f32）。
- 脚本 `/login_home/chengwei/workspace/tests/tilelang_gemm_test.py` 已修：
  支持 f16/bf16/f32、显式传 C（K26）、按 dtype 取 rtol、删除依赖
  `adapter.last_diagnostics` 的 device-only 计时、去掉 `return C`。
  FlagGems 需 `FLAGGEMS_VENDOR=tsingmicro`（`tsm_smi` 版本字符串不匹配）。
- 期间还修了 `copy_region` 的一个配置缺口：当 tile 恰好等于整个矩阵时，
  `by*bm` 是动态下标，emitter 无法判定"整块"，源/目的两侧形状都等于
  extents 会被 verifier 拒绝；现在这种全连续情形直接走 1-D 连续拷贝。
  该修复让 512³ 上的 `(256,512,512)`、`(512,512,*)` 等配置重新可用。

### Tiled GEMM 4-D descriptor fix (device 23)

The first device run of the tiled GEMM took the card down with
`NPU SPM DBE ECC Error` (0x0D00C109), `NPU LSU RDMA Timeout` (0x0D00C004) and
`AP Kernel Run Timeout` (0x0F00000B). The cause was the strided DMA
descriptor, not the tiling:

- `tx81.rdma4d`/`wdma4d` lowered a 2-D tile with `iterations = [N, 0, 0]`,
  padding the unused descriptor axes with zero.
- `tx81-intrisic/instr_rcs1/src/instr_adapter.c` shows what the entry point
  expects: `__set_rdma_config` stores `instr->param.iterationN = iterationN - 1`
  and the same for WDMA. `iteration = 0` therefore reaches the hardware as
  `0xFFFFFFFF` blocks, so the engine walks far past both the SPM tile and the
  DDR region.
- `__calc_stride_mem_size` only accounts for an axis when its `iteration > 1`,
  so an unused axis must be `(stride = 0, iteration = 1)`. The vendor's own
  `__Rdma4d` call passes each axis extent (>= 1), never 0.
The full contract is written up in `tsm_mlir_tx81_dma.md` §7.
- Strides stay in elements: `__set_rdma_config` does not scale by `fmt2size`
  (only the `src_end`/`dst_end` range computation does), and the destination
  is packed over `iteration0 * iteration1 * iteration2 * elem_count`.

Fixed by padding the unused descriptor axes with `(0, 1)`, so a 2-D tile emits
`iterations = [rows, 1, 1]`, `strides = [row_pitch, 0, 0]`. Device 23:
`128x128x256` tile 64x64x64, `256x256x256` tile 128x128x64 (the crashing
configuration) and `512x512x512` tile 256x256x128 all match a CPU reference
for f16; the 256-cube also passes for bf16 and f32. The full TX81 suite on
device 23 is **571 passed, 0 failed, 0 skipped** (1904 s).

`TSM_STRIDED_DMA_ROWS=1` (pass option `strided-dma-rows`) switches to one 1-D
DMA per outer row for comparison; it is recorded in the kernel cache key.

### 2026-11-12: Block-tiled GEMM (strided region copy and loop unrolling)

- The backend accepted only whole-problem GEMM before this: `xta.copy` took
  whole buffers, there was no K loop, and the emitter rejected every
  non-thread-binding loop. A CUDA-style tiled kernel (block grid, `T.Pipelined`
  K loop, `T.copy(A[by*bm, k*bk], a)`) failed at emission.
- `xta.copy_region` (new) copies a rectangular region: it carries the flat
  element offsets (`i64` SSA values), the extents, and both buffers' element
  strides. The lowering emits one strided DMA per region; a region that is
  fully contiguous on both sides still uses the plain 1-D transfer.
- `tx81.rdma4d`/`tx81.wdma4d` (new) wrap the CRT `__Rdma4d`/`__Wdma4d`
  descriptors: an innermost count plus three (stride, iteration) pairs from
  the DDR side. `InsertBarrier` analyzes their SPM range as
  `count * product(iterations)`.
- The emitter unrolls static serial loops (cap 1024), binding the loop
  variable to a constant while it evaluates the copy offsets, so the K loop
  becomes one copy/gemm sequence per step. Program-id terms in an index become
  `arith` mul/add in the emitted module, so `A[by*bm, k*bk]` carries a runtime
  offset.
- `T.copy` from a partial global region with no SPM side is still rejected
  with a dedicated message; `T.fill` remains whole-buffer.
- `T.Pipelined(num_stages=N)` is accepted and unrolled in order but the stages
  are not double-buffered yet, so consecutive iterations reuse the same SPM
  tile and the barrier pass serializes them. Overlap is a follow-up.
  (Superseded by K86, which rotates the staging slots by `num_stages`; see
  `tsm_mlir_tx81_pipeline.md` §9. The rest of this entry still describes the
  state at the time.)
- Tests: `test_emit_tiled_gemm_regions`, `test_emit_tiled_gemm_dtypes`,
  `test_lower_tiled_gemm_strided_dma`, `test_lower_tiled_gemm_crt_calls`, the
  updated T1 loop/region tests, and a `test_tiled_gemm_device` case per dtype.
  Full TX81 suite on device 23: **571 passed, 0 failed, 0 skipped**
  (1904 s). Host-only suite: 214 passed, 357 skipped.
- The 4-D descriptor contract (units, `iteration = count - 1`, unused-axis
  padding, direction, tile mapping) is written up in
  `tsm_mlir_tx81_dma.md` §7.

### 2026-11-12: Dual-broadcast materialization (K82) background, baseline, and goal

- Opened
  [`tsm_mlir_tx81_dual_broadcast.md`](tsm_mlir_tx81_dual_broadcast.md) for
  the K16 leftover: two broadcast operands still pay a full-shape zero fill
  plus a broadcast add before the real op. Registered as **K82**.
- Baseline measured with `dev_dbg/elementwise/probe_dual_broadcast.py`
  (f32 16x8 unless noted): `a[i] + b[j]`, `a[i] * b[j]`, and `a[i] - b[j]`
  all emit `alloc = 5` (a, b, c + **2 full-shape temporaries**),
  `fill = 1`, `elementwise = 2`; `a[i] * 2.0 + b[j]` (K16) is 6/1/3;
  `a[j] + b[k]` over rank 3 (general x inner) is 7/2/3 with 4 temporaries;
  `a[i,k] + b[i,j,k]` (axes x full) is the ideal shape at 3/0/1.
- `_expand_broadcast` allocates both temporaries with `_new_temp` and never
  registers them in `_reusable_temps`, so K15's in-place reuse does not
  mitigate this path; the allocator's liveness (T5.2) is the only overlay.
- Refined cost conclusion: the current path is one DataMove memset pass plus
  two CT vector passes. Destination-aware materialization removes the two
  temporaries (5 -> 3 allocs) but not a pass; three passes is the floor of the
  current dialect, because the only copy-with-broadcast primitive is
  `fill(0) + add`. Dropping to two or one pass needs a broadcast-copy op or a
  two-broadcast `xta.elementwise` (both currently deferred).
- Also records: which side is materialized is decided by operand order, not
  cost, although an inner expansion is pure VV while an outer expansion adds
  `spm_invalidate` + per-row CPU loads; the store-level in-place aliasing
  check that destination-aware expansion requires; and the fact that device
  coverage of this path is indirect today
  (`test_elementwise_scalar_broadcast_chain_device`).
- Implementation not started; status OPEN / NEXT with the baseline pinned.

### 2026-11-12: K82 dual-broadcast materialization (A + C) implemented

- Destination-aware expansion (A) + inner-side-first (C), extended to
  `general` and `axes`. Two broadcast operands now expand one side into the
  output buffer, so no full-shape temporary is needed.
- `_emit_binary` passes the output as the expansion destination only when the
  store does not read it (`_collect_reads` over the store expression) and it is
  not one of the node's own operands (`_expansion_dest`), so a K15 in-place
  temporary is never zero-filled.
- `_combine_dual_broadcast` + `_choose_expanded_side`: commutative operations
  expand the cheaper side (inner = pure VV; outer adds `spm_invalidate` plus
  per-row CPU loads); non-commutative ones always expand the left operand.
- `_expand_broadcast_into` fills and adds in place, and `_expand_broadcast` now
  allocates one buffer instead of two, which also halves each K14 middle-axis
  chain.
- Fixed a pre-existing silent operand reversal in the elementwise pairing:
  `b[j] - a[i,j]`, `b[j] / a[i,j]`, `a[i,k] - b[i,j,k]`, and general-on-the-
  right `a[j] - b[k]` lowered as `a - b` (the full operand was always put
  first). `_combine_elementwise_operands` now takes the operation and refuses
  the reorder for `sub`/`div`; the broadcast side is materialized first instead.
- Counts (`probe_dual_broadcast.py`, f32 16x8): `a[i] +/-/* b[j]` 5/1/2 ->
  **3/1/2** (f32 and i32); `a[i] * 2.0 + b[j]` 6/1/3 -> **4/1/3**;
  `a[j] + b[k]` and `a[i,k] + b[j]` 7/2/3 -> **4/2/3**. The lowered form stays
  one memset plus VV/VS runs, and `xta-to-cpu` still accepts it.
- Tests: `test_emit_dual_broadcast_uses_output`,
  `test_emit_dual_broadcast_expands_inner_side`,
  `test_emit_keeps_operand_order_for_broadcast_left`,
  `test_emit_middle_broadcast_uses_output`,
  `test_emit_noncontiguous_broadcast_uses_output`,
  `test_emit_does_not_fill_a_read_output`,
  `test_lower_dual_broadcast_uses_only_spm_runs`, and the updated K16 count.
- CPU numeric check through the second backend:
  `test_second_backend_dual_broadcast` and
  `test_second_backend_broadcast_left_sub` run the same emitted `xta` module
  with `mlir-runner`, covering the in-place expansion and the operand order.
- Device verification on device 26:
  `test_tsingmicro_elementwise.py` 90 passed, 0 failed, including
  `test_elementwise_dual_broadcast_device` (add/sub/mul x f32/f16/bf16/i32,
  12 cases), `test_elementwise_broadcast_left_sub_device`, and
  `test_elementwise_inplace_broadcast_device`; `test_tsingmicro_softmax_norm.py`
  12 passed, so the outer-broadcast invalidate/ordering path is unchanged.
- Full device suite on device 25: **563 passed, 0 failed, 0 skipped**
  (1870 s), including `test_tsingmicro_gemm.py` 186 passed and
  `test_tsingmicro_atomic.py` 14 passed. K82 is resolved.
- Device note: an earlier attempt on device 26 dropped the device during the
  atomic suite and a later GEMM epilogue run wedged that driver (processes
  stuck in uninterruptible sleep). The same suites pass in full on device 25,
  so this was a device-26 state issue; those kernels contain no elementwise
  store and do not exercise the changed expansion.
- Follow-up profile (`bench_dual_broadcast.py`, device 25, store-only f32):
  dual 163.7 us vs full+inner 139.6 us at 64x256 (1.17x), and 206.2 vs
  172.2 us at 128x1024 (1.20x). The remaining memset plus expansion pass is
  therefore not hot enough to justify a broadcast-copy or two-broadcast
  dialect form; the extension stays deferred.

### 2026-11-11: K15/K16 fused-expression temporaries

- K15: the emitter tracks the temporaries of the current store and reuses the
  one that feeds the next node as that node's in-place output. A linear chain
  such as `((a*2+b)*3-a)` drops from three full-shape temporaries to one
  (4 allocations for a, b, c and the chain instead of 6). In-place vector ops
  were verified on the device for unary (exp/sqrt/neg) and fused binary ops,
  including the integer f32-shadow path.
- K16: a scalar applied to an inner/outer/axes/general broadcast operand is
  now evaluated on the small operand shape and stays a broadcast operand, so
  `a[i] * 2 + b[j]` no longer scales a full-shape materialization; a unary
  over a broadcast operand is handled the same way. Combining two broadcast
  operands still materializes one side with a zero fill plus a broadcast add.
- A store-root conversion (narrow/integer store cast) materializes a
  broadcast result to full shape before the conversion store.
- Tests: `test_emit_reuses_fused_temporaries`,
  `test_emit_scales_broadcast_operand_in_place`,
  `test_elementwise_fused_chain_device`,
  `test_elementwise_scalar_broadcast_chain_device`,
  `test_elementwise_inplace_unary_device`,
  `test_elementwise_inplace_integer_device`.
- Full TX81 device suite on device 12: 540 passed, 0 failed, 0 skipped (the
  previous run was 529).

### 2026-11-11: P second-backend spike (xta to host MLIR)

- Added the `--xta-to-cpu` pass in `lib/Conversion/XtaToCpu`. It consumes the
  same `xta` module the TX81 backend consumes and lowers `xta.alloc`,
  `xta.copy`, `xta.fill`, `xta.elementwise` (none/scalar/inner/outer/axes),
  `xta.unary` (f32), `xta.program_id`, and `xta.sync` to
  `memref`/`scf`/`arith`/`math`; every other xta op, a non-`row_major`
  layout, a non-identity memref, a mismatched broadcast shape, and a non-f32
  unary fail with an explicit diagnostic.
- The tests emit real TileLang copy/fill/elementwise/unary kernels, lower the
  interface IR, finish the standard MLIR-to-LLVM pipeline, and execute it with
  `mlir-runner` against a checksum computed from the input pattern. They also
  assert that the emitted `xta` IR contains no `tx81.` operation and no CRT
  symbol.
- The target is host MLIR rather than `hivm`/`nvvm` because this checkout has
  no Ascend or NVIDIA toolchain; the spike validates the interface contract,
  not a production CPU backend. See `tsm_mlir_second_backend.md`.
- Full TX81 device suite: 530 passed, 0 failed, 0 skipped (the previous run
  was 519).

### 2026-11-11: K73/K81 padded reduce for non-tier channel extents

- `xta.pad` (new) changes the innermost lane width of a buffer: a wider
  destination is filled with a neutral value and the source rows are copied
  at the lane start with one strided copy; a narrower destination crops. Its
  verifier checks the lane count, the fill value, and the element type.
- The reduce planner now returns `(axis, pad_target)` steps. A non-innermost
  step whose trailing product is not a channel tier is padded to the next
  tier, reduced, and cropped; a multi-axis chain prefers orders with no
  padding and then the smallest padded footprint (K73).
- Probing the innermost path found the same defect below 64: extents 1, 2, 3,
  5, 6, 7, 9-12, 15, 17, 20, 24, 28, 31, 33, 40, 48, and 63 silently returned
  wrong values (only exact tiers and extents above 64 were correct). The
  innermost step now pads a non-tier extent the same way (K81).
- `avg` is not padded on the innermost axis (padding would change the
  divisor); a non-tier trailing product above 64 is still rejected because
  the engine layout above one 64-wide block is not characterized.
- Device: `test_reduce_unaligned_multi_axis_device` (global-pool
  `[2, 7, 7, 3]` -> `[2, 3]`, sum/max/min, f32/f16/bf16),
  `test_reduce_innermost_unaligned_device` (cols 1/2/3/5/6/7/12/20), and the
  `sum_axes02`/`sum_first_unaligned` cases in `test_reduce_device`; lowering:
  `test_emit_pads_unaligned_trailing_extent`,
  `test_reduce_rejects_unpaddable_trailing_extent`.
- Full TX81 device suite: 519 passed, 0 failed, 0 skipped (the previous run
  was 483).

### 2026-11-11: K71 non-contiguous elementwise broadcast

- `xta.elementwise` gains an `Axes` broadcast kind and an `axes` attribute
  carrying the broadcast operand's output-axis map. The lowering splits the
  output at the gap axes and emits contiguous VV/VS runs; a middle broadcast
  therefore reduces to inner/outer leaves without a full-shape temporary.
  Integer elementwise reuses the same recursion on its f32 shadows.
- The emitter classifies non-contiguous operand axes as `axes` (ascending
  order is required), materializes a scalar or inner/outer side to full shape
  first, and carries an axes operand through a widening cast to the consuming
  op.
- Unsupported cases fail with actionable errors: a unary over a
  non-contiguous operand and two non-contiguous operands per op.
- Device: `test_elementwise_noncontiguous_broadcast` (rank 3),
  `test_elementwise_noncontiguous_trailing_gap` (rank 4),
  `test_elementwise_noncontiguous_scalar`, and
  `test_elementwise_noncontiguous_i32` (f32/f16/bf16); lowering:
  `test_emit_noncontiguous_broadcast`, `test_lower_noncontiguous_broadcast`,
  `test_lower_noncontiguous_trailing_gap`, `test_lower_noncontiguous_scalar`.
- Full TX81 device suite: 483 passed, 0 failed, 0 skipped (the previous run
  was 467).

### 2026-11-11: K74 non-innermost cumsum

- `__CumsumPad` now scans any axis. A non-innermost axis is viewed as
  `[outer, extent, inner]`: each block performs a strided Hillis-Steele scan
  over `extent` rows of `inner` contiguous lanes, using two ping-pong blocks
  of the SPM scratch. The source is left intact; the lowering adds it back
  for the inclusive result.
- The emitter and the `xta.cumsum` verifier accept any in-range axis;
  `xta-spm-allocate` generalizes the reservation to `count` exclusive
  elements, `count / extent` totals, and `2 * count` scratch elements (the
  innermost formula is unchanged). `InsertBarrier` now reports the full
  exclusive range (it previously under-reported it as `outer` elements).
- Device: `test_cumsum_axis_device` covers rank 2/3, axis 0/1, reverse, and
  f32/f16/bf16 (48 cases); lowering: `test_lower_cumsum_outer_axis`.
- Full TX81 device suite: 467 passed, 0 failed, 0 skipped (the previous run
  was 443).

### 2026-11-11: transcendental/activation unaries and softmax/RMSNorm

- `xta.unary` gains `neg`, `recip`, `exp`, `exp2` (hardware `pow2`), `log2`,
  `ln`, `tanh`, and `sigmoid`, lowered to `__NegVV`, `__RecipVV`, `__Exp`,
  `__Pow2`, `__Log2`, `__Ln`, `__Tanh`, and `__Sigmoid`. All three element
  formats are device-verified (f32 near-exact; f16/bf16 within dtype
  precision). InsertBarrier classifies the new ops as CT.
- The emitter now honors a scalar left operand of a non-commutative operation:
  `xta.elementwise` only has buffer-op-scalar forms, and the previous
  `_combine_operands` silently swapped the operands, so `0 - x` became
  `x - 0` and `1 / x` became `x / 1` (K80). `c - x` lowers to `neg` + scalar
  add and `c / x` to `recip` + scalar multiply.
- That bug had made the legalized sigmoid (`1 / (1 + exp(-x))`) return
  `1 + exp(x)`; it was initially misread as a broken hardware opcode. A raw
  `__Sigmoid` probe matches `torch.sigmoid` to 6e-8, so the emitter folds the
  legalization (including the f16/bf16 cast-wrapped form) back to the single
  `tx81.sigmoid` instruction (K76).
- A nested f16/bf16-to-f32 cast (TVM's bf16 sigmoid legalization) now widens
  the input into an f32 shadow; `tx81.fp16_fp32`/`bf16_fp32` lower to
  `__FP16_FP32`/`__BF16_FP32`. `xta-spm-allocate` reserves the f32 shadow and
  the elementwise verifier accepts the widening.
- Wide innermost reduce fix (K77): a reduced extent above 64 with more than
  one leading row is issued once per row with `shape = [1, 1, 1, N]`. The
  previous single call silently read the wrong stride; a `[4, 128]` sum
  returned garbage.
- CPU cache fix (K78): the outer-broadcast lowering emits
  `tx81.spm_invalidate` before the `llvm.load` scalars; it lowers to
  `__SpmInvalidate` (`csi_dcache_invalid_range`), because a stale line from an
  earlier buffer at the same SPM address made softmax divide by the stale row
  maximum. InsertBarrier treats the op as a CPU access with its explicit SPM
  range.
- New end-to-end tests: `test_tsingmicro_softmax_norm.py` (softmax and
  RMSNorm, f32/f16/bf16, cols 128/512/1024); the f32 divide is limited to
  about 1e-3 by the CT divider (K79).
- Full TX81 device suite: 442 tests in `testing/python/tsingmicro` plus the
  C++ dialect smoke test, **443 passed, 0 failed, 0 skipped** (1239.8 s, async
  gather-scatter). The previous run was 384 tests.

### 2026-11-06: K45/K49/K51/K53 narrow dtypes, multi-axis reduce, reverse cumsum

- Reduce, cumsum, and tile-region atomics accept f16/bf16 (K45, K51, K53);
  the reduce scratch slot is `4 * elementBytes` instead of a fixed 16 bytes.
- `tilelang.tsingmicro.language` adds multi-axis `reduce_sum/max/min` and
  `reduce` (K49): the emitter expands them into a single-axis chain that
  satisfies the trailing-extent rule, reusing SPM temporaries. Keepdim output
  forms are accepted. Non-tier axis orders remain K73.
- Cumsum gains `reverse=True` (mirrored Hillis-Steele suffix scan in
  `__CumsumPad`); the non-innermost axis remains K74.
- `atomic_mul` is added for f16/bf16/f32 tile regions (K53); bitwise kinds and
  `return_prev` remain K75.
- The non-innermost reduce engine rounds the trailing extent to a 4/8/16/32/64
  tier, so every other extent silently read the wrong stride. The emitter and
  the `xta.reduce` verifier now reject it (K72); `reduce_mul` is exempt.
- Tests: `test_reduce_narrow_dtype_device`, `test_lower_multi_axis_reduce`,
  `test_cumsum_reverse_device`, `test_atomic_mul_device`, and the
  `test_reduce_rejects_unaligned_trailing_extent` guard.

### 2026-11-06: K47 reduce fragment-copy elimination

- The frontend reduce macro allocates fragment shadows and copies shared ->
  fragment -> shared. Fragments map to SPM here, so those copies were pure
  SPM traffic. The emitter now plans the pattern (the fragment is used by
  exactly one copy and the reduce) and emits the reduce directly on the
  outer shared buffers; the copies are skipped. Fragments with other uses
  keep the copies, and the `clear=False` path is still rejected.
- A 4x8 row sum now emits 2 `xta.copy` ops (A->a and r->C) instead of 4, and
  the lowered kernel has no intermediate memcpy between the compaction
  gather-scatter and the WDMA.
- Tests: `test_emit_reduce_avoids_fragment_copies`; the reduce inner-axis and
  async gather-scatter expectations were updated for the shorter chain.
- Full project suite: 374 tests, 368 passed, 6 skipped, 0 failed.

### 2026-11-06: P3 K29 isolated emitter and T7 closure

- `emit_prim_func` gained a subprocess mode: `TILELANG_TSM_ISOLATE=1`
  serializes the PrimFunc with `tvm.ir.save_json`, runs
  `tilelang/tsingmicro/emit/worker.py`, and raises `EmitError` with the
  worker's stderr if it crashes or exceeds `TILELANG_TSM_EMIT_TIMEOUT`
  (default 120 s). The worker calls `XtaEmitter` directly so it does not
  re-enter the isolation branch (it inherits the env var). The default path
  stays in-process to keep JIT latency low.
- Tests: isolated output equals the in-process text; a non-zero worker exit
  and a timeout both surface as `EmitError`.
- T7 exit criteria verified: zero Triton imports and zero `mk.` operations
  under `tilelang/`; the kernel cache key includes the git version, so stale
  caches cannot be reused across changes. T7 is complete.
- Full project suite: 373 tests, 367 passed, 6 skipped, 0 failed.

### 2026-11-06: P3 K59 fused epilogue feasibility (rejected)

- A raw-`__Gemm` probe (`dev_dbg/gemm/probe_gemm_fused_epilogue.py`) exercised
  the fused parameters on an f16 16x16x16 GEMM with native B [N, K].
- `enBias = 1` with an f32 or f16 per-column bias produced the raw `A·B`
  result: the bias was ignored. The engine comment ("per-channel, int8 only")
  matches.
- `reluMode = ENRelu` together with bias wedged the kernel (120 s timeout,
  device 14 lost). The probe was stopped.
- The int8 fused bias/scale belongs to the quantized path (`SetQuant` is a
  CRT TODO) and uses integer scale/bias, so it cannot express the f32
  per-column dequant/requant epilogue used today.
- Decision: keep the tile-level CT epilogue; add a K59 warning and the probe
  reference. `tx81.gemm` must not set the fused flags.

### 2026-11-06: P3 toolchain hardening and emit-only device build

- `compile.py`: every external tool call (tsm-opt, mlir-opt, mlir-translate,
  clang, the Xuantie link, and the GCC multilib probes) now has a timeout
  (`TILELANG_TOOLCHAIN_TIMEOUT`, default 120 s per invocation) and raises an
  explicit error instead of hanging the JIT.
- The Xuantie SDK picker parses the `-V<version>` suffix and selects the
  newest SDK. Lexicographic ordering previously preferred V2.8.0 over
  V2.10.2; `TX81_XUANTIE_DIR` overrides the search. Device copy and buffer
  reuse tests pass with the V2.10.2 SDK.
- `build_without_compile` is now `codegen.emit_tx81`: it emits the `xta` MLIR
  without compiling an ELF, so the `DeviceCodegen` contract matches its name.
  The adapter's artifact fallback still compiles with the full pass list.
- Tests: newest-SDK selection, explicit SDK override, tool timeout, and
  emit-only (no artifact stored, manifest points at `emit_tx81`).
- Full project suite: 370 tests, 364 passed, 6 skipped, 0 failed.

### 2026-11-06: T5.2 buffer liveness reuse

- `xta-spm-allocate` now computes each shared buffer's first use and last
  syntactic use over the xta op order and places buffers with a first-fit
  free list: a block is reused when its previous owner's last use precedes
  the new buffer's first use and the alignment/size fit. Unused buffers are
  free immediately. DDR/global allocations keep the sequential path.
- Ordering of an aliased reuse is delegated to `InsertBarrier`: the
  `gap-alias-sync` rule splits async groups on SPM overlap, and the existing
  gap-sync barrier drains a gap before the next data op. Cross-engine SPM
  hazards remain covered by NCC.
- Tests: `test_alloc_reuses_dead_buffers` (two shared buffers with disjoint
  lifetimes get the same offset) and `test_emitter_reused_buffer_on_device`
  (the copy chain still produces the right result on device).
- Full project suite: 366 tests, 360 passed, 6 skipped, 0 failed.

### 2026-11-06: T5.1 scratch arena reuse and gap-alias ordering

- `xta-spm-allocate` now reserves all scratch (elementwise f32 shadows,
  reduce/cumsum/atomic, GEMM channel-norm/transpose) from one arena with a
  fresh cursor per xta op: sequential ops reuse it and the peak is the
  largest single-op group instead of the sum. Buffers are still allocated
  sequentially (T5.2 remains).
- `InsertBarrier` splits consecutive async gap groups whose SPM ranges
  overlap (`gap-alias-sync`), required once scratch aliases across ops. This
  also fixes a latent race: an async gather-scatter's compacted output could
  be read by the following async memcpy with no barrier.
- Tests: two sequential K=128 GEMMs share the same `gemm_a_scratch`; the
  reduce/barrier/GEMM device files pass (214 tests). Full project suite:
  364 tests, 358 passed, 6 skipped, 0 failed.

### 2026-11-06: P2 K50 reduce_mul correctness fix

- The audit listed K50 as a performance-only follow-up. Reading the CRT
  `op_reduce_mul_impl` showed that `__ReduceMul` writes one compact element
  per leading position, while the innermost-axis lowering still reduced into
  a 16-byte-stride scratch and compacted it with a gather-scatter. A device
  probe (`[4, 8]` f32, reduce dim=1) returned the first element correctly but
  garbage for the other three, so this was a correctness bug for
  `leading > 1`.
- Fix: the `mul` kind now reduces directly into the destination and
  `xta-spm-allocate` no longer reserves `reduce_scratch` for it. Device test
  `test_reduce_mul_device` compares against `torch.prod` with a float32
  tolerance (the CRT pairwise multiply order differs from torch).
- H1 documentation: the README now states the f32-path integer precision
  limit (values above 2^24 and per-node rounding in fused expressions).

### 2026-11-06: Audit remediation M1-M3 (pass pipeline, barrier coverage, global alloc)

- M1: `codegen._device_passes()` is now the public `device_passes(async_mode=None)`
  and the only place that builds the device pass list; the barrier and
  gather-scatter async options are derived from one flag (with an assert).
  The txda adapter no longer keeps a private `_PASSES` copy: `build_tx81`
  stores the artifact under the shared `ARTIFACT_KEY = "kernel"`, and an
  artifact miss recompiles with `device_passes()`. `build_tx81` requires
  exactly one device function per module.
- M2: `InsertBarrier` now analyses `tx81.fp32_fp16`/`tx81.fp32_bf16`
  (`analyzeNarrowConvert`, 4-byte source / 2-byte destination), so the
  narrow-float epilogue is visible to the gap analysis.
- M3: the emitter rejects non-parameter global allocations instead of
  assigning the DDR placeholder base (`0x1000000`); recorded as K70.
- T6 is marked complete: the barrier pass is in the default pipeline and the
  async gather-scatter entry is the default.
- Tests: `device_passes` barrier/async assertions, adapter fallback
  pass-list test, emitter rejection test. Full project suite on device 14:
  362 tests, 356 passed, 6 skipped, 0 failed.

### 2026-11-06: TDMA Nchw2nhwc investigation and DMA path documentation

- Added `tx81.nchw2nhwc` (TDMA `RcsDataMove::Nchw2nhwc`) with its LLVM
  lowering and barrier-gap analysis to test a fast path for the int8
  native-layout materialization, plus the raw-MLIR probe/benchmark scripts
  under `dev_dbg/gemm/`.
- Reading the intrinsic and simulator model showed the real contract: the
  instruction uses only `src_TFR`, expects the source's innermost `W` blocked
  and padded by `c_width` (128 int8 / 64 others), pads each batch to 2048 bit,
  and the CRT `shape2size` end markers ignore that padding (vendor TODO).
  A row-major `[K, W]` source is therefore consumed correctly only for
  `W ∈ {4,8,16,32,64}` (int8 also 128).
- Microbenchmark (device 26, int8 K=512 W=64, 32 KiB): control 138.7 us,
  gather-scatter 191.8 us, nchw2nhwc 138.5-140 us, so the transform would
  remove the ~53 us materialization cost.
- Reliability: an initially malformed call wedged the TDMA; isolated stress
  later passed ~3000 launches, but integration into the GEMM pipeline hit
  `NPU LSU TDMA Timeout` (xid 12, `0x0D00C005`, RESET_BM) and an AP kernel
  timeout. The fast path was reverted; `materializeNative` keeps the
  gather-scatter copies. Recorded as K69 and documented in
  `tsm_mlir_tx81_dma.md`.
- Composed stress (`dev_dbg/gemm/probe_dma_compose.py`) isolated the trigger
  for `nchw2nhwc`: a kernel containing both this transform and a CGRA
  data-move op (`gatherscatter`/`memcpy`) corrupts the DMA state after a few
  launches. Both orders, with and without an intervening barrier, and a
  different destination buffer all fail. Controls (8 fresh single-launch
  processes each) show `nchw2nhwc`-only and CGRA-only are clean, so the
  trigger is the combination. The staged gather-scatter already used the
  synchronous `__GatherScatter` entry, so this is not the async-entry issue;
  the `nchw2nhwc` descriptor appears not to be finalized.
- The result is scoped to `nchw2nhwc` (opcode 129), not the whole TDMA
  engine. A `TensorNom` (another TDMA opcode) control crashed the device even
  without any CGRA op, so that experiment is invalid and other TDMA opcodes
  remain untested. The compiler keeps the gather-scatter path; the fast path
  needs a vendor fix or a properly lowered TDMA-only layout pipeline.
- Full suite was last green before the integration attempt (359/353/6/0);
  no full-suite run was possible after the device reset.

### 2026-11-05: T4-E extended extents and int8 remainder K blocks

- The verifier and emitter now accept any M/N/K and channel extent in
  `[4, 16384]`, matching the NE instruction's assert; the per-tile SPM
  capacity check remains the practical gate. This removes the old 1024
  bound on N/K/channels and the 256 bound on M.
- int8 remainder K blocks are supported. `materializeNative` emits one
  gather-scatter for the whole 128-wide blocks and one for the remainder
  block (`[remainder, W]` into the padded `(1, W, c0)` block), and the
  transpose scratch reserves `W*aligned(K)` instead of `W*K`.
- int8 channel extents are no longer restricted to tiers / multiples of
  128: the 128-wide channel norm already handled remainders, and the
  materialization path now does too.
- Device 24 (CPU f16 references; exact int32 for int8): f16 M=1024,
  K=2048/4096/1500 (padded to 1536), N=2048, transposed A M=1020 (padded
  to 1024); int8 K=50/70/100/150/200/5000 through the norm, materialized-B,
  and materialized-A paths all match.
- Full project suite: 359 tests, 353 passed, 6 skipped, 0 failed. The slowest
  single device case is 6.9s (cumsum); no case approaches the 600s
  device-hang threshold.

### 2026-11-05: T4-D padded remainder channels

- Removed the power-of-two / multiple-of-64 channel restriction for the
  16/32-bit formats. Channel extents (A: K or M when transposed, B: N or K
  when transposed, C: N) may be any value in `[4, 1024]`, and M may be any
  value in `[4, 256]`.
- The engine layout is whole alignment blocks plus a padded remainder block:
  `aligned = (C/base)*base + tier(C%base)` with tiers 4/8/16/32/64 (128 for
  int8). `channelAlignTier`, `alignedChannelExtent`, and `needsChannelNorm`
  in `xta-to-tx81` and `xta-spm-allocate` drive the norm decision, the
  `c0_align` argument, and the aligned scratch sizes (A `W*aligned(C)`,
  B `W*aligned(C)`, C `M*aligned(N)`).
- A channel is direct only when it equals an alignment tier; e.g. 50 pads to
  64, 70 to 72 (64 + 8), 100 to 128 (64 + 64), and 1000 to 1024.
- Fixed the CRT `__DechannelNorm` remainder offsets: the blocked source
  remainder starts at `cx*h*w*base` and the dense destination remainder at
  `cx*base` per row (both were `cx*h*w*base`, correct only when `h*w == 1`).
- int8 keeps whole 128-wide K blocks because its native layout is
  materialized in 128-wide blocks, but its C channel N may be a padded
  remainder.
- Device 24 (CPU f16/bf16/f32 references; exact int32 for int8): f16
  K=50/70/100/1000, N=6/70/100, transposed A channel M=100, M=100,N=100,K=100,
  bf16 70x70, f32 100x100, partial-N accumulation (both sequential and
  pre-initialized C), epilogues, and int8 partial N (K=128/256/512) all
  match. int8 K=100 stays rejected.
- Full project suite: 342 tests, 336 passed, 6 skipped, 0 failed.

### 2026-11-05: T4-C f32 -> f16/bf16 requantized epilogue

- A root f16/bf16 `Cast` in a tile store is now a conversion store, like the
  int8 requantization path: the emitter evaluates the enclosed expression in
  f32 and the lowering narrows the result at the end.
- `ElementwiseOp::verify` accepts f32 inputs with an f16/bf16 output;
  `xta-spm-allocate` reserves the output f32 shadow (`f32_scratch` last slot)
  when a narrow float output is fed by f32 arithmetic.
- `lowerElementwise` picks `computeFmt = 5` when an f32 input feeds an
  f16/bf16 output, materializes the f32 result in the shadow, and emits
  `tx81.fp32_fp16`/`tx81.fp32_bf16` (`__FP32_FP16`/`__FP32_BF16`,
  RND_NEAREST_EVEN). Mixed f16/bf16 and f32 inputs are rejected.
- Scalar broadcasts on the f32 compute path encode both `IntegerAttr` and
  `FloatAttr` values as f32 bit patterns.
- Device 24 (CPU f32 reference, Torch RNE cast): f16 16x16x16, 64x64x64,
  16x128x128 (C dechannel) and bf16 64x64x64, 16x128x128 match element for
  element. Full project suite: 321 tests, 315 passed, 6 skipped, 0 failed.
- Still open in T4: the `c0_align != 0` remainder channel path.

### 2026-11-05: T4-B int8 128-wide norm and native-layout materialization

- K > 128 for int8 now uses the 128-wide channel norm (`bit_width = 8`,
  `calign_base = 128`, CX <= 8). Device 24: 16x16x256, 16x16x512,
  16x16x1024, and 16x128x256 are exact against an int32 reference.
- The engine's int8 transpose path is broken (K67), so `xta-to-tx81`
  materializes the native layout itself: transposed A `[K, M]` and row-major
  `[K, N]` B are copied into the blocked `(K/128, W, 128)` layout with one
  `tx81.gatherscatter` (bytes = 1, 3D strides). The GEMM then runs with
  `en_trans_a = en_trans_b = 0`, and the materialized operand skips the
  channel norm.
- `xta-spm-allocate` reserves `M*K` / `N*K` bytes for the A/B transpose
  scratch at 256-byte alignment (`gemm_a_transpose_scratch`,
  `gemm_b_transpose_scratch`).
- The copy is correctness-first: a transpose needs 1-byte blocks, so it is
  slower than the engine path. Replace it once the vendor fixes the int8
  transpose (`SetQuant`).
- Tried the hardware DataMove `__Transpose` as a fast path (new
  `tx81.transpose` op + lowering). Its 4-D shape semantics are undocumented:
  the `[n, h, w, c]` h/w-swap assumption produced a 4-element-grouped layout
  for int8 and NaN for f32 on device 24. The op and lowering were removed and
  the gather-scatter path kept; recorded as K68 pending vendor input.
- Device 24 (exact int32 reference): row-major B 16x16x16 / 16x16x256 /
  16x128x256, transposed A 16x16x16 / 16x16x256, and both together
  16x16x256 all pass. `test_tsingmicro_gemm.py`: 132 passed.
- Quantized epilogue (tile level): the emitter now accepts an int->f32
  `Cast` inside a tile elementwise expression, `xta-spm-allocate` reserves
  f32 shadows for integer inputs (one slot per input plus the output, with
  -1 for direct operands), and `lowerElementwise` emits `tx81.int32_fp32`
  before the f32 vector ops. A dequant kernel
  `out_f32[i,j] = acc_int32[i,j] * scale[j] + bias[j]` works end to end.
- Device 24 (random per-column scale/bias, CPU f32 reference): 16x16x16,
  16x128x128, and 64x64x64 pass. `test_tsingmicro_gemm.py`: 136 passed.
- Requantized epilogue: a root int8 `Cast` in the store is treated as a
  conversion store. The emitter evaluates the enclosed expression in f32,
  the integer lowering emits `tx81.fp32_int8` (RND_ZERO truncation, hardware
  saturation), and `out_i8 = cast(max(acc*scale+bias, 0), int8)` passes on
  device for 16³, 16x128x128, and 64³ against a truncating CPU reference.
- Not implemented: f32 -> f16/bf16 requantization and the engine's fused
  bias/scale/relu parameters (K59).

### 2026-11-05: Async gather-scatter is now the default

- `codegen.py` now defaults to `--tx81-to-llvm=async-gather-scatter=true`
  together with the barrier pass's `gather-scatter-async=true`; the
  synchronous `__GatherScatter` drains the worker and is kept only as a
  diagnostic fallback (`TSM_ASYNC_GATHER_SCATTER=0`).
- The kernel cache key records the normalized mode (default async), so the
  two entries never share an ELF.
- `run_tsm_mlir_tests.sh` exports `TSM_ASYNC_GATHER_SCATTER=1` unless the
  caller overrides it, so validation exercises the async mode by default.
- Regression guard: `test_device_passes_default_to_async_gather_scatter`.
- Before the switch, both modes passed the full suite: 294 tests, 288
  passed, 6 skipped, 0 failed.

### 2026-11-05: T4-A2 f32 (TF32) GEMM inputs

- f32 inputs now run through the engine's TF32 mode: `srcFmt = TF32(6)`,
  `dstFmt = FP32(5)`, f32 accumulator.
- f32 is a 32-bit format, so the channel alignment base stays 64 and the
  existing channel norm/dechannel paths are reused with `bit_width = 32`;
  all four transpose combinations work (no int8-style native-layout
  restriction).
- Precision: TF32 has a 10-bit mantissa. Integer inputs are exact; random
  floats show ~1.5e-2 max absolute error at K=16, so tests use
  `rtol=atol=2e-2` for non-integer data.
- Device 24: 16x16x16, 64x64x64, 16x16x128 (f32 A norm), 16x128x128 (B norm
  - C dechannel), and the three transposes at 32x16x64 are exact with
  integer inputs; a random-float 16³ case passes the TF32 tolerance.
  `test_tsingmicro_gemm.py`: 121 passed.

### 2026-11-05: T4-A int8 (W8A8) basics

- The verifier, emitter, and lowering now accept int8 inputs with an int32
  accumulator (`srcFmt = INT8(0)`, `dstFmt = INT32(4)`).
- Key finding: int8 works only with the engine-native layouts — A stored
  `[M, K]` and the right operand stored `[N, K]` (`transpose_B=True`). The
  f16 default of a row-major `[K, N]` B produces wrong results in int8, and
  `transpose_A` also fails; both are rejected with actionable errors until
  T4-B.
- Cross-checked against Triton (device 27, `dev_dbg/gemm/probe_triton_int8.py`):
  Triton's `tl.dot` with row-major B emits the same `tx.gemm`
  (`src_fmt=0`, `dst_fmt=4`, `trans_src_b=true`) and fails identically, while
  the native `[N, K]` B (`tl.trans`, `trans_src_b=false`) is exact and f16
  row-major B passes in both compilers. The limitation is therefore in the
  engine/CRT int8 transpose path, not in TileLang's lowering; the CRT's
  `gemm->SetQuant()` is still a TODO and may be related.
- Channel bases are per operand: 128 for the int8 A/B and 64 for the int32
  C, so `N > 64` still uses the existing dechannel path. Phase A requires
  `K <= 128` (one int8 channel block); the 128-wide int8 norm is T4-B.
- Device 24 (exact int32 CPU reference): 16x16x16, 64x64x64, 16x16x128, and
  16x128x128 all pass. `test_tsingmicro_gemm.py`: 112 passed.

### 2026-11-05: T6.1 R4 covers RISC-V CPU SPM reads

- The outer-broadcast elementwise lowering reads the broadcast scalars with
  `llvm.inttoptr` + `llvm.load` on the RISC-V CPU. These accesses bypass the
  NCC command queues, so the hardware cannot order them against in-flight
  RDMA/CT/NE writes; before this change the pass reported zero hazards for
  such a kernel and the CPU could read stale data.
- Detection is generic rather than tied to `llvm.inttoptr` + `llvm.load`:
  any non-`tx81` op that implements `MemoryEffectOpInterface` with a
  read/write effect is a CPU access (`llvm.store`, future `memref.load`/
  `store` included), and `LLVM::CallOp` is treated conservatively. Pure
  address ops have no memory effect and are ignored. Constant-pointer
  `llvm.load`/`llvm.store` yield exact SPM ranges; anything else is treated
  as possibly aliasing every pending write.
- The pass inserts a `cpu-sync` barrier before a CPU access when its range
  overlaps a pending engine write (any engine, not just the GEMM). The check
  is address-based: accesses to disjoint ranges do not get a barrier. The
  report gains `cpu-syncs=N`.
- A barrier before the first overlapping load also satisfies any pending
  gather-scatter gap, so no duplicate barrier follows.
- Test: `outer_broadcast_kernel` in `test_tsingmicro_barrier.py` reports
  `cpu-syncs=1` and places the barrier between the last RDMA and the first
  `tx81.addvs`.
- Experiment: `dev_dbg/barrier/probe_cpu_disjoint.py` drains the broadcast
  operand, starts an RDMA on a disjoint buffer, and lets the CPU read the
  broadcast operand concurrently. The pass reports `cpu-syncs=0` and the
  device result is correct 5/5, supporting address-disjoint concurrency at
  this scale; larger stress runs are still open (K66, design doc §6).

### 2026-11-05: T6.1 cross-worker/cross-queue audit; memcpy is a gap

- Audited every tx81 op against the CRT implementation and the manual queue
  rules (full table in `tsm_mlir_tx81_barrier_sync.md` §5.6). Same-queue
  commands are in-order; same-worker cross-queue SPM access is ordered by the
  NCC (48 logical banks); the only documented gap is the async
  gather-scatter family.
- Found that `__Memcpy` is implemented with the same async `GatherScatter`
  command as the async gather entry (`memcpy.c` has `RcsWaitfinish`
  commented out), so `tx81.memcpy` must be treated as a gap op. Previously
  it was treated as a plain DMA op, which could let a WDMA read the copied
  buffer while the memcpy was still running.
- `tx81.memcpy` now joins `channel_norm`/`dechannel_norm` (always gaps) and
  the async gather-scatter entry (gated by `gather-scatter-async`). The
  reduce pipeline now inserts a barrier between the compaction memcpy and
  the WDMA in both sync and async modes.
- Cross-worker: `__Barrier` is `RcsWaitfinish` and cannot synchronize
  workers; the only cross-tile interaction in the current op set is the
  atomic critical section (`__AtomicBarrierIn/Out`). No unguarded
  cross-worker path exists; the pass does not (and cannot) insert
  cross-worker barriers.
- Remaining unverified: `__Memset`'s DataMove Memset and `__CumsumPad`'s
  internal async sequence rely on hardware ordering (K65).

### 2026-11-05: T6.1 barrier pass P4 (async gather-scatter experiment)

- Added an experimental switch: `tx81-to-llvm=async-gather-scatter=true`
  lowers `tx81.gatherscatter` to `__GatherScatterAsync`; `TSM_ASYNC_GATHER_SCATTER=1`
  enables it through `codegen.py`, and the TX81 cache key includes the
  variable so the two modes never share an ELF. The default stays synchronous.
- Device 24 (bounded, subprocess timeout per run): reduce, K=128 channel
  norm, and N=128 dechannel, 5 repeats x 3 executions each: 15/15 PASS, no
  hang.
- Full project suite with `TSM_ASYNC_GATHER_SCATTER=1`: 278 tests, 272
  passed, 6 skipped, 0 failed, no hang; wall time matches the synchronous
  baseline (~243s vs ~243s).
- Refinement after review: the barrier must only appear where the hardware
  or the CRT does not already synchronize. The synchronous `__GatherScatter`
  ends with `RcsWaitfinish()`, so the pass no longer inserts a barrier after
  it; a new `gather-scatter-async` pass option (paired with the lowering
  switch) keeps the gap barrier for the async entry. `analysis-only` was
  removed — the pass always inserts and always prints its report.
- Limitation: the Triton hang was observed at flash-attn scale (11-21
  gathers per iteration, thousands of descriptors). Current TileLang kernels
  have no loops and very few gathers, so this run does not prove safety at
  scale; the synchronous entry remains the default.
- Environment note: `kernel.dmesg_restrict=1` and no kernel logs are
  available in this container, and `tsm_smi` reports a driver/library
  mismatch (library V0.30902.8 vs kernel module 0.29842.5), so kernel/SMI
  hang monitoring was not possible.

### 2026-11-05: T6.1 barrier pass P3 (pipeline migration)

- Removed the hand-placed lowering barriers that the pass reproduces:
  the reduce gather-scatter barrier and the GEMM channel-norm, GEMM→
  dechannel, and dechannel→copy barriers.
- Added the producer-side rule (R2b): a gap op (channel norm, dechannel,
  gather-scatter) that reads a range a pending GEMM write may still own gets a
  barrier before it. This reproduces the GEMM→dechannel barrier without
  slowing the RDMA→norm path.
- Kept the semantic barriers: `xta.sync`, the atomic critical section, and the
  global-fill staging.
- Barriers now clear the pending state (correct once the lowering barriers are
  gone); insertion remains idempotent.
- The default pipeline in `codegen.py` is now
  `--xta-spm-allocate --xta-to-tx81 --tx81-insert-barrier=analysis-only=false
  --tx81-to-llvm`; the cached `tx81.mlir` includes the inserted barriers.
- Tests: K=128 inserts 1 barrier, N=128 inserts 3, reduce inserts 1, plain
  GEMM and elementwise insert 0; a second pass run inserts 0 (idempotent).
  The JIT pipeline was verified end-to-end: the cached `tx81.mlir` for a
  K=128 GEMM contains the inserted barrier between the channel norm and the
  GEMM. Full project suite: 271 passed, 6 skipped, 0 failed.

### 2026-11-05: T6.1 barrier pass P2 (insertion)

- `--tx81-insert-barrier=analysis-only=false` now inserts `tx81.barrier` at
  every reported sync point; the summary line reports `inserted=N`.
- Deduplication: one barrier per operation and no insertion when the
  instruction before the sync point is already a barrier. On the current IR
  (lowering still inserts its own barriers) the gap hazards are therefore
  satisfied and only uncovered hazards such as DDR RAW add barriers.
- Tests: analysis-only leaves the IR untouched; the WDMA->RDMA probe inserts
  2 barriers; the channel-norm case inserts 0 because the lowering barrier is
  already there. `test_tsingmicro_barrier.py`: 9 tests pass.
- Remaining: P3 removes the lowering barriers and enables the pass in the
  default pipeline; P4 evaluates the async gather-scatter entry.

### 2026-11-05: T6.1 barrier pass P1 (analysis only)

- Added `--tx81-insert-barrier` (`tilelang/tsingmicro/lib/Transforms/
  InsertBarrier.cpp`), registered in `tsm-opt` after `--xta-to-tx81`.
  `--analysis-only` defaults to true; setting it to false reports that
  insertion is not implemented yet.
- The pass extracts SPM intervals from the constant addresses and op
  attributes, classifies ops by engine (NE/CT/DMA/software/semantic), and
  reports `gap-sync` (channel norm, dechannel, gather-scatter followed by a
  data op) and `ddr-sync` (RDMA reading a DDR base written by a pending
  WDMA), plus a per-function summary.
- Existing hand-placed barriers are only counted, not allowed to suppress
  the report: the reported `gap-syncs` is what P3 will need after the
  manual barriers are removed.
- Current IR results: 16³ GEMM `gap=0`; K=128 `gap=1` (barrier before the
  GEMM); N=128 `gap=2` (before the GEMM and before the copy after
  dechannel); inner-axis reduce `gap=1` (after gather-scatter); elementwise
  and atomic `gap=0`; a WDMA→RDMA probe reports `ddr-syncs=2`.
- `testing/python/tsingmicro/test_tsingmicro_barrier.py`: 7 tests, all
  passing. No pipeline behavior change (the pass is opt-in).

### 2026-11-05: T6.1 barrier-insertion pass research

- Barrier semantics and cost: `tx81.barrier` lowers to `__Barrier`, i.e.
  `RcsWaitfinish()`, which drains the worker's six command queues. Every
  barrier is therefore an extra synchronization point that removes overlap;
  the synchronous `__GatherScatter` pays the same cost, which is why an
  always-synchronous gather-scatter hurts performance.
- Hardware model (manual §6.1.1.5 and the local KCORE/NCC flow notes):
  queue-internal in-order issue, round-robin across queues, dependency
  release; SPM dependency by 48 logical banks, DMA dependency by an
  16-entry address history. Same-worker SPM ordering is hardware-guaranteed;
  cross-worker ordering is not; the async gather-scatter overlap is a known
  gap (K64).
- Reference: Triton's `tx81-insert-barrier` uses interval-based membar
  analysis, suppresses tx<->tx and CPU<->CPU pairs, keeps only NPU->CPU and
  DDR WDMA->RDMA hazards, plus loop-carried and kernel-entry rules. This
  matches the stated purpose: barriers synchronize the RISC-V CPU with
  NE/CT/DMA access to the same address.
- TileLang current state: hand-placed barriers in `XtaToTx81.cpp` for global
  fill staging, reduce gather-scatter, atomic RMW, and GEMM channel norm /
  dechannel; the tx81 IR has constant SPM addresses and no CPU data ops.
- Proposed a `--tx81-insert-barrier` pass (after `--xta-to-tx81`) with rules
  R1-R8, a migration path that removes the hand-placed barriers, and the
  open questions that gate relaxing the synchronous gather-scatter. Details:
  `tsm_mlir_tx81_barrier_sync.md`.

### 2026-11-05: Guard gather-scatter against async overlap

- The Triton TX81 testing record
  (`triton_tx81_v3.6/docs/backend/tsingmicro-async-gatherscatter-ncc.md`)
  shows `__GatherScatterAsync` can overlap a following CRT call and hang the
  chip; the synchronous entry and an explicit barrier after each call are
  stable. The root cause is unknown (NCC cross-queue dependency tracking).
- TileLang already calls the synchronous `__GatherScatter` (it ends with
  `RcsWaitfinish()`); `xta-to-tx81` now also emits a `tx81.barrier` right
  after every `tx81.gatherscatter`, so a future switch to the async entry
  cannot silently reintroduce the hang.
- `test_lower_reduce_inner_axis_compacts` asserts the barrier, and K64
  records the constraint and workaround.

### 2026-11-05: T4.6 GEMM epilogues

- bias, scale, and relu are expressed as a tile elementwise pass on the C
  fragment after `T.gemm`; the engine's fused `enBias`/`enNegScale`/
  `enPosScale`/`reluMode` parameters remain unused.
- No explicit `T.sync_threads()` is needed. The emitted IR has no `xta.sync`
  between `xta.gemm` and `xta.elementwise`, and every device case passes: the
  NCC SPM busy-bank dependency tracking blocks the CT pass until the
  asynchronous NE write releases the banks.
- Device 24 (f16, CPU f32 reference, `atol = 1e-3`): relu, bias (inner
  broadcast), scalar scale, per-column scale, bias+relu, and
  scale+bias+relu on 16³; bias+relu and scale+bias+relu on 64³; N > 64 (the
  epilogue runs on the dechannel-normalized fragment) and K > 64; all four
  transpose combinations.
- Added `test_gemm_epilogue_device` (13 cases) and
  `test_emit_gemm_epilogue_sequence`; `test_tsingmicro_gemm.py` now has 106
  tests.

### 2026-11-05: T4.5 SPM bank-word (256B) alignment

- Root cause: the NE consumes each operand as a 2048-bit (256-byte) SPM bank
  word, and the TX81 backend only aligned SPM allocations to 64 bytes. Any
  GEMM whose A/B/C (or channel-norm scratch) landed off a 256-byte boundary
  silently computed wrong results. Existing tests started at 16³, where every
  buffer happened to land on a 256-byte boundary, so the bug was invisible.
- Device probes on device 24: A and C failed at 64/128/192-byte offsets and
  passed at 256; B passed at 64 bytes for 16³ but failed for 64³; moving the
  scratch start by 64 bytes broke the A, B, and B+C scratch paths; 4³ f16
  failed outright.
- Fix: `emitter._alignment` now returns `max(data_alignment, 256)` so every
  SPM allocation is a bank word; `xta-spm-allocate` reserves
  `gemm_a/b/c_scratch` at 256-byte alignment and rejects any GEMM operand
  whose offset is not 256-byte aligned, so a misalignment can no longer be
  silent.
- Device 24 (f16, CPU f32 reference, `atol = 1e-3`): 4³, 8³, 16³, 64³, a
  64-byte bias buffer before C with an add-bias epilogue, and 64-byte
  buffers that shift the A, B, and B+C scratch start all pass. Lowering
  tests assert the 256-byte offsets and the rejection path.
- Documented the hardware basis in
  `tsm_mlir_tx81_gemm_constraints.md` section 3.1 (SPM1 §6.1.1.9, MEM
  protocol §6.1.1.9.3, SCT Datasheet, and the Triton backend's
  `AllocateSharedMemoryPass` note).

### 2026-11-04: T4.4b GEMM transposes with K/N > 64

- Channel norm is now per operand: the channel axis is A's K (M with
  `transpose_A`), B's N (K with `transpose_B`), and C's N. An operand is
  re-laid only when its own channel extent exceeds 64. This replaces the
  blanket rejection of transposes with K > 64 or N > 64 in `GemmOp::verify`,
  the emitter, `xta-spm-allocate`, and `xta-to-tx81`.
- Channel norms map to NHWC `n=1, h=1, w=W, c=C`: A `(M,K)` / `(K,M)`, B
  `(K,N)` / `(N,K)`, and the C dechannel is always `(M,N)` with `bit_width =
  32`. All normalized channel extents are multiples of 64, so `c0_align = 0`.
- Scratch sizes are the stored element counts (`M*K`, `K*N`, `M*N` f32),
  independent of the transpose flags. The allocator reserves A/B/C scratch
  only when the corresponding operand needs it.
- The verifier and emitter now accept a channel extent that is a power of two
  in `[4, 64]` (direct) or a multiple of 64 up to 1024 (channel norm); M/N/K
  range checks are unchanged.
- Device 24 (f16, CPU f32 reference, integer inputs, `atol = 1e-3`):
  transA K=128 M=16 (no norm), transB N=128 K=16 (C dechannel only), transA
  K=128 N=128 (B norm), transA+transB 16x128x128 (B channel K=128 norm),
  transB K=128 N=16 (A and B norms), the previously rejected transA/transB
  N=128 cases, and a transposed N=128 accumulation case all pass.
- Added emitter/lowering checks that pin the norm count and shape for each
  combination, plus a rejection test for a transposed B channel K=100.

### 2026-11-04: T4.4a GEMM M up to 256

- `GemmOp::verify` and the emitter accept M as a power of two in `[4, 256]`.
  M is a non-channel axis, so no channel normalization, scratch buffer, or
  layout inference was added; only the range check changed. N and K stay in
  `[4, 256]`, and transposes remain limited to N, K <= 64.
- `xta-spm-allocate` already checks every allocation and scratch reservation
  against the per-core capacity. Its diagnostics now report the requested
  bytes, the capacity, and (for GEMM scratch) M/N/K, so an oversized request
  fails with a clear error instead of writing a bogus offset. The largest
  legal single GEMM (M=N=K=256 with both scratch buffers) needs about
  0.9 MiB of the 2.8125 MiB available.
- SPM budgeting is per tile: TX81 has 16 independent tiles with 3 MiB each,
  and the allocator resets its offset per function, so the 16 tiles are never
  summed. Every reservation path (shared alloc, elementwise f32 shadow,
  reduce, cumsum, atomic, GEMM A/B/C scratch) goes through the same
  `kSpmCapacityBytes = 3 MiB - 3 * 0x10000 = 2,949,120` check. Reference
  comparison: `triton_tx81_v3.6/third_party/tsingmicro/backend/core_ir.py`
  uses `SPM_CAPACITY_BYTES = 3 MiB - 2 * 0x10000 = 3,014,656` and gates
  compilation in `python/triton/compiler/compiler.py` via
  `metadata.shared > max_shared`; this backend follows the same per-tile,
  compile-time semantics but reserves an extra 64 KiB for the fill scratch.
- Added rejection tests for an 8 MiB shared allocation and for a GEMM whose
  shared buffers fit but whose K=256 A scratch pushes past the capacity; both
  assert the exact error text and capacity.
- Added device cases for f16 128x16x16, 128x64x64, 256x16x16, and
  128x128x16 (combined with the N > 64 path) against a CPU f32 reference
  with `atol = 1e-3`, plus emitter/lowering checks and an M = 512 rejection.
- Device suite: 179 tests pass on device 24 (178 tsingmicro Python tests plus
  the C++ dialect smoke test), up from the 169-test baseline.

### 2026-11-04: T4.1b GEMM K > 64 via channel normalization

- `GemmOp::verify` and the emitter now accept K as a power of two in
  `[4, 256]` while keeping M and N in `[4, 64]`. `transpose_A` and
  `transpose_B` are rejected when K > 64, because they move the large channel
  axis to M or K.
- Added the internal `tx81.channel_norm` op (no `xta`-level counterpart) and
  its `__ChannelNorm(src, dst, n, h, w, c, c0_align, bit_width)` LLVM
  lowering. `xta-spm-allocate` reserves `M*K` elements (`gemm_a_scratch`) and
  `xta-to-tx81` emits the norm plus a barrier before pointing `__Gemm` at the
  blocked `(K/64, M, 64)` scratch. A maps to NHWC `n=1, h=1, w=M, c=K`;
  `c0_align = 0` because K = 128/256 is a multiple of 64.
- Device 24: f16 16x16x128, 64x64x128, and 64x64x256 pass against a CPU
  reference; K = 16/64 and all transpose cases are unchanged. Added emitter
  and lowering checks for `tx81.channel_norm` and `llvm.call @__ChannelNorm`,
  plus a rejection test for `transpose_A=True, K=128`. Project suite: 156
  tests, all pass.

### 2026-11-04: T4.3a GEMM accumulation

- `GemmOp::verify` no longer rejects `accumulate = true`; the emitter accepts
  `clear_accum=False` and forwards `accumulate = !clear_accum` to
  `xta.gemm`.
- The mapping is confirmed end to end: `enPsum = accumulate = !clear_accum`
  and `psum = dst`, so `clear_accum=False` reads the previous C and adds the
  new product. `XtaToTx81` needed no logic change; only its comment was
  updated.
- Added emitter/lowering tests for `accumulate = true` and `en_psum = 1`, and
  device tests for two sequential GEMMs into one C fragment
  (`A1·B1 + A2·B2`) and a pre-initialized accumulator (`C_in + A·B`) on f16
  16x16x16 with a CPU reference (`atol = 1e-3`).
- The unsupported-dtype, dimension, and channel rejection tests remain.
- Device suite: 148 tsingmicro tests pass on device 24 (plus the C++ dialect
  smoke test, 149 total), up from the 144-test T4.2 baseline.

### 2026-11-04: T4.2 GEMM transposes and channel alignment edges

- `GemmOp::verify` now accepts `transpose_A`/`transpose_B`. It checks the
  stored layouts (`A = [K,M]` when transposed else `[M,K]`, `B = [N,K]` when
  transposed else `[K,N]`, `C = [M,N]`), keeps the f16/bf16 + f32 rules, and
  rejects `accumulate = true`.
- The verifier and emitter enforce the operand-specific channel axis (A: K,
  or M with `transpose_A`; B: N, or K with `transpose_B`; C: N) as a power of
  two in `[4,64]`. Diagnostics name the operand and axis.
- The emitter forwards the real transpose flags and keeps the
  `clear_accum=True`-only restriction; `XtaToTx81` maps `enTransA ==
  transpose_A` and `enTransB == !transpose_B`.
- Device results (device 24, CPU f32 reference, integer-valued f16/bf16
  inputs, `atol = 1e-3`): all four transpose combinations pass for f16
  32x16x64, and bf16 32x16x64 with both transposes passes. Channel extents
  exercised are K=64/N=16 (none), M=32/N=16 (transpose_A), K=64/N=16
  (transpose_B), and M=32/K=64/N=16 (both).
- Added rejection tests for N=100 (`B channel axis N`), transposed A with
  M=100 (`A channel axis M`), and `clear_accum=False`.
- Device suite: 144 tsingmicro Python tests pass (plus the C++ dialect smoke
  test), up from the 132-test T4.1a baseline.

### 2026-11-04: T4.1a minimal GEMM

- Added `xta.gemm` with M/N/K i64 attributes, transpose flags, and an
  accumulate flag. The verifier requires static shapes, matching f16/bf16
  inputs, an f32 destination, `A = MxK`, `B = KxN`, `C = MxN`, no transposes,
  and power-of-two M/N/K in `[4, 64]`.
- Added `TileBuilder::gemm` and the pybind binding. The emitter recognizes
  `tl.tileop.gemm` and validates slots 0-12: whole-buffer SPM operands,
  constant M/N/K, `policy` ignored, mbarrier and C offsets required to be 0.
- `xta-to-tx81` emits `tx81.gemm` with `dims = [M, K, N]`,
  `enPsum = !clear_accum`, `enTransA` unchanged, and `enTransB` inverted
  (TileLang's right operand is `[K, N]`, the engine's native form is `[N, K]`).
- `tx81-to-llvm` calls `__Gemm` with all 19 arguments. `dims` is an int32
  array in memory; `srcBias` and `psum` are `dst`; `batchA = batchB = 1`;
  `negScale`/`posScale` are null; relu and all enable flags are off. `bool`
  parameters are declared i8 and the CRT `int64_t` parameters (batch and
  formats) are declared i64.
- `xta-spm-allocate` needs no change: the operands already live in SPM.
- Added `testing/python/tsingmicro/test_tsingmicro_gemm.py`: emitter/lowering
  checks (including a non-square 32x16x64 case that pins `dims = [M, K, N]`),
  transpose/K=100/int8 rejections, and device tests for f16 64³, f16 16³,
  f16 32x16x64, and bf16 64³. The reference is computed on the CPU with
  integer-valued f16/bf16 inputs, so the comparison is exact.
- Device suite: 132 passed on device 24 (plus the C++ dialect smoke test).

### 2026-11-04: T3.4 gather marked not required

- TileLang exposes no generic `T.gather` / index-gather frontend (only the
  CUDA-specific `T.tma_gather4`), so T3.4 is not required for this backend.
- `tx81.gatherscatter` remains available for internal stride copies (reduce
  compaction).
- T3 is complete; T4 GEMM is next.

### 2026-11-04: T3.2 tile-region atomics and grid launch

- Added `xta.atomic` for tile-region `T.atomic_add/min/max` on global
  destinations.
- The lowering brackets a DDR -> SPM read, vector op, and SPM -> DDR write
  with `tx81.atomic_barrier_in/out`, which provide mutual exclusion across
  the 16 TX81 tiles.
- The `txda` adapter now extracts static `T.Kernel` grid extents and passes
  them to `TxdaModule.launch`; previously every kernel launched with
  `grid=(1,1,1)`.
- Added `testing/python/tsingmicro/test_tsingmicro_atomic.py`: emitter and
  lowering checks plus f32 add/min/max and a 16-tile atomic add on device.
- Device suite: 122 passed (device 24).

### 2026-11-04: T3.3 scan (cumsum)

- Added `xta.cumsum` and emitter recognition for `tl.tileop.cumsum` on
  shared buffers; only the innermost axis and `reverse=False` are accepted.
- The CRT `__CumsumPad` path computes an exclusive scan plus per-row totals.
  `xta-spm-allocate` reserves the exclusive/total/scratch SPM windows and the
  lowering adds the source back with `tx81.addvv` to produce the inclusive
  result; in-place output is supported.
- Added `tx81.cumsum` and its `__CumsumPad` LLVM lowering.
- Added `testing/python/tsingmicro/test_tsingmicro_scan.py`: emitter/lowering
  checks, non-innermost/reverse rejection, and f32 1-D/rank-2/rank-3 device
  tests.
- Device suite: 115 passed (device 24).

### 2026-11-04: T3.1 reduce

- Added `xta.reduce` (sum/avg/max/min/mul) and emitter recognition for
  `tl.tileop.reduce`, including the shared -> fragment -> shared wrapper that
  TileLang generates for `T.reduce_*` on shared buffers.
- Fragment buffers now map to SPM for the TX81 backend, so the generated
  wrapper copies lower as `tx81.memcpy` and the engine reads SPM directly.
- The reference Triton TXIR dump (`dev_dbg/reduce/triton_rowsum_dump.py`)
  showed that a C (innermost-axis) reduction pads every output to 16 bytes
  and compacts it with `tx.gatherscatter`. The TX81 path does the same:
  `xta-spm-allocate` reserves a 16-byte-per-output scratch window,
  `xta-to-tx81` reduces into it, and `tx81.gatherscatter` copies the strided
  results into the destination.
- Other axes fold the leading dimensions into H and reduce W directly, so
  no scratch is needed.
- Added `testing/python/tsingmicro/test_tsingmicro_reduce.py`: f32 1-D,
  rank-2 both axes, rank-3 middle/last, max, min, emitter/lowering checks,
  and the `clear=False` rejection.
- Device suite: 106 passed (device 24; device 26 was left busy by an
  interrupted debug probe).
- Recorded the CRT reduce-output padding contract in
  `tsm_mlir_tx81_dependencies.md` and added `K50`: `reduce_mul` can skip the
  scratch/gatherscatter path because its CRT software implementation is
  already compact (performance-only follow-up).

### 2026-11-04: Decorator factory regression test

- `test_tsingmicro_jit.py` now covers the `@tilelang.jit` factory form
  (`kernel = make_copy_kernel(); kernel(a, b)`), explicit
  `target="tx81"`/`execution_backend="txda"`, per-config factory calls, and
  the eager DSL form with an in-place output buffer using the default
  target/backend resolution.
- Eager `T.empty()` output still fails because it maps to `out_idx`, which the
  txda adapter does not implement (`K26`).

### 2026-11-04: Toolchain paths and dependency analysis

- `compile.py` now requires `LLVM_SYSPATH` and `TX8_DEPS_ROOT`, discovers the
  Xuantie GCC SDK below `TX8_DEPS_ROOT`, and no longer bakes in local default
  paths.
- `run_tsm_mlir_tests.py` sources `tsm_env_setup.sh` and passes the exported
  toolchain variables to the pytest environment.
- Added `tsm_mlir_tx81_dependencies.md` and its docs index entry, recording
  the external toolchain requirements and the self-containment analysis.
- The JIT cache key now also stamps the Xuantie SDK path and GCC metadata;
  `K39` moved to `RESOLVED`.
- Project runner: 90 passed (C++ dialect smoke test + 89 tsingmicro tests).

### 2026-11-04: T2.3b rank 4-5 and tail coverage

- Verified the existing rank-generic broadcast lowering on rank-4 and rank-5
  buffers with 2-D inner/outer suffixes/prefixes; no lowering change was
  needed.
- Verified non-divisible element counts (3x5 and 7 elements) on the device.
  The CT vector operations accept the odd counts directly; no vector-width
  padding is required.
- Added six emitter/lowering cases and six device cases.
- Moved `K13` (rank 4-5 / tail coverage) to `RESOLVED`.
- Device suite: 89 passed.

### 2026-11-04: Known limitations and bugs register

- Replaced the short "Known Issues" list with a status register. Open items
  (`K10`-`K44`) cover integer precision, broadcast/rank coverage, fused
  temporary usage, the emitter subset, the runtime ABI, and cache/toolchain
  constraints; resolved items (`K01`-`K07`) keep their rows with commit
  evidence.
- The register is now the single place to record new limitations and to flip
  an item to `RESOLVED` when it is fixed, rather than deleting it.

### 2026-11-04: T2.3b fused elementwise expressions

- The emitter now walks the complete expression tree of a `T.Parallel` store
  instead of accepting one binary or unary operation. Every arithmetic/unary
  node is written into a full-shape SPM temporary and emitted as the existing
  `xta.elementwise`/`xta.unary` operation, so no dialect or C++ lowering change
  was needed.
- A subexpression with no full-shape operand (for example `a[i] * 2` in a
  rank-2 loop, or `a[i] + b[i]` where both are outer broadcasts) is first
  materialized by filling a temporary with zero and adding the broadcast to
  it.
- Integer nodes keep the mode-0 policy: each node converts to f32 and back.
- Emitter/FileCheck tests cover `a[i] * 2 + b[i]`, inner-broadcast fusion,
  `T.abs(a[i] + b[i])`, `(a + b) * (a - b)`, broadcast+scalar, and i32.
- Device tests cover the same patterns end-to-end.
- Device suite: 77 passed.

### 2026-11-04: T1.11 TX81 JIT disk cache

- `TxdaKernelCache` now uses the shared `KernelCache` key, in-memory cache, and
  atomic staging/rename path instead of compiling on every request.
- Cache entries contain the emitted `xta` MLIR (`xta.mlir`), the pure `tx81`
  dialect output (`tx81.mlir`), the LLVM dialect module (`llvm.mlir`),
  `kernel.ll`, the linked ELF (`kernel.so`), `params.json`, and the
  integrity `manifest.json`. The host-source slot holds a one-line note to
  satisfy the shared cache contract, and the post-`--tx81-to-llvm` module is
  not retained (use `--mlir-print-ir-after-all` or `workdir=` to inspect it).
- `compile_kernel_artifact` splits the pass list at `--tx81-to-llvm` and runs
  tsm-opt twice; the extra invocation costs about 20 ms and keeps the `tx81`
  instruction-selection layer inspectable.
- `compile_kernel_artifact` returns the ELF plus the text intermediates, so
  codegen and the adapter can hand the same artifact to the cache.
- `TxdaKernelAdapter.from_database` loads the ELF and intermediates from the
  cache and never runs the emitter or tsm-opt. `TxdaKernelCache` writes the
  extra IR files into the staging directory through its existing source-save
  override, so the shared `KernelCache` save flow is unchanged.
- The cache key adds a TX81 toolchain stamp: content hashes of the
  `tilelang/tsingmicro` and `tilelang/jit/adapter/txda` Python sources,
  `tsm-opt`, `libvr.a`, the TX81 runtime static libraries, and LLVM tool
  size/mtime. Rebuilding any of them invalidates old entries.
- Added `testing/python/tsingmicro/test_tsingmicro_cache.py`: the cache entry
  contents are verified, a disk hit is proven by making compilation/emission
  raise, and the loaded ELF is executed on device.
- Device: the tsingmicro suite passes 64/64.

### 2026-11-04: T2.3a unary elementwise (abs/sqrt/rsqrt)

- Added `xta.unary` with an `UnaryKind` enum (abs/sqrt/rsqrt), a builder method,
  and a pybind binding. Input and output are full-shape f16/bf16/f32 buffers
  with matching element type and shape; vector unary operations have no
  broadcast form.
- The emitter recognizes `T.abs`, `T.sqrt`, and `T.rsqrt` stores inside one
  `T.Parallel` nest. The standard TileLang lowering rewrites `rsqrt` to
  `1 / sqrt(x)` and lowers f32 `sqrt` to `call_pure_extern("sqrtf")`, so the
  matcher handles the TIRX intrinsic, the pure-extern call, and the reciprocal
  form.
- `xta-to-tx81` lowers to `tx81.absvv`/`sqrtvv`/`rsqrtvv`;
  `tx81-to-llvm` emits `__AbsVV`/`__SqrtVV`/`__RsqrtVV`.
- FileCheck fixtures and the emitter tests cover all three operations and the
  f16 data format.
- Device: the elementwise file passes 19/19 (f32 abs/sqrt/rsqrt and f16 abs);
  the tsingmicro suite passes 61/61 on device 26.

### 2026-11-04: Vendor the TX81 CRT

- Copied `crt/` (CMakeLists.txt, README.md, `include/Tx81/`, `lib/Tx81/`)
  from the Triton TX81 tree to `tilelang/tsingmicro/crt/`; the `test/`
  directory and the git-log dump were not copied.
- Added `cmake/Tx81Crt.cmake` and `add_subdirectory(crt)` in both TX81 CMake
  projects. The vendored sources compile into the `vr` target as part of the
  normal build (`tsm-opt` + `vr` for `--tx81`, all targets for `--standalone`,
  `tilelang_tsm_exchange` + `vr` for `--main`). `--tx81`/`--standalone`/`--main`
  pass `TX8_DEPS_ROOT`; Xuantie GCC is auto-detected below it.
- `tilelang/tsingmicro/compile.py` only searches the build/install directories
  for `libvr.a`; it never builds the CRT. The archive is installed to
  `tilelang/lib` for wheel/runtime use. The `TRITON_TX81_ROOT` lookup was
  removed, and the build script no longer reads the Triton LLVM pin.
- Verified that the locally built archive exports the same 223 CRT symbols as
  the prebuilt `libvr.a`.
- All TX81 tests still pass through the local archive.
- Simplified `build_tsm_mlir.sh`: `./build_tsm_mlir.sh` is now the full build
  (main tree + `tsm-opt` + CRT); `--main`, `--full`, `--tx81`, and
  `--standalone` were removed. `--editable` runs the full build and then an
  editable install. The main build enables `TSM_MLIR_BUILD_TEST` so the C++
  smoke test remains covered.
- The full build is incremental and uses ccache when available, including the
  CRT cross-compilation. With a warm cache, `cmake --build --target clean`
  followed by a full rebuild reports 100% ccache hits and takes seconds; only
  changed files recompile.

### 2026-11-03: T2.2 integer elementwise and rank-3 broadcast

- Classified compute: elementwise and reduce are CT-class (CT vector engine);
  GEMM and conv are NE-class (neural engine).
- The TX81 CT engine has no integer vector arithmetic. i8/i32 elementwise now
  converts inputs to f32, runs the existing f32 `tx81.*vv`/`*vs` operation, and
  converts the result back.
- `xta-spm-allocate` reserves a f32 shadow buffer per integer input and for the
  output (recorded in the `f32_scratch` attribute); `xta-to-tx81` emits
  `tx81.int8_fp32`/`tx81.int32_fp32` and `tx81.fp32_int8`/`tx81.fp32_int32`;
  `tx81-to-llvm` lowers them to `__INT8_FP32`, `__INT32_FP32`, `__FP32_INT8`,
  and `__FP32_INT32`.
- Removed the per-element core scalar loop. On this runtime, core scalar SPM
  stores are not coherent with the CT/DMA queues: after an earlier CT kernel,
  a following WDMA copied stale SPM (verified with f32/f16 prior kernels).
  `__Barrier` does not fix it and the CRT exports no cache-clean symbol.
- This is the high-performance (mode 0) policy of the reference Triton backend.
  Modes 1/2 (exact i32/i64) remain open because they need a coherent exact
  integer path.
- Integer division is rejected: f32 division loses low bits above 2^24 and the
  CT reciprocal can round low, and the reference remainder correction is not
  implemented yet.
- Rank-3 broadcast (1-D and 2-D inner suffix and outer prefix) is verified in
  the emitter/FileCheck tests and on device.
- `testing/tsingmicro` now holds only the `.mlir` fixtures; all Python tests
  moved to `testing/python/tsingmicro`.
- Project suite: the elementwise device file passes 13/13.

### 2026-11-03: T2.1 TIRX elementwise and broadcast

- Added `xta.elementwise` with a binary op enum (add/sub/mul/div/max/min), a
  broadcast kind, and an optional scalar value; added builder and pybind
  support.
- The emitter recognizes `T.Parallel` loops with one BufferStore and
  classifies none/scalar/inner/outer broadcast from the buffer indices.
- Added TX81 `addvv`/`subvv`/`mulvv`/`divvv`/`maxvv`/`minvv`,
  `addvs`/`subvs`/`mulvs`/`divvs`/`maxvs`/`minvs`, and their
  `__AddVV`/`__AddVS`/... CRT lowering.
- `xta-to-tx81` unrolls inner broadcasts into VV rows and outer broadcasts
  into VS rows with the scalar loaded from SPM.
- Device tests pass for f32 none/scalar/inner/outer and f16/bf16 add.
- i8/i32 are rejected: the CRT vector arithmetic returns zeros, so a
  scalar or alternative instruction path is still needed.
- Project suite: 76 tests, 73 pass, 3 skip, 0 fail.
- Next: T2.2 integer dispatch, unary ops, region expressions, and rank 3-5.

### 2026-11-03: Rename the Python MLIR package to `emit`

- `tilelang/tsingmicro/tsm_mlir/` is now `tilelang/tsingmicro/emit/`.
- Imports are `tilelang.tsingmicro.emit`; the native module
  `tilelang_tsm_exchange` and the build/test script names are unchanged.

### 2026-11-03: T1.10 TX81 backend and JIT

- Registered `tilelang/tsingmicro/backend.py` for the generic TVM `ext_dev`
  target kind with the `tx81` key; `target="tx81"` is normalized there.
- The TX81 pipeline binds the target and marks the kernel as a device function;
  the `xta` emitter and `tsm-opt` produce the RISC-V ELF.
- Added the `txda` execution backend and the JIT adapter under
  `tilelang/jit/adapter/txda/`. `tilelang.compile(..., target="tx81",
  execution_backend="txda")` launches through Kuiper.
- Added `testing/tsingmicro/test_tsingmicro_jit.py`; explicit `target="tx81"`,
  explicit `execution_backend="txda"` with a default target, and the no-argument
  form all run the emitted copy kernel on device 26 and match the reference.
- Registered the TX81 target detector first in auto detection, so a TX81 device
  becomes the default target without changing the other backend detectors.
- Project suite: 76 tests, 73 pass, 3 skip, 0 fail.
- Next: T2 elementwise and broadcasting.

### 2026-11-03: Rename the native extension to `tilelang_tsm_exchange`

- The pybind extension, CMake target, loader glob, build-script target, wheel
  checks, and docs are now `tilelang_tsm_exchange`.
- The Python package remains `tilelang.tsingmicro.emit`; the
  `TSM_MLIR_ONLY`/`TSM_MLIR_LIB` environment variables, script names, and build
  directories are unchanged.

### 2026-11-03: Rename the generic Python test suite

- `testing/python/tsm_mlir/` is now `testing/python/tsingmicro/` to match
  `tilelang.tsingmicro.emit`.
- Test file names are unchanged; the runner discovers the new suite path.

### 2026-11-03: Move the generic Python MLIR package under `tilelang/tsingmicro`

- `tilelang/tsm_mlir/` is now `tilelang/tsingmicro/emit/`; imports are
  `tilelang.tsingmicro.emit`.
- At that step the native module name stayed `tsm_mlir`; the next entry
  renames it to `tilelang_tsm_exchange`. The `TSM_MLIR_ONLY`/`TSM_MLIR_LIB`
  environment variables and build directories are unchanged.
- The loader parent indices are adjusted for the deeper package, and the wheel
  verification imports the new path.

### 2026-11-03: Move the TX81 backend under `tilelang/tsingmicro`

- `src/tsm_mlir/` is now `src/tsingmicro/`; its CMake project is
  `TsmInterfaceMLIR`. The xta dialect, `TileBuilder`, pybind module, and smoke
  test keep their existing responsibilities.
- `3rdparty/tsm-mlir/` is now `tilelang/tsingmicro/` with CMake project
  `TsingMicroMLIR`; there are no new `3rdparty` files.
- The Python adapter moved from `tilelang/txda/` to `tilelang/tsingmicro/`;
  imports are `tilelang.tsingmicro`.
- `testing/tx81/` is now `testing/tsingmicro/`, and the tests are named
  `test_tsingmicro_*`.
- Build directories stay `build-tsm-mlir` and `build-tsm-opt`. At this step
  the generic Python emitter remained at `tilelang/tsm_mlir/`; the next entry
  moves it under `tilelang/tsingmicro/`, and the native module stays
  `tsm_mlir`.
- The C++ sources under `tilelang/tsingmicro/` are excluded from the wheel and
  kept in the sdist.

### 2026-11-03: T1.9 kernel-argument lowering

- `xta-to-tx81` now treats entry-block memref arguments as global buffers.
- The function ABI is rewritten to the Kuiper `(i64)` argument buffer;
  parameter `i` is loaded from the slot at `%args + i * 8` with
  `llvm.inttoptr`, `llvm.getelementptr`, and `llvm.load`.
- Copies and fills accept kernel parameters alongside shared/global
  allocations.
- Added `@kernel_args` FileCheck coverage and on-device copy/fill tests that
  emit parameter kernels, compile them to RISC-V ELFs, and run them on
  device 26.
- Global fills now stage through a reserved 64 KiB SPM scratch
  (`memset` + `barrier` + `wdma`); the SPM allocator reserves that window.
- Fixed `xta-to-tx81` to load the arith and func dialects before creating
  `arith.constant` or rewriting the signature.
- Project suite: 59 tests, 56 pass, 3 skip, 0 fail.
- Next: T1.10 TX81 backend/JIT registration.

### 2026-11-03: T1.8 TIRX to `xta` emitter

- Added `tilelang/tsingmicro/emit/emitter.py` with `emit_prim_func`.
- Supports kernel buffer/scalar parameters, `alloc_shared`, `alloc_global`,
  `alloc_local`, whole-buffer `T.copy` and `T.fill`, `T.sync_threads`, and
  blockIdx program ids.
- Rejects serial loops, partial regions, dynamic shapes, non-identity
  strides, and unknown TIRX calls with `EmitError`.
- Added five tests in `testing/python/tsingmicro/test_emitter_t1.py`: the
  parameter kernel, 2D program ids, the alloc kernel lowered through
  `tsm-opt` to `tx81.memset`/`rdma1d`/`wdma1d`/`barrier`, serial-loop
  rejection, and partial-region rejection.
- Project suite: 56 tests, 53 pass, 3 skip, 0 fail.
- Next: T1.9 kernel-argument lowering.

### 2026-11-03: T1 completed-task board recorded

- Recorded T1.1–T1.7, the `xta`/TSM renames, and the build/test robustness
  work as DONE in the "T1 Completed Work" table.
- Verified baseline at commit `4a1b662d`: clean full build with
  `TSM_USE_MLIR=ON`, standalone T0 10 passed, and the project suite at
  51 tests (48 pass, 3 skip, 0 fail).
- The next-stage board remains T1.8–T1.10.

### 2026-11-03: T1.8–T1.10 task decomposition

- Recorded the next-stage board: T1.8 TIRX-to-`xta` emitter (`NEXT`), T1.9
  kernel-argument lowering, and T1.10 TX81 backend/JIT registration.
- Baseline: commit `4a1b662d`; clean full build with `TSM_USE_MLIR=ON`;
  project suite 51 tests, 48 pass, 3 skip, 0 fail.
- The emitter is expected to consume `tl.tileop.copy`, `tl.tileop.fill`,
  `tirx.tvm_storage_sync`, `T.Kernel` grid variables, and TIR allocations.
- The "T1 Next Stage Task Board" section is the live checklist. Append an
  entry here whenever a task starts, finishes, or changes scope.

### 2026-11-03: TSM branding for the Python package and build switch

- The Python wrapper package is now `tilelang.tsingmicro.emit` (directory
  `tilelang/tsingmicro/emit/`). Imports become
  `from tilelang.tsingmicro.emit import TileBuilder`.
- The main build switch is now `TSM_USE_MLIR` (was `TILELANG_USE_MLIR`).
- The native `tsm_mlir` module and the `TSM_MLIR_ONLY`/`TSM_MLIR_LIB`
  environment variables are unchanged by this step; the native extension is
  later renamed to `tilelang_tsm_exchange`.

### 2026-11-03: Rename the MLIR module, builder, and dialect classes

- `tilelang_mlir` is now `tsm_mlir`: the native pybind module, source
  directory, CMake target, standalone build directory, test suite, scripts,
  docs, and the `TSM_MLIR_ONLY`/`TSM_MLIR_LIB` environment variables. The
  public Python import path remained `tilelang.mlir` at that step; the later
  TSM branding step moved it to `tilelang.tsingmicro.emit`.
- `TileLangBuilder` is now `TileBuilder` (`TileBuilder.{h,cpp}`, CMake target
  `TileBuilder`).
- `TileLangDialect` is now `XtaDialect`; the TableGen inputs are
  `XtaDialect.td`, `XtaOps.td`, and `XtaAttrs.td`, with generated `Xta*.inc`
  files and the `XtaDialect` CMake target.
- The conversion implementation moved to `XtaToTx81` (`XtaToTx81.cpp`,
  `XtaSpmAllocate.cpp`, and the `registerXta*` functions).
- Scripts are `build_tsm_mlir.sh` and `run_tsm_mlir_tests.sh`; the standalone
  build directory is `build-tsm-mlir`; the C++ smoke test is
  `xta-dialect-test`.
- At that step the project-level switch was still `TILELANG_USE_MLIR`; the
  later branding step renamed it to `TSM_USE_MLIR`. Golden files, tests,
  `.clangd`, and docs are updated; the old environment variables and command
  names no longer work.

### 2026-11-03: Rename the interface dialect to `xta`

- The backend-neutral interface dialect is renamed from `tilelang` to `xta`
  (X-form Tensor Accelerator). TileLang's core abstraction is applying layout
  transforms and pipeline schedules to tiles, so the IR gets a standalone name
  instead of claiming the TileLang project name.
- Hard cut, IR-visible names only:
  - dialect prefix `tilelang.` to `xta.`;
  - C++ namespace `mlir::tilelang` to `mlir::xta`;
  - attribute prefixes `#tilelang.*` to `#xta.*`;
  - pass names `tilelang-to-tx81`, `tilelang-spm-allocate`, and the planned
    `tilelang-pipeline`/`tilelang-sync-plan` to their `xta-` forms.
- At that point the module/directory/library names and C++ class names were
  unchanged; the later TSM/xta structural rename updated them.
- Earlier progress entries below keep the former name because they record what
  was built at the time.

### 2026-11-03: T1.7 builder kernel parameters

- `TileBuilder` now creates the kernel signature incrementally:
  - `bufferParam(shape, elementType)` (Python: `buffer_param`) appends a memref
    function argument for a TIR global buffer and returns a `ValueHandle`;
  - `scalarParam(type)` (Python: `scalar_param`) appends a scalar argument for
    a TIR handle or shape variable.
- Arguments are appended in insertion order and the `func.func` type is updated
  for each one, so the emitter can bind `PrimFunc.params` by index. Parameters
  added after body operations remain valid; the emitter is expected to add all
  parameters first.
- Validation rejects empty shapes, non-positive static dimensions, unsupported
  element dtypes, and non-scalar scalar parameters with explicit errors.
- Kernel parameter values flow through `copy`, `fill`, and later tile
  operations like any other handle.
- Tests: four new cases cover buffer parameters with copies into shared memory,
  mixed buffer/scalar signatures, and the rejection paths. The T0 suite is now
  10 passed.
- Not yet done: `xta-to-tx81` still requires `xta.alloc` results, so a kernel
  that reads or writes a parameter does not lower yet. That lowers with the
  TIR-to-`xta` emitter.

### 2026-11-03: TX81 device selection for tests

- The test runner now probes physical devices `26, 24, 28` in separate
  processes and exposes the first working one through
  `TXDA_VISIBLE_DEVICES`.
- `--txda-device N` pins a device; `--txda-devices 28,26,24` changes the
  candidate order; an external `TXDA_VISIBLE_DEVICES` is respected unless a
  pin is given.
- Single-device visibility avoids a TXDA allocator abort seen when probing
  three devices in one process.
- Default selection on this host is device 26; copy and fill tests pass.

### 2026-11-03: T1.6 TX81 compile and Kuiper launch path

- Added `tilelang/tsingmicro/compile.py`: `tsm-opt` to `mlir-opt` to
  `mlir-translate` to RISC-V `clang`, then Xuantie GCC plus the CRT and
  `libvr.a`.
- Added `tilelang/tsingmicro/runtime.py`: Kuiper `txModuleLoad`,
  `txModuleGetFunction`, and `txLaunchKernel` through `ctypes`, with
  `torch.txda` stream binding and a 64-bit-slot kernel argument buffer.
- The kernel ABI is a single `void *args` buffer; the hand-written T1 kernels
  load pointer arguments at 8-byte offsets.
- Fixed device selection to use `torch.txda.current_device()`. Launching on
  device 0 while tensors lived on `txda:31` produced zero-filled output.
- Added `tx81.barrier` between DMA stages; the copy and fill kernels now pass
  on hardware.
- Device tests:
  - copy: DDR to SPM to DDR, values match;
  - fill: `__Memset` to SPM then `__Wdma1d` to DDR, values match.
- Host test compiles the copy kernel to a RISC-V ELF and checks the ELF magic.
- Project total: 47 tests, 44 pass, 3 skip, exit code 0.

Next: port the TIR-to-`tilelang` emitter and register the TX81 backend/JIT so
real TileLang kernels run through this path.

### 2026-11-03: T1.5 SPM allocator v0

- Added `tilelang-spm-allocate`. It assigns sequential per-function offsets,
  aligns to each allocation's alignment, checks the SPM capacity
  (3 MiB minus two 0x10000 windows), and stores `allocation.offset`.
- `tilelang-to-tx81` now consumes `allocation.offset` and fails with an
  actionable error if the allocator was not run.
- Verified offsets `0` and `64` for two 16-element f32 buffers, and a clear
  capacity failure for a 4 MiB shared allocation.
- `testing/tsingmicro` passes with the allocator in the pipeline.

Next: T1.6 `txda` Kuiper execution backend and device e2e.

### 2026-11-03: T1.4 `tilelang` to `tx81` lowering

- Renamed `tilelang.barrier` to `tilelang.sync`. The interface layer is
  hardware-neutral; `barrier` is GPU-specific. A `scope` attribute can be
  added when another chip needs to distinguish tile, block, device, or pipeline
  synchronization.
- Added the `tilelang-to-tx81` pass:
  - `tilelang.sync` to `tx81.barrier`;
  - `tilelang.program_id` to `tx81.program_id`;
  - `tilelang.fill` to `tx81.memset`;
  - `tilelang.copy` shared-to-shared to `tx81.memcpy`, global-to-shared to
    `tx81.rdma1d`, and shared-to-global to `tx81.wdma1d`.
- Added a minimal per-function sequential allocator: SPM starts at `0x10000`,
  DDR uses a temporary `0x1000000` base until the T1.6 runtime ABI.
  DDR-to-DDR copies are rejected.
- `tsm-opt --tilelang-to-tx81 --tx81-to-llvm` FileCheck passes, including
  `__Memset`, `__Memcpy`, `__Barrier`, `__get_pid`, `__Rdma1d`, and
  `__Wdma1d`.
- Project total: 44 tests, 41 pass, 3 skip, exit code 0.

Next: T1.5/T1.6 runtime path (`txda` Kuiper loader/launcher) and device e2e.

### 2026-11-03: T1.3 `tilelang.fill` and verifiers

- Added `tilelang.fill` with a scalar value operand; the C++ builder creates a
  typed `arith.constant` from the destination element type.
- Added verifiers for `program_id` (axis 0..2), `alloc` (positive alignment and
  non-empty layout kind), `copy` (matching element types), and `fill` (value
  type matches the destination element type).
- Linked `MLIRArithDialect` into the builder and pybind module.
- Tests: `test_builder_fill` passes; project total 43 tests, 40 pass, 3 skip,
  exit code 0.

`tilelang.fill` example:

```mlir
%cst = arith.constant 0.000000e+00 : f32
tilelang.fill %buf, %cst : memref<16xf32>, f32
```

Next: T1.4 `tilelang` to `tx81` lowering for copy, fill, barrier, and
program_id.

### 2026-11-03: T1.1 minimal `tx81` layer implemented

- Added `tilelang/tsingmicro` with six operations: `barrier`, `memset`,
  `memcpy`, `rdma1d`, `wdma1d`, and `program_id`.
- `tx81-to-llvm` lowers them to `__Barrier`, `__Memset`, `__Memcpy`,
  `__Rdma1d`, `__Wdma1d`, and `__get_pid`. No Triton or MagicKernel dependency.
- `tsm-opt` builds against LLVM 22 and exposes only
  `arith, builtin, func, llvm, memref, scf, tx81` dialects.
- FileCheck passes on `tx81-to-llvm.mlir`.
- Added `./build_tsm_mlir.sh --tx81`; it builds only the tool, in about
  12 seconds.
- Added `testing/tsingmicro/test_tsingmicro_opt.py`; `./run_tsm_mlir_tests.sh` discovers
  it automatically and runs `tsm-opt` plus FileCheck.
- Current project test run: 42 tests, 39 pass, 3 skip, exit code 0.

Next: T1.3/T1.4 (`tilelang.copy` / `fill` / `barrier` / `program_id` to
`tx81`) and the SPM allocator v0.

### 2026-11-03: T1.1/T1.2 minimal instruction layer

- Revised the plan to the minimal principle: add only what T1 executes.
- The minimal `tx81` layer has five ops: `barrier`, `memset`, `rdma`/`wdma`,
  `memcpy`, and `program_id`, lowered to the CRT symbols `__Barrier`,
  `__Memset`, `__Rdma`/`__Wdma`, `__Memcpy`, and `__get_pid`.
- The full TSM/FlagTree toolchain is not vendored. No Terapines MLIR source is
  copied; only the authorized CRT and toolchain are reused.
- Not added until needed: GEMM/reduce/vector ops, `Tx81MemrefToLLVM`, the
  `Address` dialect, `KernelArgBuffer`, barrier insertion, DMA base-address
  resolution, and kernel symbol export.
- Estimated T1.1/T1.2 effort drops from 4 to 6 weeks to 1 to 2 weeks.

### 2026-11-03: Test automation

- Added `run_tsm_mlir_tests.sh` and
  `maint/scripts/run_tsm_mlir_tests.py`.
- The runner auto-discovers `test_*.py` files under the project roots
  (`tsm_mlir`, `backend`, `target`, and the future `tx81`/`tsingmicro`
  suites). `--scope all` discovers every top-level suite under `testing/`.
- Results are collected as JUnit XML under `build/test-results` and printed as
  a per-suite table with tests, pass, fail, error, skip, time, and status.
- When CUDA is unavailable, CUDA and CuTeDSL cases are filtered out by name;
  `--include-cuda` overrides the filter. Failures caused only by other missing
  hardware/runtime are reported as `ENV` and do not fail the run.
- Default project run after filtering: C++ smoke test 1 pass,
  `tsm_mlir` 5 pass, `backend` 16 tests (13 pass, 3 skip), `target` 19
  pass. Total 41 tests, 38 pass, 3 skip, exit code 0. With `--include-cuda`
  the three CUDA-related failures return and are reported as `ENV`.
- `--scope all` discovers `testing/python` (417 test files) and
  `testing/ascend` (127 test files) without duplicate roots.
- The project scope now prints every executed case with `PASS`, `SKIP`, or
  `ENV`, followed by the per-suite table. `--no-cases` prints only the table;
  `--cases` forces the case list for `--scope all`.

### 2026-11-03: Per-Python wheel and source exclusion

- Removed `wheel.py-api = "cp39"`. Wheels now target the build interpreter
  (`cp310`), matching the non-stable-ABI `tsm_mlir` pybind extension.
- Added `[tool.scikit-build.wheel].exclude` for `tsm_mlir/**` and
  `tilelang/src/tsingmicro/**`. The MLIR C++ sources are no longer shipped
  in the wheel; they remain in the sdist so source builds still work.
- Python 3.10 is the currently supported wheel target.
- Result: `dist/tilelang-0.1.15+tx81.git96b947db-cp310-cp310-linux_x86_64.whl`
  (45 MB) contains `libtilelang.so` and `tilelang_tsm_exchange*.so`, contains no
  `tilelang/src/tsingmicro/` sources, and imports/verifies successfully.
  The build script now rejects a wheel that still carries those sources.

### 2026-11-03: Editable default and `--whl`

- The build script now defaults to an editable install with
  `TSM_USE_MLIR=ON`; `--pip` remains as an alias.
- Added `--whl`: builds a wheel into `dist/` (or `WHL_DIR`), enables
  `TSM_USE_MLIR`, labels the wheel with `TILELANG_BACKEND_LABEL` (default
  `tx81`), and checks that `tilelang/lib/tilelang_tsm_exchange*.so` is present.
- `--whl --test` installs the wheel into a temporary target, removes an
  editable-checkout finder from the test process, and verifies that
  `tilelang.tsingmicro.emit` imports from the wheel.
- `version_provider.py` now honors `TILELANG_BACKEND_LABEL`, so a TX81 wheel is
  named `+tx81` instead of the default `+cuda`.
- Validated the default editable path:
  `./build_tsm_mlir.sh --test` completed in 16 seconds; the editable
  install reports `tilelang 0.1.15+tx81.git96b947db` and the five T0 tests pass.

### 2026-11-03: Wheel packaging verification

- Started `pip wheel . --no-build-isolation --no-deps` with
  `TSM_USE_MLIR=ON`, the TX81 LLVM/MLIR paths, and the backend-off flags.
- Target: confirm `tilelang/lib/tilelang_tsm_exchange*.so` is inside the wheel and that
  the installed package imports `tilelang.tsingmicro.emit` without
  `TSM_MLIR_ONLY`.
- Result: `dist/tilelang-0.1.15+tx81.git96b947db-cp39-abi3-linux_x86_64.whl`
  (45 MB) contains `tilelang/lib/libtilelang.so` and
  `tilelang/lib/tilelang_tsm_exchange.cpython-310-x86_64-linux-gnu.so`.
- Installed into `/tmp/tilelang_wheel_test`; `tilelang.tsingmicro.emit` imported from the
  wheel and `barrier` + `verify_and_print` succeeded.
- `--whl --test` completed in 19 seconds.

### 2026-11-03: Full main build

- Initialized `3rdparty/tvm` with
  `git submodule update --init --recursive 3rdparty/tvm`; HEAD is the pinned
  `4211874e9e4b8770fd20ad0d98ab80afd1df5028`.
- The build script now defaults the main build to
  `-DUSE_CUDA=OFF -DUSE_ROCM=OFF -DUSE_ASCEND=OFF -DUSE_LLVM=OFF`; override
  `EXTRA_CMAKE_ARGS` to change the backend set.
- Started the full main build with `TSM_USE_MLIR=ON` and those backend defaults.
- Restarted it with the updated script, which now prints a step-by-step,
  aligned status view with `[n/N]` phases and `✔`/`!`/`✖` result markers.
- The first full run built the main library but skipped `tsm_mlir`: TVM
  already defines a `USE_MLIR` option, so the two switches collided. Renamed
  the TileLang switch to `TSM_USE_MLIR` and restarted the build.
- `3rdparty/cutlass` was initialized automatically during configure.
- Final full run passed:
  - Configure: `TSM_USE_MLIR=ON` and the expected MLIR/LLVM packages.
  - Build: incremental, 10 seconds; produced
    `build/lib/tilelang_tsm_exchange.cpython-310-x86_64-linux-gnu.so` (about 5.2 MB).
  - Tests: five Python T0 tests passed.
  - Total script time: 14 seconds for the incremental run.

### 2026-11-03: Build script and toolchain pin check

- Added `maint/scripts/build_tsm_mlir.sh` and a root wrapper
  `build_tsm_mlir.sh`.
- Modes: `--check-only`, `--standalone` (default), `--main`, `--test`,
  `--install`, `--pip`, `--clean`, `--full`, `--jobs`, `--verbose`.
- The script checks the LLVM version, the TX81 pinned commit in
  `triton_tx81_v3.6/cmake/llvm-hash.txt`, and the `LLVM_DIR` recorded in the
  TX81 build cache; it warns on a mismatch.
- Validation: `--check-only` reports LLVM 22.0.0git at
  `/login_home/chengwei/workspace/gerrit/llvm-22`, the TX81 pin
  `f6ded0be897e2878612dd903f7e8bb85448269e5`, and a matching `LLVM_DIR`.
  `--standalone --test` builds and passes the C++ smoke test plus five Python
  tests. `--main` stops with the expected TVM-submodule message.

### 2026-11-03: Main build integration

- Added `TSM_USE_MLIR` to the root CMake. When enabled, the root adds
  `src/tsingmicro` as a subdirectory and builds a separate
  `tilelang_tsm_exchange` shared module. `libtilelang.so` still does not link MLIR.
- In-tree builds place the module in `<build>/lib` and install it to
  `tilelang/lib`; standalone builds keep the module under the standalone build
  tree.
- The Python loader now searches `tilelang/lib` first, then the development
  build directories.
- Added `pybind11>=2.12` to `requirements-dev.txt` and the PEP 517 build
  requirements.
- Validation: a wrapper project that calls `add_subdirectory` on
  `src/tsingmicro` (simulating the main build) configured and built
  successfully. The module landed in `build/lib` and imported through
  `tilelang.tsingmicro.emit`.
- Not yet run: the full main build, because `3rdparty/tvm` is not initialized in
  this checkout.

### 2026-11-02 and 2026-11-03: T0 skeleton

- Added the `tilelang` dialect TableGen files, C++ dialect, and C++ smoke test.
- Added the C++ `TileBuilder` with opaque `ValueHandle`s, automatic
  function terminator handling, module verification, and pass-pipeline support.
- Added the pybind module and Python loader.
- Added the `TSM_MLIR_ONLY=1` light-import path so the MLIR layer can be
  used without the full compiler build.

## Known Limitations and Bugs

This is the single register for known limitations and bugs. When an item is
fixed, change its status to `RESOLVED` and add the commit/test evidence instead
of deleting the row, so the history stays visible.

Status values: `OPEN` (known, not fixed) and `RESOLVED` (fixed and verified).

### Open

| ID | Area | Limitation or bug | Notes |
| --- | --- | --- | --- |
| K10 | Semantics | Integer elementwise runs through f32 (mode 0), so values above 2^24 lose low bits. Triton `PRECISION_MODE` 1/2 and an exact integer path are not implemented. | The core scalar fallback is unusable (K28). |
| K11 | Semantics | Integer division is rejected. The f32 reciprocal can round low and the reference remainder correction is not implemented. | `xta-to-tx81` reports the error. |
| K12 | Semantics | Every node of a fused integer expression converts int -> f32 -> int, so rounding is applied per node instead of once over the whole expression. | Accepted mode-0 behavior for now. |
| K17 | Fused expr | A plain copy store such as `c[i] = a[i]` is rejected; only arithmetic/unary roots are supported. | Use `T.copy`. |
| K18 | Unary | Unary operations have no broadcast form at the `xta`/`tx81` layer. | The emitter evaluates a unary over a broadcast operand on the operand's own small shape (K16) and keeps the result a broadcast. Exposed kinds: `abs`, `sqrt`, `rsqrt`, `neg`, `recip`, `exp`, `exp2`, `log2`, `ln`, `tanh`, and `sigmoid` (legalized sigmoid folds to the hardware op, K76). |
| K19 | Emitter | `T.copy`/`T.fill` originally accepted whole-buffer regions only. | Partial copies with one SPM side are now supported: `xta.copy_region` carries the flat element offsets, the region extents, and the buffer strides, and lowers to one strided DMA (`tx81.rdma4d`/`wdma4d`, CRT `__Rdma4d`/`__Wdma4d`). A partial region with two global sides is still rejected, as is a region with more than three outer descriptor axes. |
| K20 | Emitter | Dynamic shapes, non-row-major strides, and unsupported dtypes are rejected at emission time. | A global buffer's outermost extent may now stay symbolic and lowers to a `kDynamic` memref (Phase 3, `tsm_mlir_tx81_dynamic_shape.md` §4); the region copies that touch it keep static extents. Inner symbolic axes, dynamic loop bounds, and non-row-major strides are still rejected. |
| K21 | Emitter | Only block-level thread bindings (`blockIdx.x/y/z`) were supported; any other loop was rejected. | A static serial loop is now unrolled (up to 1024 iterations), so a tiled GEMM's K loop is expressible; `T.Pipelined` is accepted; K86 later added staging-slot rotation for `num_stages >= 2` (`tsm_mlir_tx81_pipeline.md` §9). A serial loop with a run-time bound is now emitted as `xta.loop` and lowered through `scf.for` to CFG branches (Phase 4a); `threadIdx` loops, buffer-extent bounds, and dynamic pipelining remain unsupported. A dynamic buffer extent is now bound as a trailing scalar kernel parameter (Phase 4b), so it may bound a run-time loop or a uniform condition; the launch appends the value read from the call tensor. Buffer-extent bounds, `A[m - 1]`, and conditions over the extent work on one compiled kernel. Partial tile predicates and varlen still need work. |
| K22 | Emitter | One `T.Parallel` nest must contain exactly one `BufferStore`; multiple stores, branches, and other statements are rejected. | A body may now hold several stores (each is one elementwise pass, in source order) and element-level `T.atomic_add/max/min`, which lowers to the tile atomic primitive when the nest covers the whole destination buffer. An element-level `if` becomes a select-valued store (K90). A two-destination if/else and a partial atomic destination are still rejected. |
| K23 | Lowering | DDR-to-DDR `xta.copy` is rejected; copies must pass through SPM. | |
| K24 | Lowering | A global fill larger than the 64 KiB SPM scratch window is rejected. | |
| K25 | Allocation | SPM reuse is liveness-based (T5): scratch (elementwise shadows, reduce/cumsum/atomic, GEMM channel-norm/transpose) reuses one arena per xta op, and shared `xta.alloc` buffers are placed by first-use/last-use intervals with a free list. Capacity is 3 MiB minus two 0x10000 windows and the 64 KiB fill scratch. | Aliased async ranges are ordered by the `gap-alias-sync` rule in `InsertBarrier`; cross-engine SPM hazards rely on NCC. The allocator is still first-fit (no size splitting/compaction). |
| K27 | Runtime | The kernel ABI is one `void *args` buffer of 8-byte slots; only memrefs and scalar values are passed. | |
| K28 | Runtime | Core scalar SPM stores are not coherent with the CT/DMA queues and no cache-clean symbol is exported, so a scalar fallback cannot be used. | This is why integer division and exact modes are blocked. |
| K29 | Runtime | An in-process MLIR crash can still terminate the Python interpreter. `TILELANG_TSM_ISOLATE=1` runs the emitter in a subprocess (`tilelang/tsingmicro/emit/worker.py`, serialized with `tvm.ir.save_json`) and raises `EmitError` with the worker's stderr; the default remains in-process to keep JIT latency low, and `TILELANG_TSM_EMIT_TIMEOUT` (default 120 s) bounds the worker. | Enable isolation for CI or crash triage. |
| K30 | Diagnostics | Enum attributes print as integers (`memory_space = 1 : i32`, `op = 0 : i32`), which makes dumped IR harder to read. | |
| K31 | Packaging | Wheel packaging is verified only for the Linux `cp39-abi3` build. | |
| K32 | Tests | Device tests skip unless `TXDA_VISIBLE_DEVICES` is set and a usable TX81 device exists. | |
| K33 | Cache | LLVM and Xuantie tools are identified by size/mtime rather than content, so the key is intended for a local cache, not a shared cross-machine cache. | Hashing `mlir-opt` (~286 MB) per process is too expensive. |
| K34 | Cache | The toolchain stamp is computed once per process (`functools.cache`); rebuilding `tsm-opt`/the CRT requires a new process to produce the new key. | Matches the existing TileLang lib-stamp behavior. |
| K35 | Cache | Superseded cache entries are never evicted or garbage-collected. | |
| K36 | Cache | The first cache hit in a process still pays Kuiper/device initialization (~1.3 s); small-kernel savings are therefore modest. | |
| K37 | Cache | The post-`--tx81-to-llvm` module is intentionally not cached. | Use `--mlir-print-ir-after-all` or `compile_kernel(..., workdir=...)`. |
| K38 | Cache | `host_kernel.mlir` is a one-line placeholder, not generated host code. | Required by the shared cache contract. |
| K40 | Typing | `tx81.*` format attributes are `I32Attr` while the CRT parameters are `uint16_t`; the ABI works but the typing is loose. | |
| K41 | Build time | Caching the pure `tx81` layer requires two `tsm-opt` invocations, adding about 20 ms per cache miss. | |
| K42 | Tests | f16/bf16 `sqrt`/`rsqrt` are covered by lowering tests but not by device tests (only f32 sqrt/rsqrt and f16 abs run on device). | |
| K43 | Debugging | `compile_kernel` deletes its temporary stage files unless `workdir=` is passed, so `--mlir-print-ir-after-all` needs a manual `tsm-opt` invocation. | |
| K44 | Fused expr | Only the arithmetic ops in `_ELEMENTWISE_OPS`, the comparison nodes, and the unary ops are recognized; `tir.Select` / `tir.if_then_else` and other expressions are still rejected. | 2026-11-23: `EQ/NE/LT/LE/GT/GE` are accepted and lowered to `tx81.eqvv..gevv` (CRT `__EqualVV`..`__GreaterEqualVV`), producing a numeric f32 1.0/0.0 mask. The device probe (`dev_dbg/tileops_tsm/probe_compare_semantics.py`) matches torch on all of ±inf/NaN/±0.0 for f16/bf16/f32. `where`/`masked_fill` compose the mask arithmetically instead of using a select node; see `tsm_mlir_tx81_if_select.md`. |
| K46 | Reduce | `clear=False` accumulation is rejected. | The reduce engine overwrites its destination. |
| K47 | Reduce | The frontend reduce macro copies shared -> fragment -> shared because CUDA reduces on fragments. Fragments are SPM here, so the copies were pure SPM traffic. The emitter now drops them when the fragment is used only by one copy and the reduce, and reduces the outer shared buffers directly. Fragments with other uses keep the copies. | Fixed; the compaction gather-scatter and its barrier behavior are unchanged. |
| K48 | Reduce | An innermost-axis reduce reserves 16 bytes per leading output and compacts the padded result with `tx81.gatherscatter`. | Matches the reference engine's output layout. |
| K81 | Reduce | The innermost reduce path also reads the reduced extent as the channel: extents below 64 that are not a tier (1, 2, 3, 5, 6, 7, 9-12, 15, 17, 20, 24, 28, 31, 33, 40, 48, 63) were read with a rounded stride and silently returned wrong values. | Fixed with the same pad/crop mechanism: a non-tier innermost extent is padded to the next tier (neutral fill) before the reduce. Device: `test_reduce_innermost_unaligned_device` (cols 1/2/3/5/6/7/12/20, f32/f16/bf16). |
| K75 | Atomic | Tile-region atomics expose add/min/max/mul only. Bitwise `and`/`or`/`xor`, the element form, and `return_prev`/CAS remain unsupported. | A device probe showed the logic unit's VV operations behave boolean-like in this read-modify-write sequence (every nonzero lane became 1), so bitwise atomics are rejected instead of silently wrong. Element form and `return_prev` need a scalar atomic or the coherent scalar path (K28). Kept separate from K53. |
| K76 | Unary | TVM legalizes `tirx.sigmoid` to `1 / (1 + exp(-x))` before the backend pipeline. An earlier probe reported the hardware sigmoid as returning `exp(x)`; that was wrong: the composition was lowered with the scalar-left-operand bug (K80) into `1 + exp(x)`. A raw `__Sigmoid` probe matches `torch.sigmoid` to 6e-8. | The emitter folds the legalized arithmetic pattern (including the f16/bf16 cast-wrapped form) back to the single `tx81.sigmoid`/`__Sigmoid` instruction, so `T.sigmoid` costs one CT op rather than four. Device: `test_elementwise_math_unary[sigmoid-*]`; lowering: `test_lower_sigmoid_uses_hardware_op`, `test_lower_legalized_sigmoid_folds_to_hardware`, `test_lower_keeps_non_sigmoid_reciprocal_expression`. |
| K80 | Emitter | The vector-scalar instructions take the buffer on the left, but `_combine_elementwise_operands` silently put the buffer first for a scalar left operand: `0 - x` lowered to `x - 0` and `1 - x` to `x / 1`. The wrong values were silent (sigmoid returned `1 + exp(x)`). | `_emit_binary` rewrites a scalar left operand of a non-commutative op with `neg`/`recip` (`c - x` -> `-x + c`, `c / x` -> `recip(x) * c`). Device: `test_elementwise_scalar_left`; lowering: `test_lower_scalar_left_operand`, `test_lower_unary_neg_recip`. |
| K77 | Reduce | The engine's C-direction reduce is exact only for a single 64-wide channel block; with `reduced > 64` and `leading > 1` the single `shape = [1, 1, leading, reduced]` call read the wrong stride and silently returned wrong values (for example a `[4, 128]` row sum). | The innermost reduce now issues one call per leading row (`shape = [1, 1, 1, reduced]`, the vendor softmax pattern) and keeps the existing 4-element slot + gather-scatter compaction. Device: `test_reduce_wide_innermost_device` (128/256/1024), `test_softmax_device`, `test_rmsnorm_device`; lowering: `test_lower_wide_innermost_reduce`. |
| K78 | Sync | The outer-broadcast elementwise lowering reads the scalar buffer from the RISC-V CPU (`llvm.load`). The CPU data cache is not coherent with engine writes: a line read earlier (for example `row_max`) stayed stale after the allocator reused the same SPM address for `row_sum`, so softmax divided by the stale row maximum. | The lowering now emits `tx81.spm_invalidate` before the scalar loads; it lowers to `__SpmInvalidate`, which calls `csi_dcache_invalid_range` on the raw SPM address (the alias the loads use). InsertBarrier classifies the op as a CPU access with its explicit range and drains the engines before it. Device: `test_softmax_device`, `test_lower_outer_broadcast_invalidates_cpu_cache`. |
| K79 | Elementwise | The CT f32 divider keeps about 10 mantissa bits: a device probe of `a / b` over random f32 values shows up to 1e-3 relative error. | Divisions are not IEEE-exact (`divvv`/`divvs`); `recip` is likewise approximate. Softmax f32 tests use a 2e-3 tolerance. The vendor softmax uses `1/sum` then a multiply, so it inherits the same precision. |
| K52 | Scan | Cumsum runs the CRT software path and reserves exclusive/total/scratch SPM windows (scratch = 2 *outer* last_dim elements). | Correctness-first; a hardware scan primitive may exist later. |
| K54 | Atomic | Each atomic region is fully serialized: RDMA the destination to SPM, update, WDMA back under the cross-tile barrier. | Correctness-first; no direct DDR atomic instruction. |
| K55 | Launch | Grid extents come from static `T.Kernel` block bindings; dynamic grids are not supported. | A symbolic axis now stays an expression (e.g. `ceildiv(m, 64)`) and the `txda` adapter folds it from the call tensors at launch (Phase 2). A variable no buffer shape names is rejected at compile time instead of collapsing to one block. |
| K57 | GEMM | GEMM accepts f16/bf16/f32 with an f32 accumulator (f32 runs in the engine's TF32 mode, `srcFmt=6`), or int8 with an int32 accumulator. T4-B adds the 128-wide int8 channel norm (K up to 1024), materializes transposed A / row-major `[K, N]` B into the native layout, supports an int32-to-f32 dequant epilogue with a per-column scale and bias, requantizes to int8 (`tx81.fp32_int8`, truncation), and narrows an f32 epilogue result to f16/bf16 (`tx81.fp32_fp16`/`tx81.fp32_bf16`, RNE). | The int8 `trans_src_b=true`/`trans_src_a=true` engine paths are broken (Triton reproduces it); the compiler bypasses them with a 1-byte-block gather-scatter, which is correct but slower (performance backlog). f32/TF32 keeps only a 10-bit mantissa. |
| K58 | GEMM | M, N, K, and every channel extent may be any static value in `[4, 16384]` (T4-E; the NE instruction limit). Each operand whose own channel extent is not an alignment tier is re-laid through `__ChannelNorm` (T4.4b), independently of the transpose flags, into whole blocks plus a padded remainder block (`c0_align != 0`, T4.4c). | Extents above 16384 are rejected. The per-tile SPM capacity check is the practical gate and reports the requested bytes and GEMM dimensions. |
| K59 | GEMM | The engine's fused epilogue parameters (`enBias`, `enNegScale`, `enPosScale`, `reluMode`) are not usable. Device probes show `enBias = 1` on an f16 GEMM leaves the output equal to `A·B` (the bias is ignored for f16/f32), and enabling relu together with bias wedges the kernel (`AP Kernel Run Timeout`). The int8 fused bias/scale only exists inside the quantized path (CRT `SetQuant` is still a TODO) and uses integer scale/bias, so it cannot express the f32 per-column dequant/requant epilogue. Bias, scale, and relu therefore stay as tile elementwise passes after `T.gemm`. | Do not set `en_bias`/`en_neg_scale`/`en_pos_scale`/`relu` on `tx81.gemm`. Probes: `dev_dbg/gemm/probe_gemm_fused_epilogue.py`. Correctness is covered by `test_gemm_epilogue_device`, the int8 dequant/requant tests, and `test_gemm_narrow_requant_epilogue_device`. |
| K61 | GEMM | GEMM operands must be whole SPM buffers; partial regions and DDR operands are rejected. | The emitter requires whole-buffer regions and `xta-to-tx81` requires SPM. |
| K62 | GEMM | Transposes move the channel axis: A uses K (M when transposed), B uses N (K when transposed), and C keeps N. An operand whose channel extent matches an alignment tier (4/8/16/32/64, or 128 for int8) is consumed directly; every other extent up to 16384 is re-laid through channel norm, including non-multiples of the base with a padded remainder block (T4.4c/T4-E). M is a non-channel axis and may be `[4, 16384]` regardless of transpose. | The engine has no stride register; the innermost stored axis is the channel. T4.4b removes the transpose rejection, T4.4c removes the multiple-of-64 requirement, and T4-E removes the 1024/256 bounds and int8's whole-128-block K restriction. Verified on device for every required combination. |
| K64 | Sync | `__GatherScatterAsync` (the async entry; it only omits the `RcsWaitfinish()` that `__GatherScatter` performs) can overlap a following CRT call and hang the chip in some cases; the root cause is unknown. The synchronous `__GatherScatter` is stable. Reproduced on the Triton path, where only the synchronous form (or an explicit barrier after every call) passes. | The barrier pass treats the async gather family as gap ops: `__GatherScatterAsync` (option), `__Memcpy` (always, it is the same async GatherScatter command), and `__ChannelNorm`/`__DechannelNorm` (always). The synchronous `__GatherScatter` needs no extra barrier. |
| K65 | Sync | `__Memset` (DataMove Memset, plus `XorVV` for non-zero values) and `__CumsumPad`'s internal sequence of async `__Memcpy`/`__AddVV` and sync `__GatherScatter` rely on NCC ordering; whether they share the async gather-scatter defect is unknown. | Not treated as gaps: the cumsum path does not leave an outstanding async gather, and the memset command is not a gather-scatter. Device tests pass at current sizes; large-scale behavior is unverified (see the barrier design doc §6). |
| K66 | Sync | The outer-broadcast elementwise lowering reads SPM from the RISC-V CPU (`llvm.load`), which bypasses the NCC queues. The pass inserts a `cpu-sync` barrier only when the read range overlaps a pending engine write; whether CPU and CT/NE may safely run concurrently on *different* SPM addresses is not documented. | Address-disjoint concurrency passed a 5/5 device probe (`dev_dbg/barrier/probe_cpu_disjoint.py`); larger stress runs are still open (design doc §6 item 9). CPU stores to SPM do not exist in the backend; K28 covers their incoherence if introduced. |
| K67 | GEMM int8 | The engine/CRT int8 path with `trans_src_b = true` (B stored row-major `[K, N]`) produces wrong results, and `trans_src_a = true` fails as well. The native layouts (A `[M, K]`, B `[N, K]`, `trans_src_b = false`) are exact. Triton emits the same `tx.gemm` (`src_fmt=0`, `dst_fmt=4`, `trans_src_b=true`) and fails identically, while f16 row-major B passes in both compilers, so this is not a TileLang lowering gap. | T4-B bypasses the broken engine path: transposed A and row-major B are materialized into the native blocked layout with a 1-byte gather-scatter (slower). The engine path itself stays broken until the vendor fixes the `SetQuant` configuration. |
| K68 | GEMM int8 | The DataMove `__Transpose` transform (CRT `__Transpose`) has undocumented 4-D shape semantics. Using it as an `[n, h, w, c]` h/w swap produced a 4-element-grouped layout for int8 and NaN for f32 on device 24, so the assumption is wrong. | The int8 native-layout materialization stays on the 1-byte gather-scatter. A vendor-documented transform shape (or the engine int8 transpose fix) is required for the fast path; the attempted op/lowering was removed. |
| K70 | Allocations | Non-parameter `xta.alloc` buffers in the global space would be assigned the DDR placeholder base `0x1000000`, which is not a real host/workspace pointer. | The emitter now rejects them with an actionable error: pass the buffer as a kernel parameter or allocate it in shared memory. A workspace allocator is required before this can be lifted (H2 in the audit). |
| K69 | DMA layout | `RcsDataMove::Nchw2nhwc` only consumes a row-major `[K, W]` source when `W` is an alignment tier at most `c_width` (4/8/16/32/64, int8 also 128); otherwise the hardware expects a W-blocked, padded source, and the CRT `shape2size` end markers ignore that padding. Composed stress shows this transform and any CGRA data-move op (`gatherscatter`/`memcpy`) cannot coexist in one kernel: either order, with or without a barrier, fails; `nchw2nhwc`+`nchw2nhwc`, CGRA-only, and `nchw2nhwc`+RDMA/WDMA are clean. The staged copy used the synchronous `__GatherScatter` entry, so this is not the async-entry issue. | The integrated GEMM pipeline and the composed stage b both end in `AP Kernel Run Timeout`. Scope is limited to this opcode: the `TensorNom` control crashed even without CGRA, so general TDMA behavior is unknown. The compiler keeps the gather-scatter path; `tx81.nchw2nhwc` stays as an experimental op for the vendor follow-up. See `tsm_mlir_tx81_dma.md` §3.5. |

### Resolved

| ID | Area | Bug or limitation | Resolution |
| --- | --- | --- | --- |
| K71 | Coverage | Middle-axis and contiguous multi-axis elementwise broadcasts are expanded by K14, but a non-contiguous axis set (for example `b[i, k]` over `[i, j, k]`) could not be expressed with the prefix/suffix primitives. | Fixed: `xta.elementwise` has an `Axes` broadcast kind carrying the operand's output-axis map; the lowering splits the output at gap axes and emits contiguous VV/VS runs (no full-shape temporary). One non-contiguous operand per op; a scalar or inner/outer side is materialized full first. Device: `test_elementwise_noncontiguous_broadcast` (rank 3/4, trailing gap, scalar, i32, f32/f16/bf16); lowering: `test_emit_noncontiguous_broadcast`, `test_lower_noncontiguous_broadcast`, `test_lower_noncontiguous_trailing_gap`, `test_lower_noncontiguous_scalar`. A unary over a non-contiguous operand and two non-contiguous operands are rejected. |
| K26 | Runtime | The `txda` adapter originally refused `out_idx` ("does not allocate output tensors"), so an eager `T.empty()` output had to be passed in explicitly. | Fixed: the adapter allocates each output parameter at call time (`torch.empty` with the parameter's shape/dtype on the input's device), returns a single tensor or a list, keeps parameter order when an output precedes an input, and validates the input count. `out=` reuses a caller-provided buffer and checks its shape and dtype. Symbolic output shapes are rejected with an explicit message because the emitter requires static shapes. Device tests: `test_jit_allocates_returned_output`, `test_jit_out_reuses_a_caller_buffer`, `test_jit_out_validates_shape_and_dtype`, `test_jit_allocates_output_before_inputs`, `test_jit_allocates_multiple_outputs`, `test_jit_checks_the_input_count`. |
| K74 | Scan | Cumsum originally supported only the innermost axis. | Fixed: `__CumsumPad` treats a non-innermost axis as `[outer, extent, inner]` and runs a strided Hillis-Steele pass over two scratch ping-pong blocks; `xta-spm-allocate` reserves `2 * count` scratch elements and `count / extent` totals. Device: `test_cumsum_axis_device` (rank 2/3, axis 0/1, reverse, f32/f16/bf16); lowering: `test_lower_cumsum_outer_axis`. |
| K73 | Reduce | A multi-axis reduce whose axes admit no order with a tier-sized trailing extent at every step was rejected (for example axes `(0, 2)` on `[2, 3, 4]`: reducing axis 2 first leaves a trailing extent of 3, and reducing axis 0 first leaves 12). | Fixed: `xta.pad` changes the innermost lane width of a buffer (fill + strided copy, or crop). The emitter pads a non-tier trailing extent to the next channel tier before the step and crops it afterwards, so any order is now expressible. Device: `test_reduce_unaligned_multi_axis_device` (global-pool `[2,7,7,3]`, sum/max/min, f32/f16/bf16) and the `sum_axes02`/`sum_first_unaligned` cases in `test_reduce_device`; lowering: `test_emit_pads_unaligned_trailing_extent`. Non-tier trailing products above 64 remain rejected. |
| K50 | Reduce | `tx81.reduce_mul` lowers to the CRT software `__ReduceMul`, whose output is compact (one element per leading position), but the generic innermost-axis path used to reduce into a 16-byte-stride scratch and then compact with a `gatherscatter`. For `leading > 1` that read the compact result at 16-byte offsets and returned wrong values. | Fixed: the `mul` kind reduces straight into the destination and no longer reserves `reduce_scratch`; the device regression is `test_reduce_mul_device`. |
| K85 | GEMM | A tiled K-loop GEMM primed and dechannel-normalized its C scratch on every step, paying one `__ChannelNorm`, one `__DechannelNorm` and two barriers per iteration. | `xta.gemm` has optional `c_prime` / `c_drain`: the emitter marks the first and last step of a one-GEMM accumulation chain, the lowering primes only on `c_prime` and dechannels only on `c_drain`, and the allocator keeps the chained accumulator in a reserved SPM region no other op can reuse. 2048-cubed +15.1%, 4096-cubed +10.7%; default on (`TSM_BLOCKED_ACCUM=0` opts out). Device: `test_k_loop_accumulator_device`; lowering: `test_lower_k_loop_accumulator_dechannels_once`, `test_lower_k_loop_accumulator_opt_out`; emit: `test_emit_k_loop_accumulator_chain`. Design doc: `tsm_mlir_tx81_gemm_layout_native.md` §4ter. |
| K82 | Elementwise | Combining two broadcast operands (for example `a[i] + b[j]` over `[i, j]`, or `a[i] * 2.0 + b[j]` after K16) had no single `xta.elementwise` form, so the emitter expanded one side with `fill(0)` + a broadcast add into two full-shape temporaries. | The expansion now targets the output buffer (guarded by a store-level read check) and prefers the inner side: 5/1/2 -> 3/1/2 allocs/fill/elementwise for `a[i] + b[j]` over 16x8 f32 and i32, 6/1/3 -> 4/1/3 for `a[i]*2.0 + b[j]`, 7/2/3 -> 4/2/3 for the general/axes combinations. The same change fixed a silent operand reversal: `b[j] - a[i,j]`, `b[j] / a[i,j]` and `a[i,k] - b[i,j,k]` used to lower as `a - b`. Device: the full TX81 suite on device 25 is 563 passed, 0 failed, 0 skipped, including 12 dual-broadcast cases, the operand-order case, the in-place case, GEMM 186 and atomics 14; the elementwise file alone is 90 passed and softmax/RMSNorm 12 passed. Host: lowering tests and 13 second-backend tests (two execute the emitted module with `mlir-runner`), 210 passed total. Remaining: the three-pass floor needs a broadcast-copy or two-broadcast dialect form. Tracking doc: `tsm_mlir_tx81_dual_broadcast.md` §10. |
| K01 | Emitter | `T.sqrt`/`T.rsqrt` reach the backend as `call_pure_extern("sqrtf")` and `1 / sqrt(x)` after the standard lowering, which the emitter rejected. | T2.3a matches the TIRX intrinsic, the pure-extern call, and the reciprocal form (`5ea5d2a0`). |
| K02 | Cache | `TxdaKernelCache` bypassed the shared cache and recompiled every request, so no disk entry was ever written. | T1.11 routes `txda` through `KernelCache` (`ba495cf3`). |
| K03 | Cache | The key did not track the emitter, `tsm-opt`, or the CRT, so rebuilding them could produce stale cache hits. | The TX81 toolchain stamp hashes the Python sources and toolchain artifacts (`ba495cf3`). |
| K04 | Cache | `tsm-opt.mlir` mixed the pure `tx81` layer and the CRT-call layer, making the stage ambiguous. | Split `tsm-opt` at `--tx81-to-llvm`; cache `tx81.mlir` and drop the temporary post-pass module (`ba495cf3`). |
| K05 | Elementwise | Only one binary operation per store was supported; unary math was rejected. | T2.3a adds `xta.unary` for abs/sqrt/rsqrt (`5ea5d2a0`). |
| K06 | Elementwise | Only a single operation per `T.Parallel` store was supported. | T2.3b fuses expression trees through SPM temporaries (`87bf3edc`). |
| K15 | Fused expr | Each expression-tree node allocated a full-shape SPM temporary, so a chain of N nodes needed N temporaries. | A node's value is consumed exactly once by its parent, so the emitter reuses that temporary in place for the next node. `((a*2+b)*3-a)` uses one temporary instead of three. Device: `test_elementwise_fused_chain_device`, `test_elementwise_inplace_unary_device`, `test_elementwise_inplace_integer_device`; lowering: `test_emit_reuses_fused_temporaries`. |
| K16 | Fused expr | A subexpression with only broadcast operands (for example `a[i] * 2` over `[i, j]`) was materialized with a zero fill plus a broadcast add. | A scalar applied to a broadcast operand, and a unary over a broadcast operand, evaluate on the small operand shape and stay a broadcast for the parent. Combining two broadcast operands still materializes one side; that leftover is tracked as K82. Device: `test_elementwise_scalar_broadcast_chain_device`; lowering: `test_emit_scales_broadcast_operand_in_place`. |
| K07 | Build | `tsm-opt` could be missing or stale outside the main build. | The build script owns `tsm-opt` and the CRT; the runner auto-builds it (see "Build and test robustness"). |
| K13 | Coverage | Rank 4-5 broadcast and non-divisible tail sizes were untested. | Added rank-4/5 inner/outer and 3x5 / 7-element emitter and device tests; the rank-generic lowering needed no code change (`test_elementwise_rank4_5_and_tail`). |
| K14 | Elementwise | Only full + inner (suffix) or full + outer (prefix) broadcasts were supported; middle-axis and multi-axis operands were rejected. | The emitter now materializes a middle-axis or contiguous multi-axis operand with one inner broadcast (prepend the leading axes) and one outer broadcast (append the trailing axes), then combines it full-shape. Lowering: `test_lower_middle_broadcast` (1-D middle and 2-D middle axes). Device: `test_elementwise_rank3_broadcast` (`middle_rank3_kernel`), `test_elementwise_rank4_5_and_tail` (`middle_rank4_2d_kernel`), and `test_elementwise_rank3_integer_broadcast` (`middle_rank3_i32_kernel`). Non-contiguous axis sets use the explicit `axes` broadcast (K71). |
| K45 | Reduce | Reduce was f32-only. | The verifier accepts f16/bf16 (the CRT reduce path is format-generic and accumulates in the element dtype). The innermost scratch slot was hard-coded to 16 bytes, but the engine writes one 4-element slot: 16 bytes for f32 and 8 bytes for f16/bf16, so every other narrow-dtype output was zero. Fixed to `4 * elementBytes` in `xta-spm-allocate` and `xta-to-tx81`. Device: `test_reduce_narrow_dtype_device`; lowering: `test_lower_narrow_reduce`. |
| K49 | Reduce | Only single-axis reductions were recognized; multi-axis reductions were rejected. | `tilelang.tsingmicro.language.reduce_sum/max/min` and `reduce` accept `dim` as a list or tuple; the shared `tilelang.language` frontend is unchanged. The emitter expands the axis set into a chain of single-axis `xta.reduce` steps, choosing an order that satisfies the trailing-extent rule (K72) and reusing SPM temporaries. Keepdim outputs are accepted. Device: `test_reduce_device[...sum_axes12, sum_axes12_keepdim, sum_axes01]`; lowering: `test_emit_multi_axis_reduce_chains`, `test_lower_multi_axis_reduce`. Orders that cannot satisfy the rule remain K73. |
| K51 | Scan | Cumsum was f32-only, innermost-axis only, and `reverse=True` was rejected. | The verifier accepts f16/bf16 (the CRT scan path is byte/format generic and accumulates in the element dtype), and `reverse=True` is implemented as a mirrored Hillis-Steele suffix scan in `__CumsumPad` for both the per-row and batched paths, plumbed through `xta.cumsum`/`tx81.cumsum`/`__CumsumPad`. Device: `test_cumsum_narrow_dtype_device`, `test_cumsum_reverse_device`, `test_cumsum_1d_reverse_device`; lowering: `test_lower_narrow_cumsum`, `test_lower_cumsum_reverse`. The non-innermost axis remains K74. |
| K53 | Atomic | Tile-region atomics supported f32 add/min/max only. | f16/bf16/f32 add/min/max/mul are supported over a global whole-region destination; `atomic_mul` reuses the RDMA/CT/WDMA sequence with `mulvv`. `tilelang.tsingmicro.language.atomic_mul` has no cross-backend TileOperator node, so its tile-op handle is registered lazily from Python (`ir.RegisterOp`) rather than in a shared C++ implementation. Device: `test_atomic_mul_device` (1 and 16 tiles). Bitwise kinds and `return_prev`/CAS remain K75. |
| K89 | Reduce | The CRT `op_reduce_mul_impl` reduced only the first 64-lane block when the channel extent exceeded the alignment tier: its multi-block fold was guarded by `cx_align > c`, which is always false because `cx_align = c`. A `reduce_mul` over 128/256/512/1024/2048/4096 therefore returned the product of the first 64 elements, and it also made a width above 64 pass the tier checks without being reduced. | Fixed the guard to `cx_align > align_val`; whole blocks now fold into block 0 before the 64-lane tree. Device-probed at widths 8, 64, 128, 256, 512, 1024, 2048 and 4096 (`test_reduce_mul_wide_device`), and TileOPs `ProdFwdOp` on 2048x4096 in f16/bf16. |
| K90 | Emitter | A statement-level `if` was rejected (`T1 emitter does not support TIRX node IfThenElse`), which blocked causal/boundary masks, conditional stages, and `T.Persistent`. | A condition over unrolled loop constants is folded at emit time; anything else becomes an `scf.if` guarded by an integer comparison of known scalars (`compare_int`/`bool_and`/`bool_or`/`bool_not`). The barrier pass recurses into both branches: it drains pending work before the branch and leaves one barrier at a branch terminator when work is still pending at the join. Device tests cover a guarded copy, if/else, static folding, a `ceildiv` condition, and an `if` inside a run-time loop. Element-level conditions inside `T.Parallel` are still rejected (K22). An element-level condition inside `T.Parallel` becomes one select-valued store (false lanes keep their previous value); a condition on the loop index materializes a fill+cumsum ramp tile. Device tests cover 1-D, outer-axis, middle-axis and data predicates. Two destinations in one element-level if/else still need multi-store (K22). Dynamic buffer extents are also available to loop bounds and conditions as trailing scalar parameters (Phase 4b). |
| K91 | Emitter | A partial tail tile, a varlen segment boundary, and a run-time extent could not be used as a copy count, loop bound, or address. | `xta.copy_1d` moves `count` contiguous elements with an SSA i32 count (`tx81.rdma1d/wdma1d/memcpy`), so `TX.copy_1d(min(tile, remaining))` handles any tail; `xta.load_scalar` reads one integer element on the CPU as i64 (SPM sources invalidate first, K28) and may bound a loop or shift an address. Dynamic buffer extents are bound as trailing scalar parameters. Device tests cover n=1/64/100/192 tails, varlen segments 0/1/3/4 with an empty segment, and a scalar-load-bounded loop. A non-constant DMA count makes the barrier pass treat the transfer as a gap; strided partial tails remain unsupported. |
| K92 | SPM allocator | Liveness was computed over the flat op order, so a buffer used inside a run-time loop could share its SPM range with another buffer across the back edge. In attention this overwrote the first 32 entries of the per-row mask state, silently dropping a whole KV block from the softmax. | The allocator now treats every buffer referenced inside an `xta.loop` (and `scf.for`) region as live for the whole loop, so no reuse happens across the back edge. Confirmed with a controlled-score attention probe (key j has score j): the LSE matches the analytic value row by row, and multi-query-block GQA is served. |
| K72 | Reduce | The non-innermost reduce engine treats the trailing axes as its channel dimension and rounds that extent up to the next 4/8/16/32/64 tier. Every other trailing extent (3, 5, 6, 7, 12, 20, 24, 96, 128, 256, ...) silently read the wrong stride and returned wrong values; this also affected single-axis reduces, not just multi-axis chains. | A non-tier trailing extent up to 64 is now padded to the next tier before the reduce and cropped afterwards (K73); the `xta.reduce` verifier keeps the tier rule for the emitted (already padded) IR. `reduce_mul` is exempt: its CRT software loop is stride-generic (device-probed for 3/5/7/12/20/24/96). A trailing product above 64 that is not a tier is still rejected (`test_reduce_rejects_unpaddable_trailing_extent`). |
| K39 | Toolchain | Default toolchain paths were hardcoded to the local development layout. | `compile.py` now requires `LLVM_SYSPATH`/`TX8_DEPS_ROOT` and discovers the Xuantie SDK below `TX8_DEPS_ROOT`; the test runner sources `tsm_env_setup.sh` (see `tsm_mlir_tx81_dependencies.md`). The cache key also stamps the Xuantie SDK and GCC. |
| K56 | GEMM | `transpose_A` and `transpose_B` were rejected in GEMM v1. | T4.2 accepts all four combinations, validates the transposed stored shapes, and device-verifies them against a CPU reference. |
| K60 | GEMM | Accumulation (`clear_accum=False`) was rejected; only the overwrite path was supported. | T4.3a removes the rejection, maps `accumulate = !clear_accum` to `enPsum` with `psum = dst`, and device-verifies sequential and pre-initialized accumulation (`test_gemm_accumulate_device`, `test_gemm_preinit_accumulate_device`). |
| K63 | GEMM | SPM allocations were only 64-byte aligned, but the NE reads and writes 2048-bit (256-byte) bank words: 4³ and any kernel with a small buffer before A/C or before the channel-norm scratch silently computed wrong results. | T4.5 aligns every SPM allocation and every GEMM scratch to 256 bytes and rejects misaligned GEMM operands in `xta-spm-allocate`. Device-verified 4³/8³/16³/64³, bias-before-C, and shifted A/B/C scratch; lowering tests pin the alignment (`test_emit_gemm_allocs_are_bank_aligned`, `test_lower_gemm_rejects_misaligned_operand`). |

## Next Steps

The live checklist is in [Next Stage Task Board](#next-stage-task-board).

1. K82 is complete and device-verified (full suite 563 passed on device 25);
   see [`tsm_mlir_tx81_dual_broadcast.md`](tsm_mlir_tx81_dual_broadcast.md)
   §10.
2. The dual-broadcast pass-count floor is **measured and deferred**: at
   64x256 and 128x1024 f32 the dual form is 1.17-1.20x a single-pass
   full-plus-broadcast store-only kernel, so a dialect extension would recover
   at most about a fifth of a store-only kernel. Keep the current form until a
   real kernel profile shows the memset or expansion at the top of the
   per-op breakdown (`bench_dual_broadcast.py`, dual-broadcast doc §11).
3. T4 GEMM is functionally complete. The engine fused epilogue is unusable
   (K59: do not enable); remaining performance work is the int8 transpose
   fast path (vendor-dependent).
4. T2.3b precision modes 1/2 (exact integer path) remains open and is blocked
   by the coherent scalar path (`K28`).
5. **The live backlog is now
   [`tsm_mlir_tx81_backlog.md`](tsm_mlir_tx81_backlog.md)** (2026-11-17): the
   K table below stays the per-issue register, the backlog orders the work by
   what can actually be done now. K87 M-grouping was wired into
   `select_gemm_config` + `build_gemm_kernel` on the same day; the open items
   are the hardware-semantics questions (K64/K65/K66/K69), the frontend gaps
   (`if` branches, one store per `T.Parallel`, dynamic shapes) and the
   prepack/SDK packaging follow-ups.
