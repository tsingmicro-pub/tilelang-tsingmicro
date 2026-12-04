# Minimal TX81 MLIR Layer

This directory contains the TX81 instruction operations that T1 executes, the
Python execution adapter (`compile.py`, `runtime.py`), the generic `emit/`
Python package (builder, loader, and TIRX-to-xta emitter), the vendored CRT
(`crt/`), and the TX81 backend registration (`backend.py`, `target.py`,
`pipeline.py`, `codegen.py`). Kernel builders (GEMM and blocked prepack) live in
`kernels/`. The `txda` JIT adapter lives at
`tilelang/jit/adapter/txda/`. `target="tx81"` maps to TVM's generic `ext_dev`
kind with the `tx81` key. When a TX81 device is available, the TX81 detector
runs first, so the target can also be omitted. It is not a copy of the full
TSM/FlagTree toolchain.

## Elementwise

`xta.elementwise` lowers to `tx81.addvv`/`addvs` and the corresponding
sub/mul/div/max/min variants for none/scalar/inner/outer broadcast. f16, bf16,
and f32 run directly. The CT engine has no integer vector arithmetic, so i8/i32
convert to f32, run the f32 vector operation, and convert back; this is the
high-performance (Triton precision mode 0) policy. Integer division is
rejected because the f32 path loses precision. Integer values above 2^24
cannot be represented exactly in f32, so low bits may be lost, and every node
of a fused integer expression rounds through f32 (K10/K12). A middle-axis or
contiguous multi-axis broadcast (for example `b[j]` over `[i, j, k]` or
`b[j, k]` over `[i, j, k, l]`) is expanded to the full shape with one inner
broadcast that prepends the leading axes and one outer broadcast that appends
the trailing axes. A non-contiguous axis set (for example `b[i, k]` over
`[i, j, k]`) is emitted as an explicit `axes` broadcast that records the
operand's output-axis map; the lowering splits the output at the gap axes and
emits contiguous VV/VS runs, so no full-shape temporary is needed (K71). One
non-contiguous operand per operation is supported; a scalar or another
broadcast operand on the other side is materialized to a full-shape buffer
first. A unary over a non-contiguous operand and two non-contiguous operands
are rejected with an actionable error.

`xta.unary` covers elementwise `abs`, `sqrt`, `rsqrt`, `neg`, and `recip`
(arith unit) plus `exp`, `exp2`, `log2`, `ln` (transcendental unit) and
`tanh`, `sigmoid` (activation unit) on full-shape f16, bf16, and f32 buffers.
It lowers to `tx81.absvv`/`sqrtvv`/`rsqrtvv`/`negvv`/`recipvv`/`exp`/`exp2`/
`log2`/`ln`/`tanh`/`sigmoid` and their CRT entries; vector unary operations
have no broadcast form. TVM legalizes `tirx.sigmoid` to
`1 / (1 + exp(-x))` before the backend pipeline, so the emitter folds that
exact pattern (including the f16/bf16 cast-wrapped form) back to the single
hardware sigmoid; `T.sigmoid` therefore costs one instruction (K76). `-x`
lowers to a scalar multiply by -1, and `1 / x` uses `recip`. A scalar left
operand of a
non-commutative operation is rewritten (`c - x` becomes `-x + c`, `c / x`
becomes `recip(x) * c`), because the vector-scalar instructions always take
the buffer on the left.

The CT f32 divider keeps about 10 mantissa bits (about 1e-3 relative error),
so divisions are not IEEE-exact (K79). f16 and bf16 operands run natively for
every unary above; an f32 expression fed by a narrow buffer widens the input
with one `fp16_fp32`/`bf16_fp32` conversion into an f32 shadow.

One `T.Parallel` store may also contain a fused expression, for example
`c[i] = a[i] * 2.0 + b[i]` or `c[i, j] = T.abs(a[i, j] + b[j])`. The emitter
walks the expression tree and emits one existing `xta.elementwise`/`xta.unary`
per node, so the op count is the number of tree nodes. Each node's value is
consumed exactly once by its parent, so its SPM temporary is reused in place
by the next node: a linear chain such as `((a*2+b)*3-a)` needs one full-shape
temporary instead of one per node (K15). A scalar applied to a broadcast
operand (such as `a[i] * 2` over `[i, j]`) is evaluated on the operand's own
(small) shape instead of materializing the full output shape first (K16), and a
unary over a broadcast operand is likewise evaluated on the small shape. Two
broadcast operands (such as `a[i] + b[j]` over `[i, j]`) expand one side with a
zero fill plus a broadcast add into the output buffer, so the expression needs
no full-shape temporary; a commutative operation expands the cheaper inner side
and a non-commutative one always expands the left operand, so `b[j] - a[i, j]`
keeps its operand order (K82). The expansion falls back to a temporary when the
store also reads the output buffer. Each integer node still round-trips through
f32, matching the mode-0 integer policy.

Broadcast and fused expressions are rank-generic: rank-3/4 inner, outer, and
middle-axis broadcasts (including a contiguous 2-axis middle operand) and
non-divisible element counts are covered by device tests.

## Reduce

`xta.reduce` lowers `T.reduce_sum/max/min` (and the backend kinds `avg`/`mul`)
over one or more axes of an f16, bf16, or f32 buffer. `T.reduce_*` on shared buffers is
recognized with its generated shared -> fragment -> shared wrapper: fragments
are SPM-backed, the copies become SPM memcpys, and the `tl.tileop.reduce` call
becomes `xta.reduce`.

`tilelang.tsingmicro.language.reduce_sum/max/min` (and `reduce`) accept a
multi-axis `dim=(i, j, ...)`; the emitter expands it into a chain of
single-axis reductions with SPM temporaries. The shared `tilelang.language`
frontend is not modified. Both the compact output and the
size-1 keepdim output forms are accepted.

A reduction over the innermost axis uses the engine's C dimension: it writes
one 16-byte-aligned slot per leading position into an SPM scratch window
reserved by `xta-spm-allocate`, then `tx81.gatherscatter` compacts those slots
into the real destination. A reduced extent wider than one 64-wide channel
block is issued once per leading row (`shape = [1, 1, 1, N]`), which is the
vendor pattern; the single wide call read the wrong stride and silently
returned wrong values (K77). Other axes reduce W directly and write the
compact destination. The engine reads the reduced (innermost) extent, or the
trailing axes of a non-innermost step, as its channel dimension, so it rounds
that extent up to its own 4/8/16/32/64 tiers. An extent that is not already a
tier is therefore padded to the next tier before the reduce (the extra lanes
hold the kind's neutral value: 0 for sum, +/-inf for max/min) and cropped back
afterwards (K73/K81). Above one 64-wide channel block the innermost path
reduces each leading row on its own (K77); a non-innermost trailing product
above 64 that is not a tier is still rejected because the engine layout there
is not characterized. `reduce_mul` runs a stride-generic CRT software loop and
is exempt; a channel extent wider than the 64-lane block folds whole blocks into
the first one before the 64-lane tree (K89). f16, bf16, and f32 are supported and accumulate in the element
dtype; the innermost scratch slot is 4 elements, so it is 16 bytes for f32 and
8 bytes for f16/bf16. Only `clear=True` is supported for now.

## GEMM

`xta.gemm` lowers `T.gemm(A_shared, B_shared, C_fragment, clear_accum=True)`
to one NE-engine GEMM. The v1 subset is deliberately narrow:

- f16 or bf16 inputs with an f32 accumulator/output (both run on device);
- all four `transpose_A`/`transpose_B` combinations (verified on device);
- static extents: M/N/K in `[4, 16384]`, any value (M is a non-channel axis,
  so it needs no alignment or relayout); channel extents are re-laid through
  channel norm into whole blocks plus a padded remainder block
  (`c0_align != 0`); the per-tile SPM capacity check is the practical gate;
- both `clear_accum=True` (overwrite) and `clear_accum=False` (accumulate into
  the existing C);
- a single thread block, with whole-buffer SPM operands only.

The emitter reads the confirmed `tl.tileop.gemm` slots (0/1/2 operands,
3/4 transpose, 5/6/7 M/N/K, 8 policy, 9 `clear_accum`, 10 mbarrier, 11/12 C
offsets) and emits `xta.gemm`. Stored shapes depend on the transpose flags:
A is `[K, M]` when transposed (else `[M, K]`), B is `[N, K]` when transposed
(else `[K, N]`), and C is always `[M, N]`. `xta-to-tx81` maps it to
`tx81.gemm` with `dims = [M, K, N]`, `enPsum = !clear_accum`, `enTransA ==
transpose_A`, `enTransB == !transpose_B`, `batch = 1`, and bias/scale/relu
disabled. `psum = dst`, so `clear_accum=False` makes the engine read the
previous C from `dst` and add the new product; the accumulator must already
hold a valid value (prime it with `clear_accum=True` or a copy). K tiling can
therefore issue one overwrite followed by accumulate steps.

`tx81-to-llvm` calls `__Gemm` with the full 19-argument CRT sequence.

int8 inputs use an int32 accumulator (`srcFmt = INT8`, `dstFmt = INT32`).
The engine's int8 transpose path is broken (see K67), so `xta-to-tx81` always
feeds it the native layouts: transposed A `[K, M]` and row-major `[K, N]` B
are materialized into the blocked `(K/128, W, 128)` layout with
`tx81.gatherscatter` (1-byte blocks; correctness-first, slower): one copy per
whole 128-wide block plus one for the padded remainder block when K is not a
multiple of 128. The GEMM runs with `en_trans_a = en_trans_b = 0`. The
hardware `__Transpose` DataMove
was tried as a fast path but its shape semantics are undocumented and the
results were wrong (K68), so it is not used.

The int32 accumulator can be dequantized in a tile elementwise pass, e.g.
`out[i, j] = acc[i, j] * scale[j] + bias[j]` into an f32 fragment. The
emitter accepts the int->f32 cast, `xta-spm-allocate` reserves f32 shadows for
integer inputs, and lowering emits `tx81.int32_fp32` before the f32 vector
ops. A root int8 cast in the store requantizes the f32 result through
`tx81.fp32_int8` (truncation, hardware saturation), e.g.
`out[i, j] = T.cast(T.max(acc[i, j] * scale[j] + bias[j], 0), "int8")`.
A root f16/bf16 cast requantizes an f32 result the same way: the expression is
computed in the f32 vector format into a reserved shadow and narrowed with
`tx81.fp32_fp16`/`tx81.fp32_bf16` (round-to-nearest-even). The int8 channel
alignment base is 128, so K is re-laid through the 128-wide channel norm,
including a padded remainder block when K is not a multiple of 128; the int32
C keeps the 64 base and uses the dechannel path when N is not an alignment
tier.

f32 inputs run in the engine's TF32 mode (`srcFmt = TF32`, `dstFmt = FP32`)
and keep the same 64-element channel base and transpose support as
f16/bf16; channel norm uses `bit_width = 32`. TF32 keeps a 10-bit mantissa,
so non-integer inputs are approximate (about 1e-2) while small integers are
exact.

The engine has no stride register, so the innermost stored axis of each
operand is its channel axis: A's is K (M when `transpose_A`), B's is N (K
when `transpose_B`), and C's is always N. A channel extent that exactly matches
an alignment tier (4/8/16/32/64) is consumed directly; its implicit blocked
layout then matches row-major, so no channel-normalization copy is needed.

Every other channel extent (up to 16384) is channel-normalized, independently
of the transpose flags. The engine layout is whole `base`-wide blocks
(`base` = 64, or 128 for int8) plus, when the extent is not a multiple of the
base, a padded remainder block whose width is the next alignment tier.
`xta-spm-allocate` reserves the aligned element count in SPM and `xta-to-tx81`
emits an internal `tx81.channel_norm` (CRT `__ChannelNorm`) before the GEMM,
which then reads the blocked scratch. The NHWC mapping is `n=1, h=1, w=W,
c=C`: A is `(M,K)` or `(K,M)` when transposed, B is `(K,N)` or `(N,K)` when
transposed. When N needs normalization the GEMM writes the blocked C scratch,
which is dechannel-normalized with `(M,N)` afterwards. `tx81-to-llvm` lowers
these to the eight-argument
`__ChannelNorm(__DechannelNorm)(src, dst, n, h, w, c, c0_align, bit_width)`
calls, where `c0_align` is the padded remainder width (0 when the extent is a
multiple of the base). int8 keeps whole 128-wide K blocks, but its C channel
N may have a remainder.

Every SPM pointer the NE reads or writes (A, B, C/psum) and every
channel-norm scratch must start on a 256-byte boundary: an SPM bank word is
2048 bit and a port transfers one such word per cycle. The emitter therefore
aligns every SPM allocation to at least 256 bytes and `xta-spm-allocate`
reserves the GEMM scratch at 256 bytes; a GEMM operand that is not
256-byte-aligned is rejected instead of silently computing on a misaligned
bank word. See
`docs/compiler_internals/tsm_mlir_tx81_gemm_constraints.md` section 3.1.

### Epilogue

bias, scale, and relu are expressed as a tile elementwise pass after
`T.gemm`, for example `c[i, j] = T.max(c[i, j] * scale + bias[j], 0)`. The
backend does not use the engine's fused bias/scale/relu parameters. The NCC's
SPM busy-bank tracking orders the asynchronous GEMM before the CT pass, so no
explicit `T.sync_threads()` is needed. This works on the direct path, on the
dechannel-normalized C when N > 64, and with every transpose combination.

## Atomic

`xta.atomic` lowers tile-region `T.atomic_add/min/max/mul` on a global (DDR)
destination. The lowering brackets the sequence with `__AtomicBarrierIn/Out`,
which provide mutual exclusion across the 16 TX81 tiles:

```
__AtomicBarrierIn
rdma1d   dst -> SPM scratch
barrier
addvv / maxvv / minvv / mulvv   scratch op= src
barrier
wdma1d   SPM scratch -> dst
barrier
__AtomicBarrierOut
```

f16, bf16, and f32 are supported for whole-region destinations with
add/min/max/mul. The element form `T.atomic_add(dst[i], value)` is rejected
for these kinds. `tilelang.tsingmicro.language.atomic_mul` is TX81-only: it has no
cross-backend TileOperator node, so its tile-op handle is registered lazily
from Python.
Bitwise and/or/xor remain unsupported: a device probe showed the logic unit's
VV operations behave boolean-like in this read-modify-write sequence (every
nonzero lane became 1), so exposing them would silently corrupt data (K75).
The `txda` adapter forwards the static `T.Kernel` grid extents, so multi-tile
kernels run with their real grid.

## Scan

`xta.cumsum` lowers `T.cumsum` over any axis. For the innermost axis the CRT
`__CumsumPad` path computes an exclusive scan plus per-row totals; for a
non-innermost axis it views the buffer as `[outer, extent, inner]` and scans
each lane with a strided Hillis-Steele pass over two SPM ping-pong blocks.
The lowering then adds the source back with `tx81.addvv` to produce the
inclusive result. The destination may alias the source. f16, bf16, and f32
are supported (the scan accumulates in the element dtype, so narrow dtypes
round at each step). `reverse=True` computes the suffix scan.

## CRT

The full build is incremental (Ninja) and reuses compiler results through
ccache when it is installed, so only changed files recompile.

The CRT sources are vendored at `tilelang/tsingmicro/crt` and built by the
CMake build through `cmake/Tx81Crt.cmake` (`add_subdirectory`), using the
Xuantie GCC. Kernel compilation only links the resulting `libvr.a`; it never
rebuilds the CRT. `./build_tsm_mlir.sh` (the default full build) builds the
main tree, `tsm-opt`, and the `vr` target. The archive lands in the build tree
(`build-tsm-opt/crt/lib` or `build/tsingmicro/crt/lib`) and is installed to
`tilelang/lib`. No Triton checkout is consulted.

## Operations

| Operation | CRT symbol | Purpose |
| --- | --- | --- |
| `tx81.barrier` | `__Barrier` | tile barrier |
| `tx81.memset` | `__Memset` | fill |
| `tx81.memcpy` | `__Memcpy` | SPM to SPM copy |
| `tx81.rdma1d` | `__Rdma1d` | DDR to SPM copy |
| `tx81.wdma1d` | `__Wdma1d` | SPM to DDR copy |
| `tx81.program_id` | `__get_pid` | runtime-provided program id |
| `tx81.int8_fp32` | `__INT8_FP32` | int8 to f32 vector convert |
| `tx81.int32_fp32` | `__INT32_FP32` | int32 to f32 vector convert |
| `tx81.fp32_int8` | `__FP32_INT8` | f32 to int8 vector convert |
| `tx81.fp32_int32` | `__FP32_INT32` | f32 to int32 vector convert |
| `tx81.fp32_fp16` | `__FP32_FP16` | f32 to f16 vector convert |
| `tx81.fp32_bf16` | `__FP32_BF16` | f32 to bf16 vector convert |
| `tx81.fp16_fp32` | `__FP16_FP32` | f16 to f32 vector convert |
| `tx81.bf16_fp32` | `__BF16_FP32` | bf16 to f32 vector convert |
| `tx81.absvv` | `__AbsVV` | elementwise absolute value |
| `tx81.sqrtvv` | `__SqrtVV` | elementwise square root |
| `tx81.rsqrtvv` | `__RsqrtVV` | elementwise reciprocal square root |
| `tx81.negvv` | `__NegVV` | elementwise negation |
| `tx81.recipvv` | `__RecipVV` | elementwise reciprocal |
| `tx81.exp` | `__Exp` | elementwise natural exponential |
| `tx81.exp2` | `__Pow2` | elementwise 2^x |
| `tx81.log2` | `__Log2` | elementwise base-2 logarithm |
| `tx81.ln` | `__Ln` | elementwise natural logarithm |
| `tx81.tanh` | `__Tanh` | elementwise hyperbolic tangent |
| `tx81.sigmoid` | `__Sigmoid` | elementwise logistic sigmoid |
| `tx81.reduce_sum`/`avg`/`max`/`min`/`mul` | `__ReduceSum`/`Avg`/`Max`/`Min`/`Mul` | axis reduction |
| `tx81.gatherscatter` | `__GatherScatter` | strided SPM copy (reduce compaction) |
| `tx81.cumsum` | `__CumsumPad` | exclusive scan + row totals (CRT software path) |
| `tx81.atomic_barrier_in`/`out` | `__AtomicBarrierIn`/`Out` | cross-tile atomic critical section |
| `tx81.channel_norm` | `__ChannelNorm` | blocked channel re-layout for GEMM operands whose channel is not an alignment tier |
| `tx81.gemm` | `__Gemm` | NE-engine matrix multiply accumulate |
| `tx81.spm_invalidate` | `__SpmInvalidate` | drop stale CPU data-cache lines before an SPM scalar load (K78) |

`tx81-to-llvm` lowers each operation to its CRT call. It has no Triton or
MagicKernel dependency.

The async gather-scatter entry is the default (K64): `__GatherScatterAsync`
differs from `__GatherScatter` only by omitting `RcsWaitfinish()`. The async
entry can overlap a following CRT call and hang the chip, so
`--tx81-insert-barrier` must accompany it: it inserts the gap barrier after
every async gather-scatter family op (`gatherscatter`, `memcpy`, channel norm
and dechannel). The synchronous entry is a diagnostic fallback
(`TSM_ASYNC_GATHER_SCATTER=0`) and needs no extra barrier.

`__ChannelNorm`/`__DechannelNorm` issue their internal gather-scatter calls
asynchronously (`RcsWaitfinish()` is commented out inside the CRT). The
unified barrier pass inserts the barriers around them, so the GEMM never
overlaps them.

## Barrier Insertion

`--tx81-insert-barrier` runs after `--xta-to-tx81` in the default pipeline.
It extracts SPM intervals and engine classes from
the tx81 IR and inserts `tx81.barrier` (a full `RcsWaitfinish` drain) only
where the NCC ordering is insufficient:

- after a channel norm, dechannel, gather-scatter, or SPM copy, before the
  next data op (the async gather-scatter hardware gap, K64; `__Memcpy` is
  implemented with the same async `GatherScatter` command);
- before a gather-scatter that reads a range a pending GEMM write may still
  own (for example the C scratch before dechannel);
- before an RDMA that reads DDR a pending WDMA wrote;
- before a RISC-V CPU memory access — the `tx81.spm_invalidate` op and the
  `llvm.load` that the outer-broadcast elementwise lowering emits — when it
  overlaps a pending engine write. CPU accesses bypass the NCC queues, so the
  hardware cannot order them; an access whose address cannot be resolved is
  treated conservatively. Accesses to different addresses may run
  concurrently (supported by a 5/5 device probe).

`tx81.spm_invalidate` (CRT `__SpmInvalidate`) drops stale RISC-V data-cache
lines before the outer-broadcast scalar loads. Without it, a line the CPU had
read earlier at an SPM address an engine later reused (for example `row_max`
then `row_sum`) stays stale in the cache and the broadcast reads the previous
buffer (K78). The op carries its SPM range, so the barrier pass drains the
engines before it.

Same-worker SPM ordering between the other engines is left to the NCC
dependency tracking, so no barrier is inserted for it. Note that every CRT
data entry except the synchronous `__GatherScatter` enqueues its command and
returns without waiting; only `__GatherScatter` and `__Barrier` wait
(`RcsWaitfinish`). The gap rule is therefore skipped only for the
synchronous gather-scatter entry; pass `--gather-scatter-async=true` when the
lowering uses the async entry. The hazard report is diagnostic output:
it is printed only with the `debug` pass option, which the default pipeline
sets when TileLang logging is at DEBUG (`--verbose` adds per-op detail). The semantic barriers stay in the
lowering: `T.sync_threads()`, the atomic critical section, and the
global-fill staging.

The complete insertion rules (sync vs async gather-scatter, consecutive gap
ops, dedup, `gap-end`) are in
`docs/compiler_internals/tsm_mlir_tx81_barrier_sync.md` section 5.3.

The async gather-scatter entry is the default: `codegen.py` passes
`--tx81-to-llvm=async-gather-scatter=true` together with the barrier pass's
`gather-scatter-async=true`. The synchronous `__GatherScatter` drains the
whole worker with `RcsWaitfinish()` and hurts performance, so it is now only
a diagnostic fallback: set `TSM_ASYNC_GATHER_SCATTER=0` to compile with it
when comparing against a new problem. The async entry is known to hang at
flash-attention scale on the Triton path (K64), so the gather-scatter gap
barriers inserted by the pass are mandatory.

## Calling Convention

A kernel takes its outputs as ordinary parameters and the caller passes them
explicitly:

```python
dst = torch.zeros((m, n), dtype=torch.float16, device="txda")
kernel(a, b, dst)
```

TileLang's runtime-output form is also supported: a kernel that allocates with
`T.empty` and returns the buffer (or a tuple of buffers) becomes an `out_idx`
kernel, and the adapter allocates the output at call time and returns it:

```python
out = kernel(a, b)  # allocated per call
out = kernel(a, b, out=reusable)  # reuse a caller buffer, shape/dtype checked
```

The output may sit anywhere in the signature; inputs are always passed in
parameter order with the output parameters omitted. Symbolic output shapes are
rejected because the TX81 emitter requires static shapes.

## JIT Cache

`tilelang.compile` and `@tilelang.jit` persist TX81 kernels under
`~/.tilelang/cache/<version>/<platform>/kernels/<key>/`:

| File | Contents |
| --- | --- |
| `xta.mlir` | emitted `xta` MLIR (the tsm-opt input) |
| `host_kernel.mlir` | note that the Python txda adapter is the host side |
| `tx81.mlir` | output of `--xta-spm-allocate --xta-to-tx81 --tx81-insert-barrier` (pure `tx81` dialect, with the inserted barriers) |
| `llvm.mlir` | after `--tx81-to-llvm` and func/arith conversion (LLVM dialect) |
| `kernel.ll` | LLVM IR |
| `kernel.so` | linked RISC-V ELF loaded by `TxdaModule` |
| `params.json`, `manifest.json` | kernel parameters and integrity manifest |

The cache key covers the TIRX function, target, pass configs, and a TX81
toolchain stamp: content hashes of the `tilelang/tsingmicro` and
`tilelang/jit/adapter/txda` Python sources, `tsm-opt`, `libvr.a`, and the TX81
runtime static libraries, plus the size/mtime of the LLVM tools. `tsm-opt`
runs twice so the pure `tx81` layer can be cached before `--tx81-to-llvm`;
the post-`--tx81-to-llvm` module is a temporary input to mlir-opt and is not
cached (use `--mlir-print-ir-after-all` or `compile_kernel(..., workdir=...)`
to inspect it). Rebuilding any of the key inputs invalidates old entries.
`tilelang.disable_cache()` or `TILELANG_DISABLE_CACHE=1` bypasses the cache;
the intermediate files can be inspected directly from the cache directory.

## Build

From the repository root:

```bash
./build_tsm_mlir.sh
```

Or directly:

```bash
cmake -G Ninja -S tilelang/tsingmicro -B build-tsm-opt \
  -DMLIR_DIR=<llvm>/lib/cmake/mlir \
  -DLLVM_DIR=<llvm>/lib/cmake/llvm \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-tsm-opt -j "$(nproc)" --target tsm-opt

build-tsm-opt/bin/tsm-opt \
  tilelang/tsingmicro/test/tx81-to-llvm.mlir --tx81-to-llvm \
  | <llvm>/bin/FileCheck tilelang/tsingmicro/test/tx81-to-llvm.mlir
```

## Test

Run only the TX81 suite:

```bash
./run_tsm_mlir_tests.sh --suite testing/python/tsingmicro
```

Run one pytest case:

```bash
./run_tsm_mlir_tests.sh --suite testing/python/tsingmicro \
  --pytest-args "-k test_tsm_opt_lowers_to_crt -v"
```

Run the FileCheck test directly, without pytest:

```bash
build-tsm-opt/bin/tsm-opt \
  tilelang/tsingmicro/test/tx81-to-llvm.mlir --tx81-to-llvm \
  | "${LLVM_SYSPATH:-/login_home/chengwei/workspace/gerrit/llvm-22}/bin/FileCheck" \
      tilelang/tsingmicro/test/tx81-to-llvm.mlir
```

The runner discovers `testing/python/tsingmicro/test_tsingmicro_opt.py`, which
runs `tsm-opt` and FileCheck. The MLIR fixtures remain under
`testing/tsingmicro`.

## xta to TX81 Lowering

`xta` (X-form Tensor Accelerator) is TileLang's backend-neutral tile IR.

```bash
build-tsm-opt/bin/tsm-opt input.mlir --xta-spm-allocate --xta-to-tx81 \
    --tx81-insert-barrier --tx81-to-llvm
```

T1.4 lowering:

| xta | tx81 |
| --- | --- |
| `xta.sync` | `tx81.barrier` |
| `xta.program_id` | `tx81.program_id` |
| `xta.fill` | `tx81.memset` |
| `xta.copy` shared to shared | `tx81.memcpy` |
| `xta.copy` global to shared | `tx81.rdma1d` |
| `xta.copy` shared to global | `tx81.wdma1d` |
| `xta.unary` abs/sqrt/rsqrt | `tx81.absvv`/`sqrtvv`/`rsqrtvv` |
| `xta.reduce` | `tx81.reduce_*` (+ `tx81.gatherscatter` for the inner axis) |
| `xta.cumsum` | `tx81.cumsum` + `tx81.addvv` |
| `xta.atomic` | `atomic_barrier_in` + rdma/addvv/wdma + `atomic_barrier_out` |
| `xta.gemm` | `tx81.gemm` (`__Gemm`); each operand whose channel is not an alignment tier emits `tx81.channel_norm` (`__ChannelNorm`), a non-tier N also emits `tx81.dechannel_norm` (`__DechannelNorm`) for C, and the GEMM points at the blocked SPM scratch |

TX81 has 16 tiles, each an independent compute unit with its own 3 MiB SPM.
The same kernel runs on every tile, so capacity is checked per function (one
tile), never summed across the 16 tiles. `xta-spm-allocate` assigns sequential
offsets per function, aligned to the allocation alignment (the emitter emits
at least 256 bytes for every SPM buffer), and rejects a
single tile's peak above the per-core capacity (3 MiB minus two 0x10000
windows and the reserved 64 KiB fill scratch, i.e. 2,949,120 bytes). Every
reservation path uses the same check: shared allocations, elementwise f32
shadows, reduce scratch, cumsum exclusive/total/scratch, atomic scratch, and
GEMM A/B/C channel-norm scratch. The error reports the requested bytes and
capacity (and the GEMM M/N/K for scratch), so compilation fails before any
launch instead of overflowing. It
stores the offset in
`allocation.offset`; `xta-to-tx81` consumes it. For integer elementwise it
also reserves the f32 shadow buffers recorded in `f32_scratch`; for a GEMM it
reserves the aligned channel layout in `gemm_a_scratch` when A needs channel
norm (`W*aligned(C)` elements), the same for B in `gemm_b_scratch`, and
`M*aligned(N)` f32 elements in `gemm_c_scratch` when C's channel N needs it.
The aligned layout is whole `base`-wide blocks plus, for a non-multiple
channel, a remainder block padded to the next alignment tier, so the sizes do
not depend on the transpose flags. Scratch is owned by one xta op at a time
and reused across sequential ops, and shared buffers are reused once their
last use has passed (T5); aliased async ranges get a barrier from
`--tx81-insert-barrier`. Capacity
failures report the requested and available byte counts (and the GEMM M/N/K)
instead of silently truncating an offset. SPM
starts at
`0x10000`; the global DDR base is a temporary placeholder until the runtime ABI
is added. DDR-to-DDR copies are rejected.

## Extending

Add a new operation, its CRT lowering, and a FileCheck case only when a T1+
test needs it. Do not port the full TSM instruction dialect.

## License

The TX81 materials that TsingMicro provides for TileLang (CRT under `crt/`,
TX81 ODS under `include/`, and the TX81 conversion/lowering sources under
`lib/`) use the MIT License, matching the rest of TileLang. See
[`LICENSE`](LICENSE).
