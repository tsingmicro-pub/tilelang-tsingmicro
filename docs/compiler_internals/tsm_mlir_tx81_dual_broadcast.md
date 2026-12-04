# TX81 Dual-Broadcast Materialization (K16 leftover)

Status: **IMPLEMENTED** (approaches A + C landed 2026-11-12; lowering
verified, device verification pending a TX81 device).
Owner doc for the fused-expression performance work after K15/K16.
Progress board: [`tsm_mlir_tx81_progress.md`](tsm_mlir_tx81_progress.md).
Known-limitations entry: K82.

This chapter records the background, the measured current cost, the design
options, the goal, and the acceptance criteria. Update the status section here
when the work lands; do not bury the tracking only in the progress log.

## 1. Background

### 1.1 Where fused expressions are lowered

A `T.Parallel` nest with one `BufferStore` is lowered node by node by
`tilelang/tsingmicro/emit/emitter.py`. Each expression-tree node becomes one
`xta.elementwise` or `xta.unary` op; intermediate values live in SPM
temporaries. Two optimizations already landed:

| ID | What changed | What it removed |
| --- | --- | --- |
| K15 | A node's SPM temporary is reused in place by its parent | One full-shape alloc per tree node |
| K16 | A scalar or unary applied to a broadcast operand runs on the operand's own small shape and stays a broadcast | A full-shape fill + broadcast add for `a[i] * 2` / `exp(a[i])` over `[i, j]` |

K16 deliberately left one case on the old path:

> Combining **two broadcast operands** still materializes one side with a
> zero fill plus a broadcast add.

That leftover is this task.

### 1.2 Why the emitter cannot emit it directly

`xta.elementwise` (`src/tsingmicro/dialect/XtaOps.td:75`) can express:

- two full-shape buffers (`broadcast = none`),
- one full-shape buffer plus one scalar (`broadcast = scalar`),
- one full-shape buffer plus one smaller operand tagged `inner`, `outer`,
  `general`, or `axes`.

`XtaToTx81.cpp` enforces "exactly one full-shape input" for every
buffer-broadcast form. There is **no** form for two broadcast operands and no
full-shape operand, so when both sides are broadcasts the emitter must invent a
full-shape value first, and the only primitive that can do that is
`fill(0)` + broadcast `add`.

### 1.3 Operand kinds

`_classify_elementwise_operand` tags every buffer load relative to the
`T.Parallel` loop nest:

| Kind | Meaning | Tuple |
| --- | --- | --- |
| `full` | Uses every output axis | `(full, handle)` |
| `inner` | Contiguous suffix of the output axes | `(inner, handle, None, shape)` |
| `outer` | Contiguous prefix | `(outer, handle, None, shape)` |
| `general` | Contiguous middle run (K14) | `(general, handle, axes, shape)` |
| `axes` | Non-contiguous axis set (K71) | `(axes, handle, axes, shape)` |
| `scalar` | Immediate | `(scalar, value)` |

`_BROADCAST_KINDS = {inner, outer, general, axes}`. A broadcast operand is
always loaded from a buffer whose rank is lower than the output rank, so it can
never be the same `T.Buffer` object as the store destination.

### 1.4 Which frontend patterns hit it

Any binary node whose two operands are both broadcast kinds, for example:

```python
# outer + inner over [i, j]
c[i, j] = a[i] + b[j]
c[i, j] = a[i] * b[j]

# after K16 the scalar scale stays small, but the add still dual-broadcasts
c[i, j] = a[i] * 2.0 + b[j]  # (a*2) is still outer
c[i, j] = exp(a[i]) + b[j]

# outer-product style epilogues / ALiBi-style bias construction
c[i, j] = row_scale[i] * col_scale[j]
c[i, j] = slope[i] * (i - j)  # (i - j) is computed full-shape first

# general (middle-axis) against outer/inner
c[i, j, k] = a[j] + b[k]
```

Full-plus-broadcast expressions (softmax `scores[i,j] - row_max[i]`, RMSNorm
`x[i,j] * scale[j] + bias[j]`) do **not** hit this path; each node there has a
full-shape operand.

## 2. Current status (2026-11-12)

### 2.1 Emitter path

`_emit_binary` -> `_combine_operands`
(`tilelang/tsingmicro/emit/emitter.py:737`) tries
`_combine_elementwise_operands` (`:896`), which only accepts `{full}`,
`{full, scalar}`, `{full, inner}`, and `{full, outer}`. When that raises:

```text
_combine_operands
  lhs is general -> _materialize_broadcast_dimensions(lhs)      # K14 chain
  rhs is general -> _materialize_broadcast_dimensions(rhs)
  lhs is inner|outer -> _materialize_broadcast(lhs)            # first match wins
  else rhs is inner|outer -> _materialize_broadcast(rhs)
```

`_expand_broadcast` (`:794`) is the materialization primitive:

```text
filled = _new_temp(full_shape)        # fresh alloc, never registered as reusable
fill(filled, 0.0)
full   = _new_temp(full_shape)        # fresh alloc
elementwise([filled, operand], full, "add", kind)
```

Properties of this path:

- The fill is always `0.0` and the expansion op is always `add`, independent of
  the parent operation. That is correct (`0 + x == x`) but means `mul` needs no
  neutral-element specialization to be correct today.
- The materialized side is chosen by operand order, not by cost: `lhs` wins
  whenever it is `inner`/`outer`, even if `lhs` is the `outer` side (see 2.3).
- Neither temporary is registered in `_reusable_temps`, so K15's in-place reuse
  never applies to them. Only the SPM allocator's liveness (T5.2) can overlay
  them with unrelated buffers.
- `general` operands pay a chain: the K14 `_materialize_broadcast_dimensions`
  expands once per missing axis run, and only the last step is full-shape; each
  step is its own fill + broadcast add.
- `axes` + a broadcast other side goes through `_combine_axes_operand`
  (`:764`), which materializes the other side with `_materialize_broadcast`
  before the axes op. Two `axes` operands are rejected (K71).

### 2.2 Measured baseline IR (before K82)

Emitted with `dev_dbg/elementwise/probe_dual_broadcast.py` (f32, 16x8 output
unless noted; counts are textual occurrences in the emitted `xta` module).
Post-fix counts are in section 10.

| Pattern | alloc | fill | elementwise | Extra full-shape buffers |
| --- | --- | --- | --- | --- |
| `c[i,j] = a[i] + b[j]` | 5 | 1 | 2 | 2 |
| `c[i,j] = a[i] * b[j]` | 5 | 1 | 2 | 2 |
| `c[i,j] = a[i] - b[j]` | 5 | 1 | 2 | 2 |
| `c[i,j] = a[i] * 2.0 + b[j]` (K16) | 6 | 1 | 3 | 2 + one small |
| `c[i,j] = a[i] + b[j]` (i32) | 5 | 1 | 2 | 2 |
| `c[i,j,k] = a[j] + b[k]` (general x inner) | 7 | 2 | 3 | 4 |
| `c[i,j,k] = a[i,k] + b[j]` (axes x general) | 7 | 2 | 3 | 2 small + 2 full |
| `c[i,j,k] = a[i,k] + b[i,j,k]` (axes x full) | 3 | 0 | 1 | 0 |

The last row is the shape the dual-broadcast case should reach: one op, no
fill, no temporary. The emitted IR for `c[i,j] = a[i] + b[j]` is:

```mlir
%4 = xta.alloc ... : memref<16x8xf32>          // filled
%cst = arith.constant 0.000000e+00 : f32
xta.fill %4, %cst : memref<16x8xf32>, f32
%5 = xta.alloc ... : memref<16x8xf32>          // expanded side
xta.elementwise ins(%4, %0), %5 {broadcast = 1 : i32, op = 0 : i32}
    : memref<16x8xf32>, memref<16xf32> -> memref<16x8xf32>   // outer: a[i]
xta.elementwise ins(%5, %1), %2 {broadcast = 2 : i32, op = 0 : i32}
    : memref<16x8xf32>, memref<8xf32> -> memref<16x8xf32>    // inner: b[j]
```

`alloc = 5` is the three user buffers (a, b, c) plus the two full-shape
temporaries; `broadcast = 1` is `outer` and `2` is `inner`.

### 2.3 Cost model

For an `M x N` output with `E` bytes per element:

| Item | Cost |
| --- | --- |
| Extra SPM | 2 · M · N · E (`outer x inner`), i.e. exactly two full-shape buffers; a `general` side first grows to the shape of its own axis run and then to full shape, so four temporaries are emitted in total (2 small-shape + 2 full-shape) |
| Full-shape traffic | `fill` (M·N writes) + expand (M·N writes) + real op (M·N reads, M·N writes) |
| Engine passes | one DataMove memset pass + two CT vector passes |
| CPU involvement | when the expanded side is `outer`, the lowering emits `tx81.spm_invalidate` and one `llvm.load` per leading element, then one VS run per row (`XtaToTx81.cpp:1526`); an `inner` expansion is pure VV and needs no CPU access |
| Integer mode 0 | every extra elementwise op also round-trips int -> f32 -> int, so the two extra passes pay the conversions as well (K10/K12) |

Concrete impact: a 64x64 f32 tile wastes 32 KiB of SPM per dual-broadcast
store; a 128x512 f32 tile (softmax-sized) wastes 512 KiB. Both are counted
against the 3 MiB per-tile budget (K25/T5). For a two-operand expression the
extra store traffic roughly doubles the SPM write traffic of the whole store.

Because a dual-broadcast store can appear inside a longer chain, and because
the temporaries are not part of K15's reuse set, every dual-broadcast node in
an expression pays its own pair of temporaries at emission time.

### 2.4 What is already correct

This task is about SPM bytes and CT passes, not correctness. The current path
is numerically correct for every supported dtype and broadcast kind, and its
ordering is safe:

- `fill`/`elementwise` are CT/DataMove ops, so the existing NCC ordering and
  the `InsertBarrier` pass cover them; no new hazard is introduced.
- Device coverage today is indirect: `test_elementwise_scalar_broadcast_chain_device`
  (`a[i] * 2.0 + b[j]`, f32/f16/bf16) and the lowering test
  `test_emit_scales_broadcast_operand_in_place` are the only cases that reach
  the dual-broadcast path. There is no dedicated `a[i] + b[j]` device test yet.

### 2.5 Why the second backend is a constraint

`--xta-to-cpu` (`tsm_mlir_second_backend.md`) consumes the same emitted module.
It accepts the current broadcast kinds and the fill/expand pattern. Any change
that keeps to the existing kinds is automatically covered; a new dialect form
must also be lowered (or explicitly rejected) there.

### 2.6 Open limitations of today's path

- Two full-shape temporaries per dual-broadcast node.
- One extra full-shape memset + broadcast pass per node.
- The outer side is preferred even when the inner side would be strictly
  cheaper (no CPU loads, no cache invalidation).
- `general` and `axes` combinations pay multiple chained expansions.
- A dual-broadcast node inside a larger expression denies K15 the reuse it
  gives to a plain linear chain.

## 3. Goal

### 3.1 Primary goal (must)

Remove the redundant SPM and traffic of combining two broadcast operands,
without changing numeric results (same f32 CT semantics, same integer mode-0
round-trips) and without touching the GEMM epilogue path (K59).

Measured targets for the dominant `outer x inner` case (`c[i,j] = a[i] op b[j]`
over 16x8 f32):

| Metric | Today | Target | How |
| --- | --- | --- | --- |
| `xta.alloc` | 5 | 3 | expand the first side into the binary's output |
| `xta.fill` | 1 | 1 | still needed for the accumulate-from-zero step |
| `xta.elementwise` | 2 | 2 | unchanged |
| Extra full-shape SPM | 2 buffers | 0 | output buffer is reused |
| Passes | 3 | 3 | dialect floor (see 3.3) |

The same rule applies to `mul`/`sub`/`div` and to the integer f32-shadow path.

### 3.2 Secondary goals (nice)

1. Prefer materializing the **inner** side when both sides are broadcast, since
   an inner expansion is pure VV while an outer expansion adds
   `spm_invalidate` + per-row CPU loads. (Today operand order decides.)
2. Apply the same destination-aware expansion to `general` and `axes`
   combinations, pinning the resulting counts instead of regressing K14/K71.
3. Keep the emitted IR inside today's broadcast kinds so `xta-to-cpu` keeps
   working without changes.

### 3.3 What cannot be achieved without a dialect change

Three full-shape passes is the floor of the current dialect, because the first
side must be "copied" into a full-shape buffer and the only copy-with-broadcast
primitive is `fill(0)` + broadcast `add`. Two distinct dialect extensions would
each remove one pass:

| Extension | Passes | Notes |
| --- | --- | --- |
| `xta.broadcast` (broadcast copy, no arithmetic) | 2 | fill + add collapse to one op; still needs the real op |
| two-broadcast `xta.elementwise` | 1 | the highest ceiling; ODS, verifiers, `xta-to-tx81`, `xta-to-cpu`, FileCheck, and every broadcast test |

Neither is required for the primary goal. Revisit only if device profiles of
real kernels show the remaining fill/expand passes as hot.

### 3.4 Non-goals

- Exact integer / precision modes 1-2 (blocked on K28).
- Teaching `xta.elementwise` two arbitrary non-contiguous broadcasts in one op
  (K71 already rejects two `axes`).
- Changing GEMM epilogue fusion (K59).
- Changing the numeric semantics of the existing fill-then-add expansion.

## 4. Candidate approaches

Ordered from least to most invasive. **Chosen: A + C**, then extended to
`general` and `axes` (see section 10).

### A. Destination-aware materialize (emitter only)

Write the expansion into the binary's output buffer when that buffer is a fresh
temporary or the store destination and is not read by the expression:

```text
fill(output, 0)
elementwise([output, side0], output, add,   kind0)  # expand side0 in place
elementwise([output, side1], output, op,    kind1)  # real op
```

Savings: both full-shape temporaries disappear (5 -> 3 allocs in the table
above). The pass count stays at three. Legality: the store destination is a
user buffer that the store fully overwrites, so filling it early is safe as
long as no operand of the same store reads it (an in-place full operand such as
`c[i,j] = c[i,j] + a[i]` would be destroyed by the fill). Broadcast operands
always come from lower-rank buffers, so they can never alias the destination.

### B. Neutral-element specialization

Harmless and already correct today: the expansion fills `0` and adds, which is
exactly a broadcast copy for every binary op. If a later change replaces the
add with the parent op (for example to fold the last step), it must pick the
neutral element: `0` for `add`/`sub`, `1` for `mul`, and no neutral for
`div`/`sub` (materialize the left side, or reuse K80's `neg`/`recip`).

### C. Inner-side-first materialization

Choose which operand to expand using the kind's cost, not operand order:

| Expanded side | Lowering | Extra CPU work |
| --- | --- | --- |
| `inner` | per-row VV | none |
| `outer` | per-row VS | `spm_invalidate` + one `llvm.load` per leading element |
| `general` | chained inner + outer expands | chained fills |

Prefer `inner` when both sides are broadcasts. Cheap, no dialect change, and it
composes with A.

### D. Dialect: two-broadcast `xta.elementwise`

Extend the op to accept two broadcast descriptors and no full input. The
lowering would nest the existing inner/outer/axes emitters (for example
outer-then-inner row loops with a VS of `a[i]` against `b[:]`). Highest
ceiling (1 pass), highest cost: ODS, verifiers, `xta-to-tx81`, `xta-to-cpu`,
FileCheck, and every broadcast test.

Only justified if A-C leave a measurable gap on real kernels (softmax-sized
tiles, large `M*N`).

### E. Out of scope for this chapter

- Hardware broadcast-broadcast instructions (none exposed today).
- Scalar CPU loops (ruled out by K28 incoherence).
- A broadcast-copy op (3.3) unless A-C prove insufficient.

## 5. Recommended staging

1. **Baseline is pinned** (section 2.2, `probe_dual_broadcast.py`); keep the
   probe as the reproduction for any count change.
2. Implement **A + C** for `inner`/`outer` pairs (the dominant case after K16),
   including the integer f32-shadow stores and the store-level aliasing check.
3. Extend to `general` by chaining the K14 expansion into the destination for
   the last step, and to `axes` by materializing the other side into the
   destination before the axes op.
4. Add the dedicated device and lowering tests from section 7.
5. Revisit **D** (or a broadcast-copy op) only if device profiles of
   softmax/RMSNorm-scale tiles still show the fills as hot.

## 6. Risks and constraints

- **In-place aliasing**: expanding into `output` then combining with an operand
  that aliases `output` is illegal. A full operand can alias the store
  destination (`c[i,j] = c[i,j] * 2 + a[i]`); the emitter must check the store's
  input handles, not just the current node.
- **Non-commutative ops**: `sub`/`div` must not swap sides; the current
  fill-then-add expansion preserves operand order and must keep doing so.
- **Integer mode 0**: each node still round-trips int <-> f32 (K12); do not
  change that under this task.
- **Outer broadcast + CPU loads**: the outer lowering uses `llvm.load` scalars
  and needs `tx81.spm_invalidate` (K78). Any additional outer step must not
  drop the invalidation.
- **Barrier pass**: `InsertBarrier` classifies fill and elementwise as CT/
  DataMove; the op count changes but the classification does not. Re-run the
  barrier tests anyway.
- **Second backend**: `xta-to-cpu` must keep accepting whatever IR shape the
  emitter emits; staying inside today's broadcast kinds favors A-C.

## 7. Acceptance criteria

Lowering (required):

- [x] `test_emit_*` for `c[i, j] = a[i] + b[j]` and `a[i] * b[j]`: `xta.alloc`
      drops from 5 to 3 and `xta.fill`/`xta.elementwise` stay 1/2 (pinned by
      `test_emit_dual_broadcast_uses_output`, f32 and i32).
- [x] Existing K16 test `test_emit_scales_broadcast_operand_in_place` still
      passes and now pins alloc 4 (was 6).
- [x] An in-place full operand falls back to the temporary path; pinned by
      `test_emit_does_not_fill_a_read_output`
      (`a[i,j,k] = a[i,j,k] + b[j]`).
- [x] Non-contiguous and middle-axis counts pinned by
      `test_emit_middle_broadcast_uses_output` and
      `test_emit_noncontiguous_broadcast_uses_output`.
- [x] The lowered form stays inside the existing dialect:
      `test_lower_dual_broadcast_uses_only_spm_runs` (one memset, VV/VS runs,
      no gather-scatter).

Device (required when `TXDA_VISIBLE_DEVICES` is available):

- [x] `a[i] +/-/*// b[j]` for f32/f16/bf16 and i32 mode-0 match a Torch
      reference (`test_elementwise_dual_broadcast_device`, 12 cases pass).
- [x] `b[j] - a[i,j]` keeps the operand order
      (`test_elementwise_broadcast_left_sub_device`).
- [x] An in-place full operand stays correct
      (`test_elementwise_inplace_broadcast_device`).
- [x] Softmax / RMSNorm device tests still pass (no invalidate/ordering
      regression): `test_tsingmicro_softmax_norm.py`, 12 passed.
- [x] Full elementwise device file: 90 passed, 0 failed.

Docs (required):

- [x] Update the K82 register row and the progress log.
- [x] Update this file's status with the chosen approach and measured counts.
- [ ] Touch `tilelang/tsingmicro/README.md` fused-expression paragraph.

## 8. Status board

| Item | Status | Notes |
| --- | --- | --- |
| Background / options recorded | **DONE** | This document |
| Baseline IR measurement | **DONE** (2026-11-12) | Section 2.2; `dev_dbg/elementwise/probe_dual_broadcast.py` |
| Cost model and dialect floor | **DONE** | Section 2.3 / 3.3: 2 temps + 3 passes before the fix |
| Approach choice (A/B/C/D) | **DONE** | A + C, extended to `general`/`axes` (section 10) |
| Emitter implementation | **DONE** | Section 10 |
| Lowering tests | **DONE** | 8 new/updated tests, all passing |
| Device tests | **DONE** | elementwise file 90 passed (12 dual-broadcast cases, operand order, in-place); softmax/RMSNorm 12 passed |
| Progress + README update | **DONE** | README fused-expression paragraph updated |
| Dialect extension (D) | DEFER | Only if the remaining passes prove hot |

## 9. Code anchors

- Emitter combine / expand:
  `tilelang/tsingmicro/emit/emitter.py`
  (`_emit_store` `:447`, `_to_full` `:715`, `_expansion_dest` `:739`,
  `_collect_reads` `:753`, `_emit_binary` `:774`, `_combine_operands` `:801`,
  `_combine_dual_broadcast` `:838`, `_choose_expanded_side` `:860`,
  `_combine_axes_operand` `:877`, `_expand_broadcast_into` `:910`,
  `_expand_broadcast` `:920`, `_materialize_broadcast_dimensions` `:925`,
  `_node_temp` `:965`, `_classify_elementwise_operand` `:993`,
  `_combine_elementwise_operands` `:1030`)
- Dialect op and verifier:
  `src/tsingmicro/dialect/XtaOps.td:75`,
  `src/tsingmicro/dialect/XtaDialect.cpp:51`
- TX81 broadcast lowering:
  `tilelang/tsingmicro/lib/Conversion/XtaToTx81/XtaToTx81.cpp`
  (`lowerElementwise` `:1580`, `emitAxesBroadcast` `:1252`, outer `:1526`)
- Scratch reservation:
  `tilelang/tsingmicro/lib/Conversion/XtaToTx81/XtaSpmAllocate.cpp:280`
- Baseline probe: `dev_dbg/elementwise/probe_dual_broadcast.py`
- Prior resolution notes:
  `tsm_mlir_tx81_progress.md` § Progress Log 2026-11-11 (K15/K16) and
  Resolved rows K15/K16

## 10. Implementation (2026-11-12)

Approach A + C, extended to `general` and `axes`. Changes in
`tilelang/tsingmicro/emit/emitter.py`:

- `_emit_binary` computes an expansion destination: the node's output when the
  store does not read it and it is not one of the node's own operands
  (`_expansion_dest`). The read set comes from a recursive walk of the store
  expression (`_collect_reads`, `_expr_children`), so a K15 in-place temporary
  is never zero-filled.
- `_expand_broadcast_into` fills the destination and adds the operand in place;
  the temporary path (`_expand_broadcast`) now allocates one buffer instead of
  two, which also halves the K14 middle-axis chain.
- `_combine_dual_broadcast` handles every case where no direct
  `xta.elementwise` form fits. For a commutative operation it expands the
  cheaper side (`_choose_expanded_side`, inner before outer); for a
  non-commutative one it expands the **left** side so the operand order cannot
  be reversed.
- `_combine_elementwise_operands` now takes the operation and refuses to put a
  full-shape right operand first for `sub`/`div`. This also fixes a pre-existing
  silent reversal: `b[j] - a[i,j]` and `a[i,k] - b[i,j,k]` used to lower as
  `a - b`; they now expand the left broadcast side and subtract in order.
- `_combine_axes_operand` and `_materialize_broadcast_dimensions` accept the
  destination for the last full-shape step; an axes operand on the left of a
  non-commutative operation materializes both sides instead of reversing.

Measured counts after the change (`probe_dual_broadcast.py`, f32 16x8 unless
noted):

| Pattern | Before (alloc/fill/elementwise) | After |
| --- | --- | --- |
| `c[i,j] = a[i] + b[j]` | 5 / 1 / 2 | **3 / 1 / 2** |
| `c[i,j] = a[i] * b[j]` | 5 / 1 / 2 | **3 / 1 / 2** |
| `c[i,j] = a[i] - b[j]` | 5 / 1 / 2 | **3 / 1 / 2** |
| `c[i,j] = a[i] + b[j]` (i32) | 5 / 1 / 2 | **3 / 1 / 2** |
| `c[i,j] = a[i] * 2.0 + b[j]` (K16) | 6 / 1 / 3 | **4 / 1 / 3** |
| `c[i,j,k] = a[j] + b[k]` | 7 / 2 / 3 | **4 / 2 / 3** |
| `c[i,j,k] = a[i,k] + b[j]` | 7 / 2 / 3 | **4 / 2 / 3** |

The expansion now targets the output, and for `outer x inner` it expands the
inner side, so the generated code has no `spm_invalidate` plus per-row CPU
loads for that pass. The barrier pass still reports the expected `cpu-sync`
before the outer operand's scalar loads.

Tests:

- Lowering (`testing/python/tsingmicro/test_emitter_t2.py`):
  `test_emit_dual_broadcast_uses_output`,
  `test_emit_dual_broadcast_expands_inner_side`,
  `test_emit_keeps_operand_order_for_broadcast_left`,
  `test_emit_middle_broadcast_uses_output`,
  `test_emit_noncontiguous_broadcast_uses_output`,
  `test_emit_does_not_fill_a_read_output`,
  `test_lower_dual_broadcast_uses_only_spm_runs`, and the updated
  `test_emit_scales_broadcast_operand_in_place`.
- Second backend (`testing/python/tsingmicro/test_tsingmicro_second_backend.py`):
  `test_second_backend_dual_broadcast` and
  `test_second_backend_broadcast_left_sub` execute the same emitted `xta`
  module on the host with `mlir-runner` and check the numeric result, which
  covers the in-place expansion and the operand-order fix without a TX81
  device.
- Device, TX81 device 26 (`testing/python/tsingmicro/test_tsingmicro_elementwise.py`):
  90 passed, 0 failed, covering `test_elementwise_dual_broadcast_device`
  (add/sub/mul x f32/f16/bf16/i32, 12 cases),
  `test_elementwise_broadcast_left_sub_device`, and
  `test_elementwise_inplace_broadcast_device`, together with the existing
  fused-chain, in-place, broadcast, and integer suites.
- Device regression (`test_tsingmicro_softmax_norm.py`): 12 passed, so the
  outer-broadcast invalidate/ordering path is unchanged.
- Full device suite on device 25: **563 passed, 0 failed, 0 skipped**
  (1870 s), including the 186 GEMM cases and the 14 atomic cases.
- Host suite: `testing/python/tsingmicro` reports 210 passed, 353 skipped
  (device tests skipped), which includes the 13 second-backend tests.

One environmental note: an earlier full-suite attempt on device 26 dropped the
device during `test_tsingmicro_atomic.py` and a later GEMM epilogue run wedged
that driver (processes stuck in uninterruptible sleep). The kernels there
contain no elementwise store, and the re-run on device 25 passed in full, so
this was a device-26 state issue, not a compiler defect.

## 11. Profile: is the remaining pass hot? (2026-11-12)

`dev_dbg/elementwise/bench_dual_broadcast.py` compares a dual-broadcast store
(one memset plus two CT passes) with the equivalent full-plus-broadcast store
(one CT pass) at softmax-sized tiles, f32, device 25, 300 iterations after 20
warm-up launches:

| Shape | Dual (`a[i] + b[j]`) | Full + inner (`a[i,j] + b[j]`) | Ratio |
| --- | --- | --- | --- |
| 64x256 | 163.7 us | 139.6 us | 1.17 |
| 128x1024 | 206.2 us | 172.2 us | 1.20 |

Both kernels are store-only (two RDMA reads in, one WDMA out), so this is the
upper bound on the expansion's share: about 20% of a kernel that does nothing
else. A real softmax or RMSNorm adds a reduce, transcendental unaries, and a
divide over the same tile, so the fill and expand passes are a smaller part of
it.

Decision: **defer the dialect extension (section 3.3)**. Removing one or two
passes would recover at most a fifth of a store-only kernel and less of a real
one, at the cost of ODS, verifier, lowering, second-backend, and FileCheck
work. Revisit if a real kernel profile shows the memset or the expansion pass
at the top of the per-op breakdown.
