# TileOPs on TX81 (`tileops_tsm`)

Status: wave 1 (elementwise, norm, softmax, reduction) plus comparisons and select
implemented and device-validated.
Last updated: 2026-11-23.

TileOPs (`../TileOPs` by default) describes its operators with a YAML manifest and serves them
through the backend protocol in `tileops.backend`: a backend registers a device detector,
device facts, and one `build_kernel` per op. Its in-tree kernels are NVIDIA-specific, so the
TX81 implementation lives here, in `tileops_tsm/`, and is discovered through that protocol.
No TileOPs source file is modified.

> 逐 op 的支持任务列表见
> [`tileops_tsm_tasklist.md`](tileops_tsm_tasklist.md)：按 family 列出已服务/被拒、
> 阻塞原语与下一步，完成一项就在那里勾选并写明验证方式。

## Integration

- `tileops_tsm.compat` installs an `importlib.resources.abc` shim (Python 3.10 lacks the 3.11
  module), puts the TileOPs checkout on `sys.path`, and imports `torch_txda`.
- `tileops_tsm.registry` registers target `tsm`: the detector claims `device.type == "txda"`,
  device facts report `arch = major*10 + minor`, `sm_count`, and the 3 MiB SPM budget, and one
  builder is registered per implemented manifest op. Ops without a kernel get a refusal
  builder so the target never falls back silently.
- The pytest plugin (`-p tileops_tsm.pytest_plugin`) registers the target at import, before
  TileOPs' root `conftest.py` resolves `--tileops-target`.
- On Python 3.10 the shim must be installed before `import tileops.<family>`; importing
  `tileops_tsm` (or the plugin) does that. On 3.12 the entry point alone suffices.

## Kernel infrastructure

- Every kernel is built for static shapes. `common.py` picks one of three plans:
  a flat 1-D tile, a `[rows, inner]` row tile, or a 2-D broadcast tile. A unit-extent axis is
  allowed now that the emitter accepts it.
- Narrow inputs are staged in f32 before statistics, exponentials and reductions, and the
  result is cast once at the store. Broadcast operands are staged in their own shape and read
  as `buf[j]` (inner) or `buf[i]` (outer).
- `common.Kernel` allocates outputs on the call device, honors a caller `out=`, substitutes
  build-time stand-ins for absent optional weights, and returns the op's declared shape.
- Statements that emit (`T.copy`, `T.alloc_shared`, `T.reduce_*`, `T.cumsum`) must be written
  in the traced `prim_func` body or in a `@T.macro`; a plain Python helper's `T.copy` does not
  reach the builder. Staging is therefore inlined per operand.

## TileLang changes made for this port

| Change | Where | Why |
| --- | --- | --- |
| Unit-extent `T.Parallel` accepted | emitter | TVM keeps a one-trip loop but spells its uses as `0`; the old identity comparison raised on `Expr.__bool__`. |
| Bare widening `Cast` store accepted | emitter | `f32[i] = cast(f16, a[i])` is the natural f32 staging store; it used to be rejected as an expression. |
| Float division lowers to reciprocal-multiply | emitter | The CT divider keeps ~10 mantissa bits; `a * recip(b)` is accurate to the dtype (f32 ~1e-7). |
| Affine elementwise indices | emitter + `xta.copy_region` | `x[i, 2*j]`, `x[i, j + half]` and `x[i*s + dh, j]` are outside a row-major tile. A full-rank affine index map is materialized with one SPM-to-SPM gather-scatter, which is what RoPE's pair reads and pooling's window steps need. The verifier accepts a leading unit axis on either side of a copy. |
| `reduce_mul` folds wide channel blocks (K89) | CRT | The multi-block fold was guarded by `cx_align > c`, always false, so a width above 64 reduced only the first block. |

## Validation

```bash
source tsm_env_setup.sh
export PYTHONPATH=$PWD:$PYTHONPATH

# The dedicated suite is part of the project scope of the full regression.
./run_tsm_mlir_tests.sh --suite testing/tileops_tsm --timeout 2400

# Or directly, on one device:
export TXDA_VISIBLE_DEVICES=24
rm -rf ~/.tilelang/cache/
python3 -m pytest testing/tileops_tsm -q
```

TileOPs' own tests can drive the same kernels:

```bash
cd ../TileOPs
python3 -m pytest -p tileops_tsm.pytest_plugin --tileops-target tsm --tileops-device txda \
    tests/ops/test_binary_arith.py -m smoke -q
```

The suite skips (module-level) when the TileOPs checkout or a TX81 device is absent, so the
host regression stays green on other machines.

`python3 -m tileops_tsm.runner` walks the manifest workloads instead of the hand-written
cases: it runs each selected call against the workload reference and applies the workload's
verification evidence, writing JSON and Markdown with one of `pass`, `fail`, `refused`,
`unvalidated` or `error` per case.

## Served in wave 1

- **Elementwise**: Add, Sub, Mul, Div, Maximum, Minimum, Pow (positive base), LerpScalar,
  LerpTensor, ClampScalar, ClampTensor; unary Abs, Neg, Sqrt, Rsqrt, Reciprocal, Exp, Expm1,
  Log, Log1p, Tanh, Sigmoid, SiLU, ReLU, LeakyReLU, ELU, SELU, Hardsigmoid, Hardswish,
  Hardtanh, Mish, Softplus, GELU (tanh approximation), PReLU (scalar, per-channel or shared
  last-axis weight), SiLUAndMul/GELUAndMul (tanh approximation), Sinusoidal (a build-time
  table copied by the kernel), LogicalNot/And/Or on bool inputs. ReLU-family in-place forms
  alias and return the caller's tensor. Sin, Cos and Erf run as
  `xta.unary` kinds: sin/cos use the transcendental unit (`__Sin`/`__Cos`), and
  erf runs the CRT's table implementation on the RISC-V CPU (`__Erf`, about
  16 ns/element; a 256M f16 call takes ~4 s). Both match torch within the
  dtype tolerance (f32 about 3e-7) and follow IEEE for NaN/inf. Comparisons
  Eq, Ne, Lt, Le, Gt, Ge return a bool
  tensor: the relation instruction writes a numeric 1.0/0.0 mask, the store narrows it to
  int8, and the caller sees the same one-byte storage as bool (the device probe matches
  torch on ±inf, NaN and ±0.0 for all three dtypes). Where and MaskedFillScalar compose
  that mask arithmetically (`a*m + (b - b*m)`), which is exact for a 0/1 mask;
  MaskedFillTensor is refused because the manifest fills with a 0-dim tensor and the
  vector engine cannot read a runtime scalar from a buffer lane.
- **Mamba SSD helpers**: `SSDChunkCumsum` runs the bias/softplus/clamp pipeline in one
  elementwise kernel and the chunk-local inclusive scan with the engine `cumsum` on a
  host-permuted `[B, H, C, Q]` layout. `SSDStatePassing` stages both operands chunk-major
  (`[C, B*H, N]`) so every step of its unrolled recurrence is a contiguous slab; a
  per-row column read of a row-major `[rows, chunks]` decay was a strided gather and gave
  wrong values.
- **MergeAttentionStates**: the stable fp32 formula (subtract the max, exponentiate,
  renormalize), in either LSE base; an all-`-inf` pair keeps a finite result because the
  denominator is clamped at 1.
- **Convolution (1-D/2-D/3-D)**: the device dialect has no convolution instruction wired, so
  the patch matrix is built on the host from the same device tensors (as pooling's adaptive
  windows are) and multiplied by the tiled GEMM. Each group runs its own GEMM; the patch
  matrix and the weight are zero-padded to tile-friendly extents and the result is cropped
  back, which is exact because the padded lanes add zeros. Dilation is handled by unfolding a
  dilated window and subsampling its taps.
- **Scaled RoPE**: Llama 3.1, YaRN and LongRoPE build their frequency tables on the host by
  the same formulas as `workloads/rope.py`, then run the existing rotation kernel.
  `RoPENeoxPositionIds` reads a packed `[tokens, heads, dim]` tensor with per-row positions
  and rotates only its leading `rotary_dim`. `Alibi` copies a build-time table.
  `FusedQKNormRoPE` is still refused: the fused per-head kernel mis-writes lanes once a
  block covers several rows, although RMSNorm and RoPE work separately.
- **CountNonzero**: a `!= 0` mask is reduced per row (rows and axes moved on the host) and
  the per-chunk counts are summed in int64, so a reduced span above 2^24 stays exact.
- **Rounding**: Floor, Ceil, Trunc and Round lower to one f32 -> int32 conversion with the
  matching `RND_MODE` (nearest-even, zero, +inf, -inf) plus an int32 -> f32 conversion,
  guarded by a select for `|x| >= 2^31` and NaN (both are already integral and the conversion
  would saturate). `Round` is round-half-to-even, matching torch (`T.nearbyint`, not
  `T.round`); `decimals != 0` is refused. `Remainder` and `FloorDivide` stay refused: the
  CT divider keeps about 10 mantissa bits, so a quotient near an integer can floor the wrong
  way, and their verification is exact.
- **Select**: `Where`, `MaskedFillScalar` and `NanToNum` lower to a real per-lane select
  (`xta.select` -> one `tx81.memcpy` of the false value plus one `tx81.mask_move` /
  `__MaskMove`). The mask element is nonzero for the true lane and the operation is exact
  for NaN and infinities because the unselected lane is never read. `NanToNum` chains
  three selects (`+inf`, `-inf`, NaN); it needs smaller tiles than a plain unary (several
  f32 tiles are live at once) and each select ends with a barrier, because the allocator
  may hand the mask scratch to a later DMA fill.
- **Norm**: RMSNorm, LayerNorm, GroupNorm, InstanceNorm (input statistics), FusedAddRMSNorm,
  FusedAddLayerNorm, AdaLayerNorm, AdaLayerNormZero, BatchNorm forward (training and
  inference; training updates the running statistics in place with the unbiased variance).
  The running-stat rows are validated against the documented update formula: torch_txda's
  `F.batch_norm` copies the statistics to the CPU for its in-place write, so the reference
  returns them unchanged, and the runner rebuilds the update from the reference's own batch
  mean and reciprocal standard deviation before comparing.
- **Softmax**: Softmax, LogSoftmax, LogSumExp (last axis, other axes via a layout move,
  multi-axis for LogSumExp, keepdim, dtype override, streaming for rows wider than SPM).
- **Reduction**: Sum, Mean, Amax, Amin, Prod, Var, Std, VarMean, VectorNorm (ord 1/2/inf),
  Cumsum (last axis and other axes via a layout move). Assigning `All`/`Any` on bool inputs
  is exact 0/1 arithmetic (`any = min(sum, 1)`, `all = 1 - min(n - sum, 1)`); numeric
  inputs need a truthiness comparison and are refused.
- **GEMM**: GEMM (f16/bf16, all four transpose combinations, optional bias) and BMM
  (f16/bf16), tiled over M/N with a K loop and an f32 accumulator.
- **RoPE**: neox and interleaved rotations in the 1-D and 2-D layouts; the cos/sin tables
  are built once in the input dtype and the kernel reads the rotated pair through an affine
  elementwise index.
- **Pooling**: 1-D to 3-D max and average windows with kernel/stride/padding/dilation,
  `ceil_mode`, `count_include_pad` and `divisor_override`. Padding is applied on the host
  (including the ceil-mode tail), average windows accumulate in f32 and scale by a
  per-output reciprocal table. `MaxPool{1,2}dIndices` also report the flat input index:
  with no compare-to-mask primitive, `|a - max|` is exactly zero for the maximum and
  nonzero elsewhere, so `min(|d| * BIG, 1)` gives an equality flag and
  `min(flat + flag * LARGE)` selects the first maximum in row-major window order.
  A 3-D window runs a three-axis nest over a `[1, D, H, W]` tile, which keeps the gather
  descriptor at its three strided axes. Adaptive windows have no single stride, so the
  host gathers each output position's slots into a `kmax`-wide plane (slots past the
  window read one pad plane) and the kernel runs an ordinary window over it, with the
  per-position divisor in the reciprocal table. `MeanPooling` gathers each slice's rows
  the same way and sums them in f32; ragged slices read `cu_seqlens`/`chunk_indices`
  once at call time to build that gather.
- **Quantization**: INT8 per-tensor, per-channel and per-128-token-group quantization
  (codes and scales bit-identical to the reference), and INT8 dequantization per tensor,
  per channel and per block (bit-identical). A quantizing compile enables
  `TSM_INT8_ROUND_NEAREST=1`; the kernel divides with a Newton-refined reciprocal plus a
  Dekker residual so `x / scale` rounds like an IEEE division.

## Refused today (explicit reasons in `tileops_tsm/support.py`)

- Logical/bitwise ops on numeric inputs, `all/any` on numeric inputs, `count_nonzero`,
  `argmax/argmin`: the relation op is surfaced, but these need boolean-result reduction or
  an index/select path that is not wired yet. `isnan`, `isinf` and `isfinite` are served
  (see above); Sign is served as `(x > 0) - (x < 0)` (NaN inputs yield 0 rather than NaN).
- `nan_to_num` with a non-default `posinf`/`neginf` is not exercised yet; the default
  (dtype max/min) is served.
- `masked_fill` with a 0-dim fill tensor: a runtime scalar broadcast is not available
  (`MaskedFillScalar` and `MaskedFillTensor` with a shaped value are not the manifest case;
  the scalar form is served).
- `remainder`, `floor_divide`: the CT divider is approximate, so the quotient cannot be
  floored exactly at integer boundaries (both are verified exactly).
- exact GELU: the `erf` op now exists, but the GELU builder still serves only the `tanh`
  approximation; wiring `0.5*x*(1+erf(x/sqrt(2)))` is a follow-up.
- dropout: no random source in the device dialect.
- `cumprod`: the scan engine computes sums only.
- integer dtypes for elementwise/reductions: f32 round-trip is not exact, and comparisons
  refuse integer operands rather than compare through f32.
- an operand active on the last axis and on a non-leading axis is served when the active
  leading axis is axis 0 (for example `[8, 1, 1, 512]` into `[8, 16, 512, 512]`): the
  kernel launches a third grid axis pinned to that coordinate, so each block stages a
  one-axis inner slice. Other non-contiguous shapes (for example an operand active on a
  middle axis and the last axis) are refused with code `broadcast.axes`.
- The remaining GEMM, quantization, attention, MoE, linear-attention, mamba, sampling,
  sequence-modeling, FFT and transform operators: later waves.
