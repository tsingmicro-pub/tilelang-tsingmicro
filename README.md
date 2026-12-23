<img src="./images/logo-row.svg" alt="TileLang logo" />

<div align="center">

# TileLang for TsingMicro TX81

High-performance TileLang kernels on TsingMicro TX81 CGRA NPUs —
Pythonic tile programming, native MLIR lowering, and JIT through `torch_txda`.

[TX81 Guide](./tilelang/tsingmicro/README.md) ·
[Upstream TileLang](https://github.com/tile-ai/tilelang) ·
[Documentation](https://tilelang.com/) ·
[Discord](https://discord.gg/TUrHyJnKPG)

</div>

## Why this repository

[TileLang](https://github.com/tile-ai/tilelang) is a Python-embedded DSL for
GPU/NPU/CPU kernels. This tree adds a first-class **TsingMicro TX81** backend
so the same TileLang programming model can target TX81 hardware:

- Write kernels with `tilelang.language` (and TX81 dialect helpers when needed)
- Lower through a TileLang-owned MLIR path to TX81 instructions and a RISC-V ELF
- Load and launch with the `txda` JIT adapter on top of `torch_txda`

It is intended as the public window for **TileLang × TX81**: how to build, what
is supported today, and where to dig deeper.

## Latest news

- **2026-12-04 — TX81 backend:** Native MLIR lowering and `txda` JIT for
  TsingMicro TX81. Supported surfaces include copy/fill, elementwise and unary
  ops, reduce / atomic / scan, GEMM with blocked prepack, and SPM allocation.
  Details: [TX81 guide](./tilelang/tsingmicro/README.md).

## What works today

| Area | Status |
| --- | --- |
| Copy / fill (global ↔ shared) | Available |
| Elementwise and unary (f16 / bf16 / f32; integer via f32 policy) | Available |
| Reduce, cumsum / scan, atomics | Available |
| GEMM + blocked weight prepack | Available |
| SPM bump allocation and capacity checks | Available |
| JIT (`target="tx81"`, `execution_backend="txda"`) | Available |
| TileOPs via `tileops_tsm` (`target="tsm"`) | Available (see [TileOPs on TX81](#tileops-on-tx81-tileops_tsm)) |

Hardware: Linux hosts with TX81 devices and the TXDA runtime. See the
[TX81 guide](./tilelang/tsingmicro/README.md) for op-level notes and known
limits (for example integer elementwise precision and SPM capacity).

## Requirements

- Python 3.10+
- TX81 dependency tree (`TX8_DEPS_ROOT`), including LLVM / MLIR 22 and the
  Xuantie toolchain
- `torch_txda` — the PyTorch plugin layer for TX81 (tensors on `device="txda"`,
  device APIs, and runtime launch) — plus a visible TX81 device
  (`TXDA_VISIBLE_DEVICES`)

CUDA / ROCm / Ascend are not required for the TX81-focused build. The default
TX81 build turns those backends off.

## Build

Set the TX81 toolchain environment first (`BASE_PATH` is the directory that
contains `tx81_deps` and `llvm-22`):

```bash
BASE_PATH=/path/to/deps_root
export TX8_DEPS_ROOT=$BASE_PATH/tx81_deps
export LLVM_SYSPATH=$BASE_PATH/llvm-22
export LLVM_BINARY_DIR=${LLVM_SYSPATH}/bin
export PYTHONPATH=${LLVM_SYSPATH}/python_packages/mlir_core:$PYTHONPATH
```

Recommended: build a wheel from source, then install it. Dialect lowering for
JIT runs **in-process** inside the wheel's `tilelang_tsm_exchange` extension;
the optional `tsm-opt` binary is only for FileCheck / debug (set `TSM_OPT` to
force the CLI path).

```bash
./build_tsm_mlir.sh --whl
python -m pip install dist/tilelang-*.whl
```

Verify from a directory **outside** this checkout (so the install is not
shadowed by a local `build/`):

```bash
cd /tmp
python -c "import tilelang; print(tilelang.__version__)"
```

Other useful variants:

```bash
./build_tsm_mlir.sh                 # full build (includes tsm-opt for FileCheck)
./build_tsm_mlir.sh --whl --test    # wheel + import verification
```

Deep dive: [TX81 guide — Build](./tilelang/tsingmicro/README.md#build).

## Quick start (TX81)

Minimal elementwise add on device `txda`. Requires the installed wheel,
`torch_txda`, the TX81 toolchain env above, and a usable TX81 device.
```python
import torch
import torch_txda  # noqa: F401
import tilelang
import tilelang.language as T


@T.prim_func
def add_kernel(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        for i in T.Parallel(16):
            C[i] = A[i] + B[i]


kernel = tilelang.compile(add_kernel, target="tx81", execution_backend="txda")

a = torch.arange(16, dtype=torch.float32, device="txda")
b = torch.full((16,), 10.0, dtype=torch.float32, device="txda")
c = torch.zeros(16, dtype=torch.float32, device="txda")
kernel(a, b, c)
torch.txda.synchronize()
assert torch.equal(c.cpu(), (a + b).cpu())
print("TX81 elementwise add passed.")
```

When a TX81 device is available, the TX81 detector may also select the target
automatically; prefer an explicit `target="tx81"` for scripts and CI.

More patterns: GEMM builders under `tilelang/tsingmicro/kernels/`, and the
device/host suites under `testing/python/tsingmicro/`.

## TileOPs on TX81 (`tileops_tsm`)

Operator usage follows the official
[TileOPs](https://github.com/tile-ai/TileOPs) API. Shapes and dtypes are
inferred at call time from the tensors you pass:

```python
from tileops.gemm import GEMMFwdOp

gemm = GEMMFwdOp()  # shapes and dtype are inferred at call time
c = gemm(a, b)  # a, b on device="txda"
```

This repository adds the TX81 backend as TileOPs target `tsm` via
`tileops_tsm`. Once that target is published, the same TileOPs ops above
lower through TileLang on TX81 instead of falling back to CUDA in-tree
kernels.

### TX81 one-time setup

1. Build / install this tree (`torch_txda`, TX81 toolchain env above).
2. TileOPs checkout: sibling `../TileOPs`, or `export TILEOPS_ROOT=...`.
3. Put this repo on `PYTHONPATH`, then publish the `tsm` target once per
   process (any Python version — not a 3.10-only quirk):

```python
import torch_txda  # noqa: F401
import tileops_tsm

tileops_tsm.register()
```

After that, use TileOPs exactly as upstream documents (`GEMMFwdOp`,
`RMSNormFwdOp`, …) with tensors on `device="txda"`.

Runnable sample:
[`examples/tileops_tsm/quickstart.py`](./examples/tileops_tsm/quickstart.py)
(RMSNorm + Softmax).

```bash
export TILEOPS_ROOT=/path/to/TileOPs   # if not a sibling checkout
export TXDA_VISIBLE_DEVICES=26
python3 examples/tileops_tsm/quickstart.py
```

### What is served / how to validate

- Support matrix: `python -c "import tileops_tsm as t; t.register(); from tileops_tsm.support import matrix; print(matrix())"`
- Workload runner: `python -m tileops_tsm --family elementwise,norm`
- Device regressions: `testing/tileops_tsm/`
- Op status notes:
  [tileops_tsm task list](./docs/compiler_internals/tileops_tsm_tasklist.md)

## Tests

```bash
# Project TX81 suites (tsingmicro + tileops_tsm + …)
./run_tsm_mlir_tests.sh

# TX81 dialect / emitter suite only
./run_tsm_mlir_tests.sh --suite testing/python/tsingmicro

# Pin a device
./run_tsm_mlir_tests.sh --suite testing/python/tsingmicro --txda-device 26
```

## Architecture (short)

![TileLang × TsingMicro TX81 software architecture](./images/tx81-architecture.png)

```text
TileLang / TIRX
    -> xta  (backend-neutral tile MLIR)
    -> tx81 (TX81 instruction dialect + CRT)
    -> LLVM / RISC-V ELF
    -> Kuiper load via torch_txda (txda adapter)
```

- Dialect and builder: `src/tsingmicro/`
- TX81 ODS, lowering, CRT, and Python backend: `tilelang/tsingmicro/`
- JIT adapter: `tilelang/jit/adapter/txda/`

## Relation to upstream TileLang

This repository tracks [tile-ai/tilelang](https://github.com/tile-ai/tilelang)
and carries the TX81 backend integration. Upstream remains the home for CUDA,
ROCm, Metal, Ascend, and the general language docs. Use this tree when you need
TX81; contribute general TileLang changes upstream when they are not
TX81-specific.

## License

- Repository: [MIT](./LICENSE) (TileLang)
- TX81 CRT, ODS, and conversion materials provided for TileLang:
  [MIT](./tilelang/tsingmicro/LICENSE) —
  Copyright (c) 2026 TsingMicro Tech. All rights reserved.

## Acknowledgments

TileLang is developed by the Tile-AI community on top of
[Apache TVM](https://github.com/apache/tvm). The TX81 backend materials in this
tree are provided by TsingMicro for TileLang.
