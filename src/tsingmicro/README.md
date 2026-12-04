# Tsm Interface MLIR Layer

This directory holds `xta` (X-form Tensor Accelerator), the backend-neutral
TSM MLIR dialect, and, in later stages, the C++ builder, pybind module,
and shared pass pipeline.

## Current Status

T0 skeleton:

- `dialect/XtaDialect.td` defines the dialect, attributes, and base classes.
- `dialect/XtaOps.td` defines the current operations: `program_id`,
  `alloc`, `copy`, `fill`, `elementwise`, `unary`, and `sync`.
- `dialect/XtaAttrs.td` defines memory space, broadcast, elementwise, unary,
  epilogue, and layout attributes.
- `builder/TileBuilder.{h,cpp}` owns the context, module, and function and
  exposes typed construction methods plus `verify_and_print` and
  `run_pipeline`. Kernel parameters are added as `func.func` arguments:
  `buffer_param` turns a TIR global buffer into a memref argument, and
  `scalar_param` adds a scalar argument. Parameters are numbered in insertion
  order, so a TIR-to-`xta` emitter can bind `func.params` entries by index.
- The Python-side `tilelang/tsingmicro/emit/emitter.py` consumes a T1 TIRX
  `PrimFunc` and emits this dialect for parameters, allocations, whole-buffer
  copy/fill, elementwise and unary parallel loops, sync, and block program ids.
- `python/TsmIR.cpp` exposes the builder as the `tilelang_tsm_exchange` Python
  module.
- `test/XtaDialectTest.cpp` builds a module, verifies it, and prints it.

The directory is part of the main TileLang CMake build behind
`TSM_USE_MLIR`; the `tilelang.tsingmicro.emit` import path loads the native module.

## One-Click Build

From the repository root:

```bash
./build_tsm_mlir.sh                # full build (default)
./build_tsm_mlir.sh --test         # full build + T0 tests
./build_tsm_mlir.sh --editable     # full build + editable install
./build_tsm_mlir.sh --whl --test   # wheel + wheel import verification
./build_tsm_mlir.sh --check-only   # verify LLVM/MLIR paths
```

## One-Click Tests

```bash
./run_tsm_mlir_tests.sh              # project host suites + cases + summary
./run_tsm_mlir_tests.sh --no-cases   # summary only
./run_tsm_mlir_tests.sh --cases      # include cases with --scope all
./run_tsm_mlir_tests.sh --build      # build/install, then test
./run_tsm_mlir_tests.sh --scope all  # every discovered testing/ suite
./run_tsm_mlir_tests.sh --include-cuda  # run CUDA cases even without CUDA
./run_tsm_mlir_tests.sh --list       # show discovered suites
```

By default the project scope prints every executed case with `PASS`, `SKIP`, or
`ENV`. When CUDA is unavailable, CUDA and CuTeDSL cases are filtered out
automatically; `--include-cuda` overrides that. New `test_*.py` files under the
project roots are picked up automatically.

## Main Build Integration

The main TileLang CMake build has an optional `TSM_USE_MLIR` switch. It builds the
MLIR layer as a separate shared library, leaves `libtilelang.so` free of
MLIR/LLVM, and installs the module under `tilelang/lib`.

```bash
cmake -S . -B build \
  -DTSM_USE_MLIR=ON \
  -DUSE_CUDA=OFF -DUSE_ROCM=OFF -DUSE_ASCEND=OFF -DUSE_LLVM=OFF \
  -DMLIR_DIR=<llvm>/lib/cmake/mlir \
  -DLLVM_DIR=<llvm>/lib/cmake/llvm \
  -Dpybind11_DIR="$(python3 -m pybind11 --cmakedir)"
cmake --build build -j "$(nproc)"
```

`build_tsm_mlir.sh` uses these backend-off flags by default for the main
build. Override `EXTRA_CMAKE_ARGS` to enable a backend.

The development build places the module in `build/lib`; the install step places
it in `tilelang/lib`. The loader searches both locations.

Wheels target the build interpreter (`cp310` today) because the pybind module
is not a stable-ABI extension. The MLIR C++ sources are excluded from the wheel
and kept in the sdist.

## Standalone Build

The standalone build uses an installed LLVM/MLIR tree, for example the LLVM 22
toolchain used by the TX81 work:

```bash
cmake -G Ninja -S src/tsingmicro -B /tmp/tlbuild \
  -DMLIR_DIR=<llvm>/lib/cmake/mlir \
  -DLLVM_DIR=<llvm>/lib/cmake/llvm \
  -Dpybind11_DIR="$(python3 -m pybind11 --cmakedir)" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/tlbuild -j "$(nproc)"
/tmp/tlbuild/test/xta-dialect-test
```

## Python Test

```bash
TSM_MLIR_LIB=/tmp/tlbuild/python/tilelang_tsm_exchange.cpython-310-x86_64-linux-gnu.so \
  python3 -m pytest testing/python/tsingmicro/test_dialect_t0.py -q
```

The main-package import path works without a full compiler build:

```bash
TSM_MLIR_ONLY=1 \
TSM_MLIR_LIB=/tmp/tlbuild/python/tilelang_tsm_exchange.cpython-310-x86_64-linux-gnu.so \
PYTHONPATH=. python3 -c "from tilelang.tsingmicro.emit import TileBuilder"
```

Expected output is a module containing `xta.program_id`, `xta.alloc`,
`xta.copy`, and `xta.sync`, followed by a zero exit code.

## Notes

- Enum attributes currently print their underlying integer value in operation
  attributes. A dedicated assembly format can be added when the attribute
  surface stabilizes.
- The dialect is backend-neutral. TX81-specific encodings belong in the TX81
  lowering, not in this directory.

## License

This `xta` interface layer is part of TileLang and uses the MIT License; see
the repository root [`LICENSE`](../../LICENSE). The TX81 CRT, ODS, and
conversion sources that TsingMicro provides for TileLang are also MIT; see
[`tilelang/tsingmicro/LICENSE`](../../tilelang/tsingmicro/LICENSE).
