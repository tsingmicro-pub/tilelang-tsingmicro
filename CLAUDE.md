# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Hard requirements

- **Formatting is mandatory.** Every newly added or modified file must pass the
  repository's pre-commit hooks before a task is reported complete. Run
  `pre-commit run --files <changed files>` (or `bash format.sh`) and fix every
  finding; never report completion while a hook still fails. The hooks are
  defined in `.pre-commit-config.yaml` (trailing whitespace/EOF, clang-format,
  ruff check/format, codespell, pymarkdown) and are the single source of truth
  for formatting — do not hand-format to a different style.

## What this repository is

TileLang is a Python-embedded DSL and compiler for high-performance GPU/NPU/CPU
kernels (GEMM, FlashAttention, MoE, quantized kernels, and similar). Kernels are
written with `tilelang.language` and lowered by a backend-owned pass pipeline
over TVM's TIRX IR, then split into host and device code and executed through a
shared JIT adapter. TVM is vendored at `3rdparty/tvm` and exposed as both `tvm`
and `tilelang.tvm`; always use the vendored copy, not a separately installed TVM.

Backends: CUDA (primary), ROCm/HIP, Huawei Ascend 950, Apple Metal, LLVM CPU,
CuTeDSL (CUDA variant), and WebGPU. The backend design is documented in
`tilelang/backend/README.md`; read it before touching backend registration,
pass ordering, or codegen dispatch.

This checkout is a clean upstream `tile-ai/tilelang` tree; do not assume
out-of-tree backend patches exist here.

## Build and install

```bash
# Standard build/install
pip install .

# Editable development install
pip install -r requirements-dev.txt
pip install -e . --no-build-isolation -v

# Fastest C++ iteration: drive CMake directly, import via PYTHONPATH
cmake -S . -B build
cmake --build build -j$(nproc)
export PYTHONPATH=$(pwd):$PYTHONPATH
```

Common CMake options: `-DUSE_CUDA=ON|OFF`, `-DUSE_ROCM=ON|OFF` (default ON on
Linux), `-DUSE_ASCEND=ON|OFF` (default ON on Linux), `-DUSE_METAL=ON` (macOS),
`-DUSE_LLVM=ON`, `-DCMAKE_BUILD_TYPE=Debug`, `-DNO_VERSION_LABEL=ON`.

When Python runs from the repo root, `tilelang/env.py` detects the development
checkout and loads native libraries from `build/lib` and `build/tvm`; the log
line `Loading tilelang libs from dev root: <repo>/build` confirms this. A C++
change is not visible until the native library is rebuilt.

## Tests

```bash
python -m pytest testing/python -x
python -m pytest testing/python/language/test_tilelang_language_copy.py -x
python -m pytest testing/python/language/test_tilelang_language_copy.py -x -k "case_name"
python -m pytest testing/ascend -m "pto or cpu"        # Ascend backend suite
python -m pytest ../examples                           # example-level tests (from testing/)
```

- Most tests need a GPU; the backend is inferred from the environment.
- Tests marked `perf` are skipped by default. Add `--run-perf` to include them.
- `testing/conftest.py` inserts the repository root on `sys.path`, so tests
  always import the in-tree `tilelang` even if one is installed in site-packages.
- Useful markers: `gpu`, `cuda`, `rocm`, `metal`, `llvm`, `cpu`, `pto`,
  `multi_gpu`, `slow`, `perf`.
- `testing/ascend` is skipped wholesale when the build has no Ascend backend.
- CI runs CUDA/ROCm like `pytest --maxfail=3 --numprocesses=8 ./python` from
  `testing/`; `pytest-xdist` is available.
- Follow `docs/developer_guide/testing_style.md`: extend existing tests with the
  smallest regression case before adding a new file.

## Lint and format

```bash
bash format.sh                         # changed files vs merge base + worktree
bash format.sh --files path/to/file... # specific files
bash format.sh --all
pre-commit run --all-files             # full lint (ruff, clang-format, codespell, pymarkdown)
python3 maint/scripts/audit_cpp_api_style.py   # advisory C++ API style audit
```

Pre-commit excludes `build/` and `3rdparty/`. Markdown uses dash bullets and ATX
headings; C++ APIs follow `docs/developer_guide/cpp_style.md`.

## Architecture

### Frontend and IR

- `tilelang/language/` is the backend-neutral language surface: kernel frames,
  loops, allocation, `T.copy`, `T.gemm`, reductions, atomics, and the AST parser.
  `tilelang/language/common.py` plus `tilelang/language/ast`, `parser`, and
  `eager` implement construction of TIRX `PrimFunc`s (both decorator/parser and
  eager/JIT styles).
- `tilelang.language` is a facade over the **CUDA** dialect: common surface plus
  CUDA extensions. Other dialects are selected statically by import path:
  `import tilelang.cuda.language as T`, `tilelang.rocm.language`,
  `tilelang.metal.language`, and so on. Dialect choice is not a mutable global.
- IR is TVM TIRX (`tvm.tirx`), with tile-level ops, `SBlock`/`For`/`Buffer`, and
  annotations consumed by layout inference. Python pass wrappers are in
  `tilelang/transform/`; the C++ implementations are in `src/transform/` and
  per-backend `src/<backend>/transform/`. Layout machinery lives in
  `tilelang/layout/` and `src/layout/`.

### Backend model

Each target backend is a compiler vertical slice:

- `tilelang/<backend>/backend.py` publishes a `BackendModule` manifest through
  `register_backend()` (target kinds, pipeline, host/device codegen, execution
  compatibility, callbacks). Registration happens at package import.
- `tilelang/<backend>/pipeline.py` owns the complete, ordered lowering sequence
  for that backend. Shared helpers are in `tilelang/backend/pass_pipeline/`.
- `tilelang/<backend>/language/`, `op/`, `intrinsics/`, `transform/`, and
  `codegen.py` hold backend-specific surface and lowering.
- Native counterparts live under `src/<backend>/` (`op/`, `transform/`,
  `codegen/`, `stubs/`); shared native code is under `src/backend/common/`.
  Shared C-like source emission uses
  `src/backend/common/codegen/codegen_c_base.h`.
- `src/tl_templates/` contains device-side CUDA/HIP templates and intrinsics.

`tilelang/backend/module.py` defines `BackendModule`, `BackendContext`, and
`create_backend_context()`. Context is resolved once per compilation and carries
the normalized target, host target, selected backend manifest, and selected
execution backend. Do not re-resolve target/backend state later in the pipeline.

Ownership rules (from `tilelang/backend/README.md`): keep `tilelang/engine/`
free of target-specific pass ordering and codegen dispatch; put backend pass
order in that backend's `pipeline.py`; share pipelines only by explicit
reference (CuTeDSL reuses the CUDA pipeline this way).

### Compilation flow

`tilelang/engine/lower.py` is the core:

1. `PreLowerSemanticCheck(mod)` — backend-independent semantic validation.
2. `context.lower(mod)` — the selected backend pipeline.
3. Split into host and device modules by calling convention
   (`Filter` on host/device predicates).
4. `device_codegen*` → `context.codegen_device(...)`; then
   `host_codegen` → `context.preprocess_host_codegen(...)` →
   `context.codegen_host(...)`.

JIT entry points live in `tilelang/jit/`; execution adapters are in
`tilelang/jit/adapter/` (`tvm_ffi`, `nvrtc`, `cython`, `torch`, `cutedsl`,
`pto`). Target backends declare which adapters can consume their output; they do
not implement JIT/runtime themselves.

### Compiler configuration

Pass options are `tl.*` keys in `tilelang/transform/pass_config.py`
(`PassConfigKey`), e.g. `tl.disable_warp_specialized`,
`tl.enable_dump_ir`, `tl.layout_visualization_enable`, `tl.cpu_parallel`.
Passing `PassContext(config={...})` or `@tilelang.jit(pass_configs=...)` controls
them. Debug tooling includes IR dump, pass diff/timing, layout visualization,
and `T.print`; docs are under `docs/compiler_internals/` and
`docs/runtime_internals/`.

## Contribution conventions

- Repository skills under `.agents/skills/` encode the expected workflows:
  `tilelang-build` (build/test), `tilelang-backend` (add or review a backend),
  `tilelang-dev-guide` (C++ style and test coverage), `tilelang-layout`,
  `tilelang-semantic` (validation passes), `tilelang-simplification`,
  `tilelang-submit-pr`, `tilelang-tvm-ir` (ObjectRef/NodeRef APIs), and
  `tilelang-ascend`. Load the relevant one before starting that kind of work.
- PR titles use a bracketed component tag, e.g.
  `[CI] Skip backend tests for documentation-only PRs`.
- AI-assisted contributions: before opening a PR or changing its title, show the
  exact proposed title and get the contributor's confirmation; verify the full
  diff and every reported validation result. Keep independent fixes, features,
  and cleanups in separate PRs.
- Do not silently skip tests or report unverified results. If a backend or
  toolchain is unavailable, say which validation did not run.
