# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Compile a TX81 MLIR kernel to a linked RISC-V ELF.

Dialect lowering (``xta`` → ``tx81`` → LLVM dialect) runs in-process through
``tilelang_tsm_exchange.run_mlir_pipeline``. Stock ``mlir-opt`` then converts
func/arith/scf to LLVM IR form, ``mlir-translate`` emits LLVM IR, clang
cross-compiles it, and the Xuantie GCC links the CRT.

The CRT is vendored under ``tilelang/tsingmicro/crt`` and built by the CMake
build (the ``vr`` target), so kernel compilation only links the archive.

Environment (no local default paths are baked in):

- ``LLVM_SYSPATH`` (required): LLVM/MLIR 22 installation root.
- ``TX8_DEPS_ROOT`` (required): TX81 deps tree with ``rcs1fw-rtt``; the
  newest Xuantie GCC SDK (by ``-V<version>``) is discovered below it.
- ``TX81_XUANTIE_DIR`` (optional): explicit Xuantie SDK override.
- ``TSM_OPT`` (optional): if set, use the ``tsm-opt`` CLI for dialect
  lowering instead of the in-process pipeline (debug/FileCheck fallback).
- ``TILELANG_TOOLCHAIN_TIMEOUT`` (optional): seconds allowed for one external
  tool invocation (default 120); a timeout raises an actionable error instead
  of hanging the JIT.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# RISC-V ISA/ABI used for both the clang object and the Xuantie link.
_TARGET_MARCH = "rv64imfdc"
_TARGET_MABI = "lp64d"

# Intermediate text files kept with the final ELF so the JIT cache records
# the inspectable lowering stages. ``kernel.mlir`` is the xta input and is also
# cached as the kernel source by the JIT layer; ``tx81.mlir`` is the pure tx81
# dialect after ``--xta-to-tx81``; ``llvm.mlir`` and ``kernel.ll`` are the LLVM
# stages. The post-``--tx81-to-llvm`` module is only a temporary input to
# mlir-opt and is not retained; pass ``workdir=`` or use
# ``--mlir-print-ir-after-all`` when it needs inspection.
_INTERMEDIATE_FILES = (
    "kernel.mlir",
    "tx81.mlir",
    "llvm.mlir",
    "kernel.ll",
)


@dataclass(frozen=True)
class KernelArtifact:
    """One compiled TX81 kernel and its text intermediates."""

    elf: bytes
    intermediates: dict[str, str]


def _required_env_dir(variable: str, description: str) -> Path:
    """Return the directory named by *variable*, or fail with an actionable error."""

    value = os.environ.get(variable)
    if not value:
        raise RuntimeError(f"{variable} is not set; export {variable} to the {description}")
    path = Path(value).expanduser()
    if not path.is_dir():
        raise RuntimeError(f"{variable}={path} is not a directory")
    return path


def _llvm_syspath() -> Path:
    return _required_env_dir("LLVM_SYSPATH", "LLVM/MLIR 22 installation")


def _tx8_deps_root() -> Path:
    return _required_env_dir("TX8_DEPS_ROOT", "TX81 deps tree")


def _tsm_opt_cli() -> Path | None:
    """Return the optional ``tsm-opt`` override, or ``None`` for in-process."""

    explicit = os.environ.get("TSM_OPT")
    if not explicit:
        return None
    path = Path(explicit).expanduser()
    if not path.is_file():
        raise RuntimeError(f"TSM_OPT={path} is not a file")
    return path


def _run_dialect_passes(mlir_text: str, passes: tuple[str, ...]) -> str:
    """Lower dialect IR with the in-process pipeline (or ``TSM_OPT`` CLI).

    *passes* must be ``tsm-opt`` argv strings from ``device_passes()`` (or a
    contiguous slice of that tuple when splitting before ``--tx81-to-llvm``).
    The in-process runner and the CLI path receive the same strings; dialect
    and pass registration are shared in C++ (``mlir::tsm::registerAll*``).
    """

    tsm_opt = _tsm_opt_cli()
    if tsm_opt is None:
        from tilelang.tsingmicro.emit import run_mlir_pipeline

        return run_mlir_pipeline(mlir_text, list(passes))

    tmp = Path(tempfile.mkdtemp(prefix="tx81-tsm-opt-"))
    try:
        src = tmp / "input.mlir"
        out = tmp / "output.mlir"
        src.write_text(mlir_text)
        _run([str(tsm_opt), str(src), *passes, "-o", str(out)])
        return out.read_text()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _sdk_version(path: Path) -> tuple[int, ...]:
    """Return the numeric suffix of an Xuantie SDK directory name.

    Names look like ``Xuantie-900-gcc-elf-newlib-x86_64-V2.10.2``. Comparing
    the names as strings orders V2.10.2 before V2.8.0, so the versions are
    parsed into integer tuples instead.
    """

    match = re.search(r"-V(\d+(?:\.\d+)*)$", path.name)
    if not match:
        return ()
    return tuple(int(part) for part in match.group(1).split("."))


def _xuantie_dir() -> Path:
    explicit = os.environ.get("TX81_XUANTIE_DIR")
    if explicit:
        path = Path(explicit).expanduser()
        if not (path / "bin" / "riscv64-unknown-elf-gcc").is_file():
            raise RuntimeError(f"TX81_XUANTIE_DIR={path} does not contain bin/riscv64-unknown-elf-gcc")
        return path
    root = _tx8_deps_root()
    candidates = [sdk for sdk in root.glob("**/Xuantie-*") if (sdk / "bin" / "riscv64-unknown-elf-gcc").is_file()]
    if not candidates:
        raise RuntimeError(f"cannot find the Xuantie GCC SDK under {root}; set TX81_XUANTIE_DIR to override")
    versioned = [(version, sdk) for sdk in candidates if (version := _sdk_version(sdk))]
    if not versioned:
        raise RuntimeError(f"cannot parse the Xuantie GCC SDK version under {root}; set TX81_XUANTIE_DIR to override")
    return max(versioned)[1]


def _gcc_library_dirs(gcc: Path, march: str, mabi: str) -> list[Path]:
    """Resolve the libc/libgcc link directories from GCC's own multilib.

    Xuantie SDK releases use different multilib directory names (for example
    V2.10.2 has no ``rv64imfdc/lp64d``), so ask the compiler which ``libc.a``
    and ``libgcc.a`` it would use instead of building those paths by hand.
    """

    directories: list[Path] = []
    timeout = _toolchain_timeout()
    for library in ("libc.a", "libgcc.a"):
        try:
            completed = subprocess.run(
                [str(gcc), f"-march={march}", f"-mabi={mabi}", f"-print-file-name={library}"],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"command timed out after {timeout:g}s: {gcc} -print-file-name={library}") from exc
        resolved = Path(completed.stdout.strip())
        if completed.returncode != 0 or not resolved.is_absolute() or not resolved.is_file():
            raise RuntimeError(
                f"cannot resolve {library} with {gcc} (-march={march} -mabi={mabi}); check the Xuantie SDK installation under TX8_DEPS_ROOT"
            )
        directory = resolved.parent.resolve()
        if directory not in directories:
            directories.append(directory)
    return directories


def _libvr_dir() -> Path:
    """Return the build directory that holds the CMake-built ``libvr.a``."""

    package_dir = Path(__file__).resolve().parents[1]
    candidates = [
        ROOT / "build-tsm-opt" / "crt" / "lib",
        ROOT / "build" / "tsingmicro" / "crt" / "lib",
        package_dir / "lib",
    ]
    for candidate in candidates:
        if (candidate / "libvr.a").is_file():
            return candidate
    searched = ", ".join(str(candidate) for candidate in candidates)
    raise RuntimeError(f"TX81 CRT is not built; run ./build_tsm_mlir.sh (full build, CMake target `vr`); searched: {searched}")


def _toolchain_timeout() -> float:
    """Timeout for one external tool invocation (``TILELANG_TOOLCHAIN_TIMEOUT``)."""

    value = os.environ.get("TILELANG_TOOLCHAIN_TIMEOUT", "120")
    try:
        timeout = float(value)
    except ValueError:
        raise RuntimeError(f"TILELANG_TOOLCHAIN_TIMEOUT={value!r} is not a number") from None
    if timeout <= 0:
        raise RuntimeError(f"TILELANG_TOOLCHAIN_TIMEOUT={value!r} must be positive")
    return timeout


def _run(cmd: list[str], *, cwd: Path | None = None) -> None:
    timeout = _toolchain_timeout()
    try:
        completed = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"command timed out after {timeout:g}s: " + " ".join(cmd)) from exc
    if completed.returncode != 0:
        raise RuntimeError("command failed: " + " ".join(cmd) + "\n" + completed.stderr)


def compile_kernel(
    mlir_text: str,
    kernel_name: str,
    *,
    passes: tuple[str, ...] = ("--tx81-to-llvm",),
    workdir: Path | None = None,
) -> bytes:
    """Compile *mlir_text* and return the linked TX81 ELF bytes."""

    return compile_kernel_artifact(mlir_text, kernel_name, passes=passes, workdir=workdir).elf


def compile_kernel_artifact(
    mlir_text: str,
    kernel_name: str,
    *,
    passes: tuple[str, ...] = ("--tx81-to-llvm",),
    workdir: Path | None = None,
) -> KernelArtifact:
    """Compile *mlir_text* and return the ELF plus its text intermediates."""

    llvm = _llvm_syspath()
    for tool in (llvm / "bin" / "mlir-opt", llvm / "bin" / "mlir-translate", llvm / "bin" / "clang++"):
        if not tool.is_file():
            raise RuntimeError(f"missing tool: {tool}")

    xuantie = _xuantie_dir()
    gcc = xuantie / "bin" / "riscv64-unknown-elf-gcc"
    tx8_lib = _tx8_deps_root() / "rcs1fw-rtt" / "lib"
    libvr = _libvr_dir()
    for path in (gcc, libvr / "libvr.a", tx8_lib / "libinstr_rcs1.a"):
        if not path.exists():
            raise RuntimeError(f"missing TX81 toolchain component: {path}")
    library_dirs = _gcc_library_dirs(gcc, _TARGET_MARCH, _TARGET_MABI)

    tmp = Path(tempfile.mkdtemp(prefix=f"tx81-{kernel_name}-")) if workdir is None else workdir
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        src = tmp / "kernel.mlir"
        tx81 = tmp / "tx81.mlir"
        tx81_llvm = tmp / "tx81-llvm.mlir"
        llvm_mlir = tmp / "llvm.mlir"
        llvm_ir = tmp / "kernel.ll"
        obj = tmp / "kernel.o"
        elf = tmp / "kernel.so"
        src.write_text(mlir_text)

        # Keep the pure tx81 dialect separate from the LLVM conversion. The
        # first dialect run covers every pass before --tx81-to-llvm; the
        # second lowers that module and resolves the CRT calls.
        split = next(
            (index for index, value in enumerate(passes) if value == "--tx81-to-llvm" or value.startswith("--tx81-to-llvm=")),
            None,
        )
        if split is not None and split > 0:
            tx81.write_text(_run_dialect_passes(mlir_text, passes[:split]))
            tx81_llvm.write_text(_run_dialect_passes(tx81.read_text(), passes[split:]))
            lowered = tx81_llvm
        elif split == 0:
            tx81_llvm.write_text(_run_dialect_passes(mlir_text, passes))
            lowered = tx81_llvm
        else:
            tx81.write_text(_run_dialect_passes(mlir_text, passes))
            lowered = tx81
        _run(
            [
                str(llvm / "bin" / "mlir-opt"),
                str(lowered),
                # A run-time `xta.loop` became `scf.for`; unroll that to a CFG
                # and then to LLVM branches. Both passes are no-ops on a fully
                # static kernel.
                "--convert-scf-to-cf",
                "--convert-func-to-llvm",
                "--convert-arith-to-llvm",
                "--convert-cf-to-llvm",
                "--reconcile-unrealized-casts",
                "-o",
                str(llvm_mlir),
            ]
        )
        _run(
            [
                str(llvm / "bin" / "mlir-translate"),
                str(llvm_mlir),
                "--mlir-to-llvmir",
                "-o",
                str(llvm_ir),
            ]
        )
        _run(
            [
                str(llvm / "bin" / "clang++"),
                str(llvm_ir),
                "--target=riscv64-unknown-elf",
                f"-march={_TARGET_MARCH}",
                "-O2",
                "-c",
                "-fPIC",
                "-Wno-override-module",
                "-o",
                str(obj),
            ]
        )
        _run(
            [
                str(gcc),
                "-shared",
                f"-march={_TARGET_MARCH}",
                "-O2",
                "-nostartfiles",
                "-Wl,--allow-shlib-undefined",
                f"-mabi={_TARGET_MABI}",
                "-Wl,--no-dynamic-linker",
                str(obj),
                f"-L{libvr}",
                *[f"-L{directory}" for directory in library_dirs],
                f"-L{tx8_lib}",
                "-Wl,--start-group",
                "-lcommon_util",
                "-linstr_rcs1",
                "-llibc_stub",
                "-lvr",
                "-Wl,--end-group",
                "-lm",
                "-Wl,--gc-sections",
                "-Wl,--unique=.rodata.name",
                "-lc",
                "-lgcc",
                "-o",
                str(elf),
            ]
        )
        intermediates = {name: (tmp / name).read_text() for name in _INTERMEDIATE_FILES if (tmp / name).is_file()}
        return KernelArtifact(elf=elf.read_bytes(), intermediates=intermediates)
    finally:
        if workdir is None:
            shutil.rmtree(tmp, ignore_errors=True)
