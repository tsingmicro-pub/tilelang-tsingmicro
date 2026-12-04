"""Disk cache for TX81 kernels.

The TX81 artifact is a RISC-V ELF produced by the in-process dialect pipeline
plus the LLVM/Xuantie link steps. Cache entries keep the emitted ``xta`` MLIR,
the ``tx81``/LLVM IR stages, the ELF, and the kernel parameters under
``~/.tilelang/cache``. The cache key includes the TX81 Python sources, the
``tilelang_tsm_exchange`` native library, and the toolchain archives, so
rebuilding the extension, the CRT, or the emitter invalidates old entries.
"""

from __future__ import annotations

import functools
import os
from hashlib import sha256
from pathlib import Path

from tilelang.cache.kernel_cache import KernelCache

_DEPS_LIBS = ("libcommon_util.a", "libinstr_rcs1.a", "liblibc_stub.a")
_LLVM_TOOLS = ("mlir-opt", "mlir-translate", "clang++")
_INTERMEDIATE_FILES = ("tx81.mlir", "llvm.mlir", "kernel.ll")


def _content_hash(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return KernelCache._hash_file(str(path))
    except OSError:
        return None


def _python_source_hash() -> str:
    import tilelang

    root = Path(tilelang.__file__).resolve().parent
    files = sorted(root.glob("tsingmicro/**/*.py")) + sorted(root.glob("jit/adapter/txda/*.py"))
    digest = sha256()
    for path in files:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _llvm_tool_stamp(llvm: Path) -> dict[str, list[int] | None]:
    """Identify the LLVM tools by size/mtime; hashing them is too expensive."""

    stamps: dict[str, list[int] | None] = {}
    for name in _LLVM_TOOLS:
        path = llvm / "bin" / name
        try:
            stat = path.stat()
        except OSError:
            stamps[name] = None
            continue
        stamps[name] = [stat.st_size, stat.st_mtime_ns]
    return stamps


@functools.cache
def _toolchain_stamp() -> dict[str, object]:
    from tilelang.tsingmicro import compile as tx_compile

    entries: dict[str, object] = {"python": _python_source_hash()}
    # The gather-scatter CRT entry changes the linked ELF; keep it in the key.
    # The async entry is the default, matching codegen.device_passes().
    entries["async_gather_scatter"] = "0" if os.environ.get("TSM_ASYNC_GATHER_SCATTER") == "0" else "1"
    # A strided tile copy lowers to one 4-D descriptor by default and to one
    # 1-D DMA per row with TSM_STRIDED_DMA_ROWS=1, so the two must not share a
    # cached ELF.
    entries["strided_dma_rows"] = "0" if os.environ.get("TSM_STRIDED_DMA_ROWS", "0") == "0" else "1"
    # The barrier pass can relax its rules for an experiment, which changes
    # the ELF (see TSM_BARRIER_MODE in codegen.device_passes).
    entries["barrier_mode"] = os.environ.get("TSM_BARRIER_MODE", "full")
    # f32 -> int8 conversion rounding changes the emitted instruction operand.
    entries["int8_round_nearest"] = "0" if os.environ.get("TSM_INT8_ROUND_NEAREST", "0") == "0" else "1"
    # A K-loop GEMM keeps its blocked accumulator unless this is off, which
    # changes the emitted IR (K85).
    entries["blocked_accum"] = "0" if os.environ.get("TSM_BLOCKED_ACCUM") == "0" else "1"
    # A pre-packed weight parameter changes the emitted IR and the layout.
    entries["prepacked"] = os.environ.get("TSM_PREPACKED_PARAMS") or os.environ.get("TSM_PREPACKED_B", "-1")
    # Dialect lowering is in-process via tilelang_tsm_exchange; hash that
    # library (and an optional TSM_OPT CLI override) instead of a local
    # build-tsm-opt binary.
    try:
        from tilelang.tsingmicro.emit._loader import load_native

        native = load_native()
        native_path = getattr(native, "__file__", None)
    except Exception:
        native_path = None
    entries["tsm_exchange"] = _content_hash(Path(native_path) if native_path else None)
    tsm_opt = tx_compile._tsm_opt_cli()
    entries["tsm_opt"] = _content_hash(tsm_opt) if tsm_opt is not None else None
    try:
        libvr = tx_compile._libvr_dir() / "libvr.a"
    except Exception:
        libvr = None
    entries["libvr"] = _content_hash(libvr)
    tx8_libs = tx_compile._tx8_deps_root() / "rcs1fw-rtt" / "lib"
    entries["tx8_libs"] = {name: _content_hash(tx8_libs / name) for name in _DEPS_LIBS}
    try:
        xuantie = tx_compile._xuantie_dir()
        entries["xuantie"] = str(xuantie)
        gcc = xuantie / "bin" / "riscv64-unknown-elf-gcc"
        stat = gcc.stat()
        entries["xuantie_gcc"] = [stat.st_size, stat.st_mtime_ns]
    except Exception:
        entries["xuantie"] = None
    llvm = tx_compile._llvm_syspath()
    entries["llvm"] = str(llvm)
    entries["llvm_tools"] = _llvm_tool_stamp(llvm)
    return entries


class TxdaKernelCache(KernelCache):
    execution_backend = "txda"
    device_kernel_path = "xta.mlir"
    host_kernel_path = "host_kernel.mlir"
    kernel_lib_path = "kernel.so"

    @staticmethod
    def _get_base_key() -> dict:
        base = KernelCache._get_base_key()
        base["tx81_toolchain"] = _toolchain_stamp()
        return base

    def _save_wrapper_kernel_code_to_disk(self, kernel, cache_path: str, verbose: bool = False):
        """Fill the shared cache's host-source slot with a short note."""

        path = os.path.join(cache_path, self.host_kernel_path)
        if verbose:
            self.logger.debug(f"Saving TX81 host-wrapper note to file: {path}")
        KernelCache._safe_write_file(
            path,
            "w",
            lambda file: file.write("// TX81 has no generated host wrapper; the Python txda adapter launches the cached ELF.\n"),
        )

    def _save_kernel_source_code_to_disk(self, kernel, cache_path: str, verbose: bool = False):
        super()._save_kernel_source_code_to_disk(kernel, cache_path, verbose)
        self._save_intermediates(kernel, cache_path, verbose)

    def _save_intermediates(self, kernel, cache_path: str, verbose: bool = False):
        """Write the extra TX81 lowering stages next to the device source."""

        files = getattr(kernel.adapter, "intermediate_files", None) or {}
        for name in _INTERMEDIATE_FILES:
            text = files.get(name)
            if text is None:
                continue
            path = os.path.join(cache_path, name)
            if verbose:
                self.logger.debug(f"Saving TX81 intermediate to file: {path}")
            KernelCache._safe_write_file(path, "w", lambda file, text=text: file.write(text))

    def _save_so_cubin_to_disk(self, kernel, cache_path: str, verbose: bool = False):
        elf = getattr(kernel.adapter, "elf", None)
        if elf is None:
            return
        path = os.path.join(cache_path, self.kernel_lib_path)
        if verbose:
            self.logger.debug(f"Saving TX81 ELF to file: {path}")
        KernelCache._safe_write_file(path, "wb", lambda file: file.write(elf))
