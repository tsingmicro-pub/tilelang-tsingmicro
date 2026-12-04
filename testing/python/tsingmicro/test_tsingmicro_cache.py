# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

import os
from pathlib import Path

import pytest

import tilelang
import tilelang.language as T
from tilelang import env
from tilelang.cache import _dispatch_map
from tilelang.cache.kernel_cache import KernelCache
from tilelang.jit.adapter.txda.kernel_cache import TxdaKernelCache
from tilelang.tsingmicro.compile import _tsm_opt_cli

_ARTIFACT_FILES = (
    "xta.mlir",
    "host_kernel.mlir",
    "tx81.mlir",
    "llvm.mlir",
    "kernel.ll",
    "kernel.so",
    "params.json",
    "manifest.json",
)


@T.prim_func
def add_kernel(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        b = T.alloc_shared((16,), T.float32)
        c = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i in T.Parallel(16):
            c[i] = a[i] + b[i]
        T.copy(c, C)


def _select_device() -> int | None:
    if not os.environ.get("TXDA_VISIBLE_DEVICES"):
        return None
    try:
        import torch
        import torch_txda  # noqa: F401
    except Exception:
        return None
    if not torch.txda.is_available() or torch.txda.device_count() == 0:
        return None
    try:
        torch.txda.set_device(0)
        probe = torch.zeros(1, dtype=torch.float32, device="txda")
        torch.txda.synchronize()
        del probe
        return 0
    except Exception:
        return None


@pytest.fixture(scope="module")
def txda_device() -> int:
    device = _select_device()
    if device is None:
        pytest.skip("no usable TX81 device; set TXDA_VISIBLE_DEVICES (e.g. 26)")
    return device


@pytest.fixture
def cache_dir(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "cache"
    monkeypatch.setattr(env, "TILELANG_CACHE_DIR", str(path))
    cache = _dispatch_map["txda"]
    cache._memory_cache.clear()
    yield path
    cache._memory_cache.clear()


def _compile():
    return tilelang.compile(add_kernel, target="tx81", execution_backend="txda")


def test_disk_cache_populates_artifacts(txda_device: int, cache_dir: Path):
    kernel = _compile()
    entry = Path(kernel._tilelang_cache_path)

    assert entry.is_dir()
    for name in _ARTIFACT_FILES:
        assert (entry / name).is_file(), name
    assert not (entry / "tx81-llvm.mlir").exists()
    assert "no generated host wrapper" in (entry / "host_kernel.mlir").read_text()

    assert "xta.elementwise" in (entry / "xta.mlir").read_text()
    assert "tx81.addvv" in (entry / "tx81.mlir").read_text()
    assert "llvm.func" in (entry / "llvm.mlir").read_text()
    assert "define" in (entry / "kernel.ll").read_text()
    assert (entry / "kernel.so").read_bytes().startswith(b"\x7fELF")


def test_disk_cache_hit_skips_compilation(txda_device: int, cache_dir: Path, monkeypatch):
    first = _compile()
    entry = Path(first._tilelang_cache_path)
    _dispatch_map["txda"]._memory_cache.clear()

    from tilelang.jit.adapter.txda import adapter as txda_adapter
    from tilelang.tsingmicro import compile as txda_compile
    from tilelang.tsingmicro.emit import emitter as txda_emitter

    def _recompiled(*args, **kwargs):
        raise AssertionError("cache hit must not compile or emit")

    monkeypatch.setattr(txda_adapter, "compile_kernel_artifact", _recompiled)
    monkeypatch.setattr(txda_adapter, "emit_prim_func", _recompiled)
    monkeypatch.setattr(txda_compile, "compile_kernel_artifact", _recompiled)
    monkeypatch.setattr(txda_emitter, "emit_prim_func", _recompiled)

    cached = _compile()
    assert Path(cached._tilelang_cache_path) == entry
    assert cached.adapter.elf == first.adapter.elf
    assert "tx81.addvv" in cached.adapter.intermediate_files["tx81.mlir"]
    assert "llvm.call @__AddVV" in cached.adapter.intermediate_files["llvm.mlir"]
    assert "tx81-llvm.mlir" not in cached.adapter.intermediate_files

    import torch

    a = torch.arange(16, dtype=torch.float32, device="txda")
    b = torch.full((16,), 10.0, dtype=torch.float32, device="txda")
    c = torch.zeros(16, dtype=torch.float32, device="txda")
    cached(a, b, c)
    torch.txda.synchronize()
    assert torch.equal(c, a + b)


def test_cache_key_includes_toolchain():
    stamp = TxdaKernelCache._get_base_key()["tx81_toolchain"]
    assert stamp["python"]
    # In-process dialect lowering hashes the exchange SO; tsm-opt is optional.
    assert stamp["tsm_exchange"]
    tsm_opt = _tsm_opt_cli()
    if tsm_opt is not None:
        assert stamp["tsm_opt"] == KernelCache._hash_file(str(tsm_opt))
    else:
        assert stamp["tsm_opt"] is None
    assert stamp["libvr"]
    assert stamp["tx8_libs"]
    assert stamp["llvm_tools"]
