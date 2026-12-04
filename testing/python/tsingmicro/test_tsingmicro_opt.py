# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

import os
import shutil
import subprocess
from pathlib import Path

import pytest

import tilelang.language as T

from tilelang.tsingmicro.codegen import device_passes
from tilelang.tsingmicro.emit import run_mlir_pipeline
from tilelang.tsingmicro.emit.emitter import emit_prim_func

ROOT = Path(__file__).resolve().parents[3]


def reduce_shadow_kernel():
    @T.prim_func
    def kernel(A: T.Tensor((32, 256), T.float32), C: T.Tensor((32,), T.float32)):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((32, 256), T.float32)
            r = T.alloc_shared((32,), T.float32)
            T.copy(A, a)
            T.reduce_sum(a, r, dim=1)
            T.copy(r, C)

    return kernel


TEST = ROOT / "tilelang" / "tsingmicro" / "test" / "tx81-to-llvm.mlir"
XTA_TEST = ROOT / "tilelang" / "tsingmicro" / "test" / "xta-to-tx81.mlir"


def _find_tool(explicit: str | None, candidates: list[Path]) -> Path | None:
    if explicit:
        path = Path(explicit)
        if path.is_file():
            return path
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _tsm_opt() -> Path | None:
    return _find_tool(
        os.environ.get("TSM_OPT"),
        [
            ROOT / "build-tsm-opt" / "bin" / "tsm-opt",
            ROOT / "tilelang" / "tsingmicro" / "build" / "bin" / "tsm-opt",
        ],
    )


def _filecheck() -> Path | None:
    candidates: list[Path] = []
    if os.environ.get("FILECHECK"):
        candidates.append(Path(os.environ["FILECHECK"]))
    if os.environ.get("LLVM_SYSPATH"):
        candidates.append(Path(os.environ["LLVM_SYSPATH"]) / "bin" / "FileCheck")
    found = shutil.which("FileCheck")
    if found:
        candidates.append(Path(found))
    return _find_tool(None, candidates)


def add_shared_kernel():
    @T.prim_func
    def kernel(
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

    return kernel


def _stable_mlir(text: str) -> str:
    """Drop locations and trailing spaces so printer noise does not hide diffs."""

    import re

    text = re.sub(r"\s*loc\([^)]*\)", "", text)
    return "\n".join(line.rstrip() for line in text.splitlines()).strip() + "\n"


def test_inprocess_pipeline_lowers_xta_elementwise():
    """JIT dialect lowering must work without the tsm-opt CLI."""

    text = emit_prim_func(add_shared_kernel())
    lowered = run_mlir_pipeline(text, list(device_passes()))
    assert "xta." not in lowered
    assert "llvm.call @" in lowered
    assert "xta.alloc" not in lowered


def test_inprocess_pipeline_matches_tsm_opt_device_passes():
    """In-process and tsm-opt must apply the same device_passes() list.

    Shared C++ registration (mlir::tsm::registerAll*) plus this golden
    comparison keep the two drivers from drifting.
    """

    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt not built; run ./build_tsm_mlir.sh (full build)")

    text = emit_prim_func(add_shared_kernel())
    passes = list(device_passes())
    inprocess = run_mlir_pipeline(text, passes)

    completed = subprocess.run(
        [str(tool), "-"] + passes,
        input=text,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    cli = completed.stdout

    assert _stable_mlir(inprocess) == _stable_mlir(cli)


def test_tsm_opt_lowers_to_crt():
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt not built; run ./build_tsm_mlir.sh (full build)")

    completed = subprocess.run(
        [str(tool), str(TEST), "--tx81-to-llvm"],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr

    lowered = completed.stdout
    for symbol in (
        "__Barrier",
        "__Memset",
        "__Memcpy",
        "__Rdma1d",
        "__Wdma1d",
        "__get_pid",
        "__AbsVV",
        "__SqrtVV",
        "__RsqrtVV",
    ):
        assert f"llvm.call @{symbol}" in lowered

    filecheck = _filecheck()
    assert filecheck is not None, "FileCheck not found; set LLVM_SYSPATH or FILECHECK, or run ./build_tsm_mlir.sh (full build)"
    checked = subprocess.run(
        [str(filecheck), str(TEST)],
        input=lowered,
        capture_output=True,
        text=True,
    )
    assert checked.returncode == 0, checked.stderr


def test_xta_to_tx81_lowering():
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt not built; run ./build_tsm_mlir.sh (full build)")

    completed = subprocess.run(
        [str(tool), str(XTA_TEST), "--xta-spm-allocate", "--xta-to-tx81", "--tx81-to-llvm"],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr

    lowered = completed.stdout
    for symbol in (
        "__Memset",
        "__Memcpy",
        "__Barrier",
        "__get_pid",
        "__AbsVV",
        "__SqrtVV",
        "__RsqrtVV",
    ):
        assert f"llvm.call @{symbol}" in lowered
    assert "xta.alloc" not in lowered

    filecheck = _filecheck()
    assert filecheck is not None, "FileCheck not found; set LLVM_SYSPATH or FILECHECK, or run ./build_tsm_mlir.sh (full build)"
    checked = subprocess.run(
        [str(filecheck), str(XTA_TEST)],
        input=lowered,
        capture_output=True,
        text=True,
    )
    assert checked.returncode == 0, checked.stderr


def test_spm_allocator_reuses_split_remainder(tmp_path):
    """A freed block is split so a later buffer can take the leftover.

    `x` (512 KiB) dies after its first use, `y` (256 KiB) takes that block and
    lives on, and `z` (256 KiB) starts before `y` dies. Without splitting, the
    whole block stays reserved until `y` dies and `z` bumps to 512 KiB; with
    splitting, `z` takes the 256 KiB remainder and the high water is 512 KiB.
    """
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt not built; run ./build_tsm_mlir.sh (full build)")

    source = tmp_path / "alloc.mlir"
    source.write_text(
        """module {
  func.func @kernel() {
    %zero = arith.constant 0.000000e+00 : f32
    %x = xta.alloc {alignment = 64 : i64, layout = #xta.layout<"row_major">, memory_space = 1 : i32} : memref<131072xf32>
    %y = xta.alloc {alignment = 64 : i64, layout = #xta.layout<"row_major">, memory_space = 1 : i32} : memref<65536xf32>
    %z = xta.alloc {alignment = 64 : i64, layout = #xta.layout<"row_major">, memory_space = 1 : i32} : memref<65536xf32>
    xta.fill %x, %zero : memref<131072xf32>, f32
    xta.fill %y, %zero : memref<65536xf32>, f32
    xta.fill %z, %zero : memref<65536xf32>, f32
    xta.fill %y, %zero : memref<65536xf32>, f32
    return
  }
}
"""
    )
    completed = subprocess.run(
        [str(tool), str(source), "--xta-spm-allocate"],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr

    offsets = []
    for line in completed.stdout.splitlines():
        if "xta.alloc" not in line:
            continue
        offsets.append(int(line.split("allocation.offset = ")[1].split(" :")[0]))
    assert offsets == [0, 0, 262144]


def test_spm_allocator_drops_unused_allocs(tmp_path):
    """Unreferenced fragment shadows must not reserve SPM.

    The frontend keeps fragment buffers behind a tile op that the TX81 emitter
    lowers directly (a_frag/r_frag behind one xta.reduce), so those allocations
    are Pure and unused. The dead 4 MiB buffer below would otherwise blow the
    capacity check.
    """
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt not built; run ./build_tsm_mlir.sh (full build)")

    source = tmp_path / "dead_alloc.mlir"
    source.write_text(
        """module {
  func.func @kernel() {
    %zero = arith.constant 0.000000e+00 : f32
    %used = xta.alloc {alignment = 64 : i64, layout = #xta.layout<"row_major">, memory_space = 1 : i32} : memref<16xf32>
    %dead = xta.alloc {alignment = 64 : i64, layout = #xta.layout<"row_major">, memory_space = 1 : i32} : memref<1048576xf32>
    xta.fill %used, %zero : memref<16xf32>, f32
    return
  }
}
"""
    )
    completed = subprocess.run(
        [str(tool), str(source), "--xta-spm-allocate"],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.count("xta.alloc") == 1
    assert "allocation.offset = 0 : i64" in completed.stdout


def test_spm_allocator_skips_scratch_for_blocked_staging(tmp_path):
    """A blocked A staging buffer is consumed directly, so no norm scratch.

    xta-to-tx81 skips the channel norm when the staging buffer already has the
    engine's blocked layout (K84). The allocator must use the same predicate or
    it reserves a scratch region the lowering never writes.
    """
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt not built; run ./build_tsm_mlir.sh (full build)")

    def module(a_layout: str) -> str:
        return f"""module {{
  func.func @kernel() {{
    %a = xta.alloc {{alignment = 256 : i64, layout = #xta.layout<"{a_layout}">, memory_space = 1 : i32}} : memref<16x128xf16>
    %b = xta.alloc {{alignment = 256 : i64, layout = #xta.layout<"row_major">, memory_space = 1 : i32}} : memref<128x128xf16>
    %c = xta.alloc {{alignment = 256 : i64, layout = #xta.layout<"row_major">, memory_space = 1 : i32}} : memref<16x128xf32>
    xta.gemm %a, %b, %c {{accumulate = false, c_drain = true, c_prime = true, k = 128 : i64, m = 16 : i64, n = 128 : i64, transpose_a = false, transpose_b = false}} : memref<16x128xf16>, memref<128x128xf16>, memref<16x128xf32>
    return
  }}
}}
"""

    for layout, expects_a_scratch in (("row_major", True), ("channel_blocked", False)):
        source = tmp_path / f"{layout}.mlir"
        source.write_text(module(layout))
        completed = subprocess.run(
            [str(tool), str(source), "--xta-spm-allocate"],
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stderr
        assert ("gemm_a_scratch" in completed.stdout) == expects_a_scratch
        # B and C still normalize; only A's reserve depends on the layout.
        assert "gemm_b_scratch" in completed.stdout
        assert "gemm_c_scratch" in completed.stdout


_PREPACKED_GEMM = """module {
  func.func @kernel(%B: memref<128x128xf16> {xta.layout = #xta.layout<"channel_blocked">}) {
    %a = xta.alloc {alignment = 256 : i64, layout = #xta.layout<"row_major">, memory_space = 1 : i32} : memref<16x128xf16>
    %b = xta.alloc {alignment = 256 : i64, layout = #xta.layout<"channel_blocked">, memory_space = 1 : i32} : memref<128x128xf16>
    %c = xta.alloc {alignment = 256 : i64, layout = #xta.layout<"row_major">, memory_space = 1 : i32} : memref<16x128xf32>
    %zero = arith.constant 0 : i64
    xta.copy_region %B, %b, %zero, %zero {dst_strides = array<i64: 128, 1>, extents = array<i64: 128, 128>, layout = #xta.layout<"row_major">, src_strides = array<i64: 128, 1>} : memref<128x128xf16>, memref<128x128xf16>, i64, i64
    xta.gemm %a, %b, %c {accumulate = false, c_drain = true, c_prime = true, k = 128 : i64, m = 16 : i64, n = 128 : i64, transpose_a = false, transpose_b = false} : memref<16x128xf16>, memref<128x128xf16>, memref<16x128xf32>
    return
  }
}
"""


def _lower_prepack(tmp_path, text: str):
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt not built; run ./build_tsm_mlir.sh (full build)")
    source = tmp_path / "prepack.mlir"
    source.write_text(text)
    return subprocess.run(
        [str(tool), str(source), "--xta-spm-allocate", "--xta-to-tx81"],
        capture_output=True,
        text=True,
    )


def test_lower_prepacked_b_uses_one_large_run(tmp_path):
    # A pre-packed B already has the blocked layout in DDR, so the tile is
    # `blocks` contiguous runs of rows*64 elements instead of 64-element rows.
    completed = _lower_prepack(tmp_path, _PREPACKED_GEMM)
    assert completed.returncode == 0, completed.stderr
    assert "gemm_b_scratch" not in completed.stdout
    assert "iterations = array<i64: 2, 1, 1>" in completed.stdout
    assert "strides = array<i64: 8192, 0, 0>" in completed.stdout
    assert completed.stdout.count("tx81.rdma4d") == 1


def test_lower_prepacked_b_rejects_invalid_n(tmp_path):
    text = (
        _PREPACKED_GEMM.replace("128x128xf16", "128x100xf16")
        .replace("16x128xf32", "16x100xf32")
        .replace("array<i64: 128, 1>", "array<i64: 100, 1>")
        .replace("array<i64: 128, 128>", "array<i64: 128, 100>")
        .replace("n = 128 : i64", "n = 100 : i64")
    )
    completed = _lower_prepack(tmp_path, text)
    assert completed.returncode != 0
    assert "N % 64 == 0" in completed.stderr


def test_lower_prepacked_b_rejects_transpose(tmp_path):
    text = _PREPACKED_GEMM.replace("transpose_b = false", "transpose_b = true")
    completed = _lower_prepack(tmp_path, text)
    assert completed.returncode != 0
    assert "must not be transposed" in completed.stderr


def test_emitter_skips_unused_reduce_shadows(tmp_path):
    """The reduce macro's fragment shadows must not become xta.alloc.

    The frontend allocates a shared buffer plus a fragment shadow per operand;
    the reduce peephole redirects the reduce to the shared buffer and drops the
    copies, so the shadow has no reference. Allocating it reserved SPM that no
    op could touch.
    """
    text = emit_prim_func(reduce_shadow_kernel())
    assert text.count("xta.alloc") == 2
    assert "xta.reduce" in text
