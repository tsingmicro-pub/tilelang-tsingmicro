# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

import re
import subprocess
from pathlib import Path

import pytest

import tilelang.language as T
from tilelang.tsingmicro.emit.emitter import EmitError, emit_prim_func

ROOT = Path(__file__).resolve().parents[3]


@T.prim_func
def copy_kernel(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        shared = T.alloc_shared((16,), T.float32)
        T.copy(A, shared)
        T.fill(shared, 0.0)
        T.sync_threads()
        T.copy(shared, B)


@T.prim_func
def copy_kernel_2d(
    A: T.Tensor((16, 8), T.float32),
    B: T.Tensor((16, 8), T.float32),
):
    with T.Kernel(2, 3, threads=32) as (bx, by):
        shared = T.alloc_shared((16, 8), T.float32)
        T.copy(A, shared)
        T.copy(shared, B)


@T.prim_func
def alloc_kernel():
    with T.Kernel(1, threads=32):
        global_buf = T.alloc_global((16,), T.float32)
        shared = T.alloc_shared((16,), T.float32)
        T.fill(global_buf, 0.0)
        T.copy(global_buf, shared)
        T.sync_threads()
        T.copy(shared, global_buf)


@T.prim_func
def serial_kernel(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        for _ in T.serial(4):
            T.copy(A, B)


@T.prim_func
def partial_kernel(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        T.copy(A[0:8], B[0:8])


def _tsm_opt() -> Path | None:
    for candidate in (
        ROOT / "build-tsm-opt" / "bin" / "tsm-opt",
        ROOT / "tilelang" / "tsingmicro" / "build" / "bin" / "tsm-opt",
    ):
        if candidate.is_file():
            return candidate
    return None


def test_emit_kernel_parameters_and_ops():
    text = emit_prim_func(copy_kernel)
    assert "@kernel(%arg0: memref<16xf32>, %arg1: memref<16xf32>)" in text
    assert "xta.alloc" in text
    assert "xta.copy" in text
    assert "xta.fill" in text
    assert "xta.sync" in text


def test_emit_2d_kernel_and_program_ids():
    text = emit_prim_func(copy_kernel_2d)
    assert "%arg0: memref<16x8xf32>" in text
    assert "memref<16x8xf32>" in text
    assert "axis = 0 : i32" in text
    assert "axis = 1 : i32" in text


def test_emit_alloc_kernel_is_rejected():
    # A non-parameter global buffer would land on the DDR placeholder base
    # 0x1000000, which is not a real pointer; the emitter must reject it
    # instead of emitting an invalid address.
    with pytest.raises(EmitError, match="non-parameter global buffer"):
        emit_prim_func(alloc_kernel)


@T.prim_func
def two_stage_kernel(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
):
    # The two shared buffers have disjoint lifetimes, so the allocator reuses
    # one SPM region for both (T5.2).
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        b = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        T.copy(a, B)
        T.copy(A, b)
        T.copy(b, B)


def test_alloc_reuses_dead_buffers(tmp_path):
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt not built; run ./build_tsm_mlir.sh (full build)")

    source = tmp_path / "two_stage.mlir"
    source.write_text(emit_prim_func(two_stage_kernel))
    completed = subprocess.run(
        [str(tool), str(source), "--xta-spm-allocate"],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    offsets = [int(value) for value in re.findall(r"allocation\.offset = (\d+)", completed.stdout)]
    assert len(offsets) == 2
    assert offsets[0] == offsets[1]


def test_emit_parameter_kernel_lowers(tmp_path):
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt not built; run ./build_tsm_mlir.sh (full build)")

    source = tmp_path / "param_kernel.mlir"
    source.write_text(emit_prim_func(copy_kernel))

    completed = subprocess.run(
        [str(tool), str(source), "--xta-spm-allocate", "--xta-to-tx81"],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    lowered = completed.stdout
    assert "func.func @kernel(%arg0: i64)" in lowered
    assert "llvm.inttoptr" in lowered
    assert "llvm.load" in lowered
    for symbol in ("tx81.memset", "tx81.rdma1d", "tx81.wdma1d", "tx81.barrier"):
        assert symbol in lowered, f"{symbol} missing from:\n{lowered}"


def test_emit_unrolls_serial_loop():
    # A static serial loop is unrolled: the TX81 tile ops are static, so the
    # K-block loop of a tiled GEMM becomes one copy per iteration.
    text = emit_prim_func(serial_kernel)
    assert text.count("xta.copy") == 4


def test_emit_rejects_partial_global_region():
    # A partial region needs one shared side; a DDR-to-DDR tile copy has no
    # SPM tile to fill and stays rejected.
    with pytest.raises(EmitError, match="partial global region"):
        emit_prim_func(partial_kernel)


def test_leading_unit_axes_keep_the_indices_aligned():
    # _flat_offset zips indices against strides. Padding a 1-D region to
    # [1, 64] used to add a stride but no index, so index 5 paired with the
    # new leading stride and the copy started at 5 * 64 instead of 5.
    from tilelang.tsingmicro.emit.emitter import _add_leading_unit_axes

    padded = _add_leading_unit_axes({"extents": [64], "strides": [1], "indices": [5]}, [1, 64])
    assert padded["extents"] == [1, 64]
    assert padded["strides"] == [64, 1]
    channels = [int(index) for index in padded["indices"]]
    assert channels == [0, 5]
    offset = sum(index * stride for index, stride in zip(channels, padded["strides"]))
    assert offset == 5
