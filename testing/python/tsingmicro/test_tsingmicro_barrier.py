# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""P1 tests for the unified TX81 barrier pass (analysis-only)."""

import os
import subprocess
from pathlib import Path

import pytest

import tilelang.language as T
from tilelang.tsingmicro.emit.emitter import emit_prim_func

ROOT = Path(__file__).resolve().parents[3]


def _tsm_opt() -> Path | None:
    explicit = os.environ.get("TSM_OPT")
    candidates = [Path(explicit)] if explicit else []
    candidates += [
        ROOT / "build-tsm-opt" / "bin" / "tsm-opt",
        ROOT / "tilelang" / "tsingmicro" / "build" / "bin" / "tsm-opt",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _with_debug(barrier_pass: str) -> str:
    """Append the pass's debug option, which prints the report under test."""
    return barrier_pass + (" debug=true" if "=" in barrier_pass else "=debug=true")


def _analyze(
    tmp_path: Path,
    kernel,
    barrier_pass: str = "--tx81-insert-barrier",
    *,
    debug: bool = True,
):
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt not built; run ./build_tsm_mlir.sh (full build)")
    source = tmp_path / f"{kernel.attrs['global_symbol']}.mlir"
    source.write_text(emit_prim_func(kernel))
    if debug:
        barrier_pass = _with_debug(barrier_pass)
    return subprocess.run(
        [str(tool), str(source), "--xta-spm-allocate", "--xta-to-tx81", barrier_pass],
        capture_output=True,
        text=True,
    )


def _gemm_kernel(m, n, k, transpose_a=False, transpose_b=False):
    a_shape = (k, m) if transpose_a else (m, k)
    b_shape = (n, k) if transpose_b else (k, n)

    @T.prim_func
    def kernel(
        A: T.Tensor(a_shape, T.float16),
        B: T.Tensor(b_shape, T.float16),
        C: T.Tensor((m, n), T.float32),
    ):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared(a_shape, T.float16)
            b = T.alloc_shared(b_shape, T.float16)
            c = T.alloc_fragment((m, n), T.float32)
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, c, transpose_A=transpose_a, transpose_B=transpose_b, clear_accum=True)
            T.copy(c, C)

    return kernel


gemm_plain_kernel = _gemm_kernel(16, 16, 16)
gemm_channel_norm_kernel = _gemm_kernel(16, 16, 128)
gemm_dechannel_kernel = _gemm_kernel(16, 128, 16)


@T.prim_func
def reduce_rowsum_kernel(
    A: T.Tensor((4, 8), T.float32),
    C: T.Tensor((4,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        r = T.alloc_shared((4,), T.float32)
        T.copy(A, a)
        T.reduce_sum(a, r, dim=1)
        T.copy(r, C)


@T.prim_func
def elementwise_kernel(
    A: T.Tensor((4, 8), T.float32),
    C: T.Tensor((4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        c = T.alloc_shared((4, 8), T.float32)
        T.copy(A, a)
        for i, j in T.Parallel(4, 8):
            c[i, j] = T.abs(a[i, j])
        T.copy(c, C)


@T.prim_func
def cross_parallel_global_kernel(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
    C: T.Tensor((16,), T.float32),
    D: T.Tensor((16,), T.float32),
):
    # P2: second Parallel reuses C's SPM image; barrier analysis must stay clean.
    with T.Kernel(1, threads=32):
        for i in T.Parallel(16):
            C[i] = A[i] + B[i]
        for i in T.Parallel(16):
            D[i] = C[i] * 2.0


@T.prim_func
def cpu_reads_reduce_result_kernel(
    A: T.Tensor((4, 8), T.float32),
    C: T.Tensor((4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        r = T.alloc_shared((4,), T.float32)
        c = T.alloc_shared((4, 8), T.float32)
        T.copy(A, a)
        T.reduce_sum(a, r, dim=1)
        for i, j in T.Parallel(4, 8):
            c[i, j] = a[i, j] + r[i]
        T.copy(c, C)


@T.prim_func
def outer_broadcast_kernel(
    A: T.Tensor((4, 8), T.float32),
    B: T.Tensor((4,), T.float32),
    C: T.Tensor((4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        b = T.alloc_shared((4,), T.float32)
        c = T.alloc_shared((4, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j in T.Parallel(4, 8):
            c[i, j] = a[i, j] + b[i]
        T.copy(c, C)


@T.prim_func
def ddr_raw_kernel(A: T.Tensor((16,), T.float32), B: T.Tensor((16,), T.float32)):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        b = T.alloc_shared((16,), T.float32)
        T.fill(a, 1.0)
        T.copy(a, A)  # WDMA a -> A
        T.copy(A, b)  # RDMA A -> b (RAW through DDR)
        T.copy(b, B)  # WDMA b -> B
        T.copy(B, b)  # RDMA B -> b (RAW through DDR)


def test_barrier_plain_gemm_has_no_hazard(tmp_path):
    result = _analyze(tmp_path, gemm_plain_kernel)
    assert result.returncode == 0, result.stderr
    assert "gap=0 gap-syncs=0 gap-alias-syncs=0 producer-syncs=0 cpu-syncs=0 ddr-syncs=0" in result.stderr
    assert "gap-sync:" not in result.stderr


def test_barrier_channel_norm_requires_sync(tmp_path):
    result = _analyze(tmp_path, gemm_channel_norm_kernel)
    assert result.returncode == 0, result.stderr
    assert "gap-sync: tx81.gemm (after tx81.channel_norm)" in result.stderr
    assert "gap=1 gap-syncs=1" in result.stderr


def test_barrier_dechannel_requires_sync(tmp_path):
    result = _analyze(tmp_path, gemm_dechannel_kernel)
    assert result.returncode == 0, result.stderr
    # The dechannel reads the C scratch the async GEMM may still be writing...
    assert "producer-sync: tx81.dechannel_norm reads a pending GEMM write" in result.stderr
    # ...and the following copy must wait for the dechannel.
    assert "gap-sync: tx81.wdma1d (after tx81.dechannel_norm)" in result.stderr
    assert "gap=2 gap-syncs=2 gap-alias-syncs=0 producer-syncs=1" in result.stderr


def test_barrier_sync_gatherscatter_needs_no_sync(tmp_path):
    # The default CRT entry (__GatherScatter) ends with RcsWaitfinish(). K47
    # removed the shared->fragment->shared memcpy, so the gather feeds the
    # WDMA directly and no barrier is needed at all.
    result = _analyze(tmp_path, reduce_rowsum_kernel)
    assert result.returncode == 0, result.stderr
    assert "gap-sync:" not in result.stderr
    assert "gap=0 gap-syncs=0" in result.stderr
    assert result.stdout.count("tx81.barrier") == 0


def test_barrier_async_gatherscatter_requires_sync(tmp_path):
    result = _analyze(
        tmp_path,
        reduce_rowsum_kernel,
        "--tx81-insert-barrier=gather-scatter-async=true",
    )
    assert result.returncode == 0, result.stderr
    # The async gather-scatter writes the compacted shared result that the
    # WDMA reads directly (K47 removed the memcpy), so one gap barrier sits
    # before the WDMA.
    assert "gap-sync: tx81.wdma1d (after tx81.gatherscatter)" in result.stderr
    assert "gap=1 gap-syncs=1 gap-alias-syncs=0" in result.stderr
    assert result.stdout.count("tx81.barrier") == 1


def test_barrier_report_is_debug_only(tmp_path):
    # The hazard report is diagnostic output: a normal compile must stay quiet,
    # and only the pass's debug option enables it.
    result = _analyze(tmp_path, elementwise_kernel, debug=False)
    assert result.returncode == 0, result.stderr
    assert "[tx81-barrier]" not in result.stderr


def test_barrier_elementwise_has_no_hazard(tmp_path):
    result = _analyze(tmp_path, elementwise_kernel)
    assert result.returncode == 0, result.stderr
    assert "gap=0 gap-syncs=0" in result.stderr


def test_barrier_cross_parallel_global_has_no_hazard(tmp_path):
    result = _analyze(tmp_path, cross_parallel_global_kernel)
    assert result.returncode == 0, result.stderr
    assert "gap=0 gap-syncs=0" in result.stderr


def test_barrier_cpu_spm_read_requires_sync(tmp_path):
    # The outer-broadcast lowering reads b[i] on the RISC-V CPU (an
    # invalidate followed by llvm.load from SPM). The CPU bypasses the NCC
    # queues, so it must wait for the RDMA that filled b; different addresses
    # may proceed concurrently.
    result = _analyze(tmp_path, outer_broadcast_kernel)
    assert result.returncode == 0, result.stderr
    assert "cpu-sync: tx81.spm_invalidate reads SPM a pending engine write" in result.stderr
    assert "cpu-syncs=1" in result.stderr
    assert "inserted=1" in result.stderr

    lines = result.stdout.splitlines()
    rdma_index = max(index for index, line in enumerate(lines) if "tx81.rdma1d" in line)
    barrier_index = min(index for index, line in enumerate(lines) if "tx81.barrier" in line)
    invalidate_index = min(index for index, line in enumerate(lines) if "tx81.spm_invalidate" in line)
    addvs_index = min(index for index, line in enumerate(lines) if "tx81.addvs" in line)
    assert rdma_index < barrier_index < invalidate_index < addvs_index


def test_barrier_cpu_read_after_async_gap_requires_sync(tmp_path):
    # The reduce result is written by the async gather-scatter and read on the
    # RISC-V CPU straight after. R2 would drain the gap only at the next data
    # op, which here comes after the CPU read, so the CPU-sync rule has to
    # treat a pending gap write like any other pending write: without it the
    # CPU reads a stale/partial reduction and the row goes NaN.
    result = _analyze(
        tmp_path,
        cpu_reads_reduce_result_kernel,
        "--tx81-insert-barrier=gather-scatter-async=true",
    )
    assert result.returncode == 0, result.stderr
    assert "cpu-syncs=1" in result.stderr
    lines = result.stdout.splitlines()
    scatter_index = max(index for index, line in enumerate(lines) if "tx81.gatherscatter" in line)
    barrier_index = min(index for index, line in enumerate(lines) if "tx81.barrier" in line)
    invalidate_index = min(index for index, line in enumerate(lines) if "tx81.spm_invalidate" in line)
    assert scatter_index < barrier_index < invalidate_index


def test_device_passes_default_to_async_gather_scatter(monkeypatch):
    # The async entry is the default because the synchronous entry drains the
    # worker; the barrier pass must be told the same mode.
    from tilelang.tsingmicro.codegen import device_passes

    monkeypatch.delenv("TSM_ASYNC_GATHER_SCATTER", raising=False)
    default = device_passes()
    assert "--tx81-to-llvm=async-gather-scatter=true" in default
    assert "--tx81-insert-barrier=gather-scatter-async=true" in default

    monkeypatch.setenv("TSM_ASYNC_GATHER_SCATTER", "0")
    sync = device_passes()
    assert "--tx81-to-llvm" in sync
    assert "--tx81-insert-barrier" in sync
    assert all("async-gather-scatter" not in pass_arg for pass_arg in sync)


def test_device_passes_enable_barrier_report_at_debug():
    # The pass list is the only channel into the MLIR pipeline, so the barrier
    # report follows the TileLang log level: DEBUG passes debug=true, the
    # default INFO level leaves it off.
    import logging

    from tilelang.tsingmicro.codegen import device_passes

    logger = logging.getLogger("tilelang")
    original = logger.level
    try:
        logger.setLevel(logging.INFO)
        assert not any("debug=true" in value for value in device_passes())
        logger.setLevel(logging.DEBUG)
        barrier = next(value for value in device_passes() if value.startswith("--tx81-insert-barrier"))
        assert "debug=true" in barrier
    finally:
        logger.setLevel(original)


def test_device_passes_always_include_barrier():
    # The barrier pass owns the channel-norm/gather-scatter barriers; no
    # caller may build a reduced list (the old adapter fallback did).
    from tilelang.tsingmicro.codegen import device_passes

    for async_mode in (True, False):
        passes = device_passes(async_mode=async_mode)
        assert "--tx81-insert-barrier" in passes or any(value.startswith("--tx81-insert-barrier=") for value in passes)
        barrier = next(value for value in passes if value.startswith("--tx81-insert-barrier"))
        to_llvm = next(value for value in passes if value.startswith("--tx81-to-llvm"))
        assert ("gather-scatter-async=true" in barrier) == ("async-gather-scatter=true" in to_llvm)


def test_barrier_ddr_raw(tmp_path):
    result = _analyze(tmp_path, ddr_raw_kernel)
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("ddr-sync: tx81.rdma1d") == 2
    assert "ddr-syncs=2" in result.stderr


def test_barrier_insertion_adds_ddr_sync(tmp_path):
    result = _analyze(tmp_path, ddr_raw_kernel)
    assert result.returncode == 0, result.stderr
    assert "inserted=2" in result.stderr
    assert result.stdout.count("tx81.barrier") == 2


def test_barrier_insertion_channel_norm(tmp_path):
    result = _analyze(tmp_path, gemm_channel_norm_kernel)
    assert result.returncode == 0, result.stderr
    assert "inserted=1" in result.stderr
    assert result.stdout.count("tx81.barrier") == 1


def test_barrier_insertion_is_idempotent(tmp_path):
    first = _analyze(tmp_path, ddr_raw_kernel)
    assert first.returncode == 0, first.stderr
    assert "inserted=2" in first.stderr

    source = tmp_path / "inserted.mlir"
    source.write_text(first.stdout)
    tool = _tsm_opt()
    second = subprocess.run(
        [str(tool), str(source), "--tx81-insert-barrier=debug=true"],
        capture_output=True,
        text=True,
    )
    assert second.returncode == 0, second.stderr
    assert "inserted=0" in second.stderr
    assert second.stdout.count("tx81.barrier") == 2


def test_barrier_resolves_emitter_spm_addresses(tmp_path):
    # The emitter builds a staging address as kSpmBase + (index * element
    # bytes). Unless the analysis folds that muli, every DMA write into a
    # staging buffer is invisible and the slack report sees phantom holes.
    result = _analyze(tmp_path, gemm_channel_norm_kernel)
    assert result.returncode == 0, result.stderr
    assert "unknown=0" in result.stderr


def _slack(tmp_path: Path, source: str):
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt not built; run ./build_tsm_mlir.sh (full build)")
    path = tmp_path / "slack.mlir"
    path.write_text(source)
    return subprocess.run(
        [str(tool), str(path), "--tx81-spm-slack"],
        capture_output=True,
        text=True,
    )


@T.prim_func
def gemm_kloop_kernel(
    A: T.Tensor((512, 512), T.float16),
    B: T.Tensor((512, 512), T.float16),
    C: T.Tensor((512, 512), T.float16),
):
    with T.Kernel(1, 1) as (bx, by):
        a = T.alloc_shared((128, 128), T.float16)
        b = T.alloc_shared((128, 128), T.float16)
        c = T.alloc_fragment((128, 128), T.float32)
        T.clear(c)
        for kk in T.Pipelined(4, num_stages=1):
            T.copy(A[by * 128, kk * 128], a)
            T.copy(B[kk * 128, bx * 128], b)
            T.gemm(a, b, c)
        c_out = T.alloc_shared((128, 128), T.float16)
        for i, j in T.Parallel(128, 128):
            c_out[i, j] = T.cast(c[i, j], T.float16)
        T.copy(c_out, C[by * 128, bx * 128])


def test_spm_slack_gemm_has_no_placement_slack(tmp_path):
    # A K-loop GEMM keeps the A/B staging, their channel-norm scratch and the
    # accumulator live inside one barrier-delimited region, so the peak region
    # already tiles the high water: no second-pass compaction can help.
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt not built; run ./build_tsm_mlir.sh (full build)")
    source = tmp_path / "gemm.mlir"
    source.write_text(emit_prim_func(gemm_kloop_kernel))
    result = subprocess.run(
        [
            str(tool),
            str(source),
            "--xta-spm-allocate",
            "--xta-to-tx81",
            "--tx81-insert-barrier",
            "--tx81-spm-slack",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "holes=0" in result.stderr
    assert "slack: upper=0" in result.stderr


def test_spm_slack_reports_a_hole(tmp_path):
    # Two syncs isolate two writes; the gap between them is placement slack
    # (2048 high water, 1024 live in each region). The pass must not change
    # the IR it measures.
    module = """module {
  func.func @kernel() {
    %zero = arith.constant 0 : i32
    %count = arith.constant 256 : i32
    %low = arith.constant 65536 : i64
    %high = arith.constant 67584 : i64
    tx81.memset %low, %zero, %count {fmt = 5 : i32} : i64, i32, i32
    tx81.barrier
    tx81.memset %high, %zero, %count {fmt = 5 : i32} : i64, i32, i32
    return
  }
}
"""
    result = _slack(tmp_path, module)
    assert result.returncode == 0, result.stderr
    assert "high=3072" in result.stderr
    assert "regions=2" in result.stderr
    assert "slack: upper=2048" in result.stderr

    # The report is read-only: the pass must print the same module it parsed.
    tool = _tsm_opt()
    unchanged = subprocess.run([str(tool), str(tmp_path / "slack.mlir")], capture_output=True, text=True)
    assert unchanged.returncode == 0, unchanged.stderr
    assert result.stdout == unchanged.stdout


@T.prim_func
def gemm_int8_materialize_kernel(
    A: T.Tensor((256, 16), T.int8),
    B: T.Tensor((256, 16), T.int8),
    C: T.Tensor((16, 16), T.int32),
):
    # int8 has no transpose path, so A and B are materialized in the engine's
    # native layout with a gather-scatter whose source lives in DDR.
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((256, 16), T.int8)
        b = T.alloc_shared((256, 16), T.int8)
        c = T.alloc_fragment((16, 16), T.int32)
        T.copy(A, a)
        T.copy(B, b)
        T.gemm(a, b, c, transpose_A=True, clear_accum=True)
        T.copy(c, C)


def test_spm_slack_ignores_ddr_accesses(tmp_path):
    # A gather-scatter may read DDR; the slack report must only count SPM.
    # Leaking the 16 MiB+ DDR base into the live set would make every report
    # meaningless for int8 kernels.
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt not built; run ./build_tsm_mlir.sh (full build)")
    source = tmp_path / "int8.mlir"
    source.write_text(emit_prim_func(gemm_int8_materialize_kernel))
    result = subprocess.run(
        [
            str(tool),
            str(source),
            "--xta-spm-allocate",
            "--xta-to-tx81",
            "--tx81-insert-barrier",
            "--tx81-spm-slack",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "tx81.gatherscatter" in result.stdout
    high = int(result.stderr.split("high=")[1].split()[0])
    assert high <= 2949120


@T.prim_func
def cast_kernel(A: T.Tensor((4, 8), T.float32), C: T.Tensor((4, 8), T.float16)):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        c = T.alloc_shared((4, 8), T.float16)
        T.copy(A, a)
        for i, j in T.Parallel(4, 8):
            c[i, j] = T.cast(a[i, j], T.float16)
        T.copy(c, C)


def test_elementwise_cast_skips_f32_shadow(tmp_path):
    # The emitter writes a plain cast as `elementwise add 0`; computing it
    # through a full f32 result shadow reserves a temp the epilogue does not
    # need (the K88 epilogue carried 512 KiB that way). The lowering converts
    # the f32 input directly.
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt not built; run ./build_tsm_mlir.sh (full build)")
    source = tmp_path / "cast.mlir"
    source.write_text(emit_prim_func(cast_kernel))
    result = subprocess.run(
        [str(tool), str(source), "--xta-spm-allocate", "--xta-to-tx81"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "tx81.fp32_fp16" in result.stdout
    assert "tx81.addvs" not in result.stdout


@T.prim_func
def same_dtype_copy_kernel(A: T.Tensor((4, 8), T.float32), C: T.Tensor((4, 8), T.float32)):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        c = T.alloc_shared((4, 8), T.float32)
        T.copy(A, a)
        for i, j in T.Parallel(4, 8):
            c[i, j] = a[i, j]
        T.copy(c, C)


def test_elementwise_same_dtype_store(tmp_path):
    # The frontend drops a same-dtype cast, so the store value is a bare load.
    # The emitter must lower it to a tile copy instead of rejecting it (an f32
    # GEMM epilogue hits this).
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt not built; run ./build_tsm_mlir.sh (full build)")
    source = tmp_path / "same_dtype.mlir"
    source.write_text(emit_prim_func(same_dtype_copy_kernel))
    result = subprocess.run(
        [str(tool), str(source), "--xta-spm-allocate", "--xta-to-tx81"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "tx81." in result.stdout
