# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

import os
import subprocess
from pathlib import Path

import pytest

import tilelang
import tilelang.language as T
import tilelang.tsingmicro.language as TX
from tilelang.tsingmicro.emit.emitter import EmitError, emit_prim_func

ROOT = Path(__file__).resolve().parents[3]


@T.prim_func
def rowsum_kernel(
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
def colsum_kernel(
    A: T.Tensor((4, 8), T.float32),
    C: T.Tensor((8,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        r = T.alloc_shared((8,), T.float32)
        T.copy(A, a)
        T.reduce_sum(a, r, dim=0)
        T.copy(r, C)


@T.prim_func
def rowmax_kernel(
    A: T.Tensor((4, 8), T.float32),
    C: T.Tensor((4,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        r = T.alloc_shared((4,), T.float32)
        T.copy(A, a)
        T.reduce_max(a, r, dim=1)
        T.copy(r, C)


@T.prim_func
def rowmul_kernel(
    A: T.Tensor((4, 8), T.float32),
    C: T.Tensor((4,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        r = T.alloc_shared((4,), T.float32)
        T.copy(A, a)
        # reduce_mul runs the CRT software path, whose output is compact.
        T.reduce(a, r, "mul", dim=1, clear=True)
        T.copy(r, C)


@T.prim_func
def rowmin_kernel(
    A: T.Tensor((4, 8), T.float32),
    C: T.Tensor((4,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        r = T.alloc_shared((4,), T.float32)
        T.copy(A, a)
        T.reduce_min(a, r, dim=1)
        T.copy(r, C)


@T.prim_func
def full_1d_kernel(
    A: T.Tensor((8,), T.float32),
    C: T.Tensor((1,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((8,), T.float32)
        r = T.alloc_shared((1,), T.float32)
        T.copy(A, a)
        T.reduce_sum(a, r, dim=0)
        T.copy(r, C)


@T.prim_func
def rank3_mid_kernel(
    A: T.Tensor((2, 3, 4), T.float32),
    C: T.Tensor((2, 4), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 3, 4), T.float32)
        r = T.alloc_shared((2, 4), T.float32)
        T.copy(A, a)
        T.reduce_sum(a, r, dim=1)
        T.copy(r, C)


@T.prim_func
def rank3_last_kernel(
    A: T.Tensor((2, 3, 4), T.float32),
    C: T.Tensor((2, 3), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 3, 4), T.float32)
        r = T.alloc_shared((2, 3), T.float32)
        T.copy(A, a)
        T.reduce_sum(a, r, dim=2)
        T.copy(r, C)


@T.prim_func
def multi_axis_rank3_kernel(
    A: T.Tensor((2, 3, 4), T.float32),
    C: T.Tensor((2,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 3, 4), T.float32)
        r = T.alloc_shared((2,), T.float32)
        T.copy(A, a)
        TX.reduce_sum(a, r, dim=(1, 2))
        T.copy(r, C)


@T.prim_func
def multi_axis_keepdim_kernel(
    A: T.Tensor((2, 3, 4), T.float32),
    C: T.Tensor((2, 1, 1), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 3, 4), T.float32)
        r = T.alloc_shared((2, 1, 1), T.float32)
        T.copy(A, a)
        TX.reduce_sum(a, r, dim=(1, 2))
        T.copy(r, C)


@T.prim_func
def multi_axis_prefix_kernel(
    A: T.Tensor((2, 3, 8), T.float32),
    C: T.Tensor((8,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 3, 8), T.float32)
        r = T.alloc_shared((8,), T.float32)
        T.copy(A, a)
        TX.reduce_sum(a, r, dim=(0, 1))
        T.copy(r, C)


@T.prim_func
def multi_axis_unaligned_kernel(
    A: T.Tensor((2, 3, 4), T.float32),
    C: T.Tensor((3,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 3, 4), T.float32)
        r = T.alloc_shared((3,), T.float32)
        T.copy(A, a)
        TX.reduce_sum(a, r, dim=(0, 2))
        T.copy(r, C)


@T.prim_func
def wide_unaligned_trailing_kernel(
    A: T.Tensor((2, 3, 32), T.float32),
    C: T.Tensor((3, 32), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 3, 32), T.float32)
        r = T.alloc_shared((3, 32), T.float32)
        T.copy(A, a)
        T.reduce_sum(a, r, dim=0)
        T.copy(r, C)


@T.prim_func
def unaligned_trailing_kernel(
    A: T.Tensor((2, 3), T.float32),
    C: T.Tensor((3,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 3), T.float32)
        r = T.alloc_shared((3,), T.float32)
        T.copy(A, a)
        T.reduce_sum(a, r, dim=0)
        T.copy(r, C)


@T.prim_func
def rowsum_noclear_kernel(
    A: T.Tensor((4, 8), T.float32),
    C: T.Tensor((4,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        r = T.alloc_shared((4,), T.float32)
        T.copy(A, a)
        T.reduce_sum(a, r, dim=1, clear=False)
        T.copy(r, C)


def _narrow_inner_kernel(dtype):
    @T.prim_func
    def kernel(A: T.Tensor((4, 8), dtype), C: T.Tensor((4,), dtype)):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((4, 8), dtype)
            r = T.alloc_shared((4,), dtype)
            T.copy(A, a)
            T.reduce_sum(a, r, dim=1)
            T.copy(r, C)

    return kernel


def _narrow_outer_kernel(dtype):
    @T.prim_func
    def kernel(A: T.Tensor((4, 8), dtype), C: T.Tensor((8,), dtype)):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((4, 8), dtype)
            r = T.alloc_shared((8,), dtype)
            T.copy(A, a)
            T.reduce_sum(a, r, dim=0)
            T.copy(r, C)

    return kernel


def _tsm_opt() -> Path | None:
    for candidate in (
        ROOT / "build-tsm-opt" / "bin" / "tsm-opt",
        ROOT / "tilelang" / "tsingmicro" / "build" / "bin" / "tsm-opt",
    ):
        if candidate.is_file():
            return candidate
    return None


def _lower(tmp_path: Path, kernel, *passes: str):
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt not built; run ./build_tsm_mlir.sh (full build)")
    source = tmp_path / f"{kernel.attrs['global_symbol']}.mlir"
    source.write_text(emit_prim_func(kernel))
    return subprocess.run([str(tool), str(source), *passes], capture_output=True, text=True)


def test_emit_reduce():
    text = emit_prim_func(rowsum_kernel)
    assert "xta.reduce" in text
    assert "kind = 0 : i32" in text
    assert "axis = 1 : i32" in text


def test_emit_reduce_avoids_fragment_copies():
    # The frontend reduce macro copies shared -> fragment -> shared; fragments
    # are SPM here, so the emitter drops those copies and reduces the outer
    # shared buffers directly (K47).
    text = emit_prim_func(rowsum_kernel)
    assert text.count("xta.copy") == 2
    assert "xta.reduce %0, %1" in text


def test_lower_reduce_inner_axis_compacts(tmp_path):
    text = _lower(
        tmp_path,
        rowsum_kernel,
        "--xta-spm-allocate",
        "--xta-to-tx81",
        "--tx81-insert-barrier",
    )
    assert text.returncode == 0, text.stderr
    assert "tx81.reduce_sum" in text.stdout
    assert "tx81.gatherscatter" in text.stdout
    # The reduce writes the shared result directly (K47), so the synchronous
    # gather-scatter feeds the WDMA without the former memcpy and no gap
    # barrier is needed.
    gather_line = next(line for line in text.stdout.splitlines() if "tx81.gatherscatter" in line)
    after = text.stdout.split(gather_line, 1)[1]
    ops = [line.strip() for line in after.splitlines() if line.strip().startswith("tx81.")]
    assert ops[0].startswith("tx81.wdma1d")


def test_lower_reduce_mul_inner_axis_is_direct(tmp_path):
    # The CRT reduce_mul software path already writes compact output, so the
    # innermost-axis reduction must go straight into the destination: no
    # 16-byte scratch window and no gather-scatter compaction (K50).
    allocated = _lower(tmp_path, rowmul_kernel, "--xta-spm-allocate")
    assert allocated.returncode == 0, allocated.stderr
    assert "reduce_scratch" not in allocated.stdout

    text = _lower(tmp_path, rowmul_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "tx81.reduce_mul" in text.stdout
    assert "tx81.gatherscatter" not in text.stdout


def test_lower_reduce_outer_axis_is_direct(tmp_path):
    text = _lower(tmp_path, colsum_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "tx81.reduce_sum" in text.stdout
    assert "tx81.gatherscatter" not in text.stdout


def test_lower_reduce_to_crt(tmp_path):
    text = _lower(
        tmp_path,
        rowmax_kernel,
        "--xta-spm-allocate",
        "--xta-to-tx81",
        "--tx81-to-llvm",
    )
    assert text.returncode == 0, text.stderr
    assert "llvm.call @__ReduceMax" in text.stdout
    assert "llvm.call @__GatherScatter" in text.stdout


def test_lower_gatherscatter_async_option(tmp_path):
    # Experimental switch: the async entry is safe only with the barrier pass,
    # which must be told the same mode so it keeps the gap barrier.
    text = _lower(
        tmp_path,
        rowmax_kernel,
        "--xta-spm-allocate",
        "--xta-to-tx81",
        "--tx81-insert-barrier=gather-scatter-async=true",
        "--tx81-to-llvm=async-gather-scatter=true",
    )
    assert text.returncode == 0, text.stderr
    assert "llvm.call @__GatherScatterAsync" in text.stdout
    assert "llvm.call @__GatherScatter(" not in text.stdout
    calls = [line.strip() for line in text.stdout.splitlines() if "llvm.call" in line]
    names = [line.split("@")[1].split("(")[0] for line in calls]
    gather_index = names.index("__GatherScatterAsync")
    # The async gather-scatter writes the compacted shared result that the
    # WDMA reads directly (K47 removed the memcpy), so one gap barrier sits
    # before the WDMA.
    barrier_index = names.index("__Barrier", gather_index)
    wdma_index = names.index("__Wdma1d", gather_index)
    assert barrier_index < wdma_index
    assert sum(1 for line in text.stdout.splitlines() if "llvm.call @__Barrier" in line) == 1


def test_emit_multi_axis_reduce_chains():
    # K49: one source-level reduce expands into one xta.reduce per axis.
    for kernel in (multi_axis_rank3_kernel, multi_axis_keepdim_kernel, multi_axis_prefix_kernel):
        text = emit_prim_func(kernel)
        assert text.count("xta.reduce") == 2, text


@pytest.mark.parametrize(
    "kernel",
    [multi_axis_rank3_kernel, multi_axis_keepdim_kernel, multi_axis_prefix_kernel],
)
def test_lower_multi_axis_reduce(tmp_path, kernel):
    completed = _lower(tmp_path, kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.count("tx81.reduce_") == 2


def test_reduce_rejects_invalid_multi_axis():
    with pytest.raises(ValueError, match="unique"):

        @T.prim_func
        def duplicate_axes(A: T.Tensor((2, 3, 4), T.float32), C: T.Tensor((2,), T.float32)):
            with T.Kernel(1, threads=32):
                a = T.alloc_shared((2, 3, 4), T.float32)
                r = T.alloc_shared((2,), T.float32)
                T.copy(A, a)
                TX.reduce_sum(a, r, dim=(1, 1))
                T.copy(r, C)


@pytest.mark.parametrize("kernel", [multi_axis_unaligned_kernel, unaligned_trailing_kernel])
def test_emit_pads_unaligned_trailing_extent(tmp_path, kernel):
    # K73: a non-tier trailing extent is padded to the next channel tier, so
    # the engine reads a correct stride instead of the silently wrong one.
    text = _lower(tmp_path, kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "tx81.memset" in text.stdout
    assert "tx81.gatherscatter" in text.stdout
    assert "tx81.reduce_" in text.stdout


def test_reduce_rejects_unpaddable_trailing_extent():
    # Above one 64-wide channel block the engine layout is not characterized,
    # so a non-tier trailing extent there is still rejected.
    with pytest.raises(EmitError, match="trailing extent"):
        emit_prim_func(wide_unaligned_trailing_kernel)


def test_reduce_rejects_non_clear_accumulation():
    with pytest.raises(EmitError, match="clear=True"):
        emit_prim_func(rowsum_noclear_kernel)


@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
def test_lower_narrow_reduce(tmp_path, dtype):
    # K45: the verifier accepts f16/bf16; the innermost slot is 4 elements
    # (8 bytes for 2-byte dtypes), not a fixed 16 bytes.
    for factory in (_narrow_inner_kernel, _narrow_outer_kernel):
        completed = _lower(tmp_path, factory(dtype), "--xta-spm-allocate", "--xta-to-tx81")
        assert completed.returncode == 0, completed.stderr
        assert "tx81.reduce_sum" in completed.stdout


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
        pytest.skip("no usable TX81 device; set TXDA_VISIBLE_DEVICES (e.g. 24)")
    return device


def _compile(kernel):
    return tilelang.compile(kernel, target="tx81", execution_backend="txda")


def _randlike(shape, dtype, torch):
    count = 1
    for dim in shape:
        count *= dim
    return torch.arange(count, dtype=dtype, device="txda").reshape(shape)


def test_reduce_mul_device(txda_device: int):
    # The CRT pairwise multiply order differs from torch.prod, so compare
    # with a float32 tolerance. Regression for K50: the old 16-byte-stride
    # compaction returned wrong values for every leading position but the
    # first.
    import torch

    dst = _compile(rowmul_kernel)
    generator = torch.Generator().manual_seed(0)
    a = torch.rand((4, 8), generator=generator, dtype=torch.float32) + 0.5
    c = torch.full((4,), -1.0, dtype=torch.float32, device="txda")
    dst(a.to("txda"), c)
    torch.txda.synchronize()
    torch.testing.assert_close(c.cpu(), a.prod(dim=1), rtol=1e-6, atol=1e-7)


@T.prim_func
def rowmul_wide_kernel(
    A: T.Tensor((16, 4096), T.float32),
    C: T.Tensor((16,), T.float32),
):
    """K89: a product wider than the 64-lane block folds whole blocks first."""

    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16, 4096), T.float32)
        r = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        T.reduce(a, r, "mul", dim=1, clear=True)
        T.copy(r, C)


def test_reduce_mul_wide_device(txda_device: int):
    import torch

    dst = _compile(rowmul_wide_kernel)
    generator = torch.Generator().manual_seed(0)
    a = torch.rand((16, 4096), generator=generator, dtype=torch.float32) * 0.02 + 0.99
    c = torch.full((16,), -1.0, dtype=torch.float32, device="txda")
    dst(a.to("txda"), c)
    torch.txda.synchronize()
    torch.testing.assert_close(c.cpu(), a.prod(dim=1), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    ("kernel", "shape", "out_shape", "reference"),
    [
        (rowsum_kernel, (4, 8), (4,), "sum_last"),
        (colsum_kernel, (4, 8), (8,), "sum_first"),
        (rowmax_kernel, (4, 8), (4,), "max_last"),
        (rowmin_kernel, (4, 8), (4,), "min_last"),
        (full_1d_kernel, (8,), (1,), "sum_all"),
        (rank3_mid_kernel, (2, 3, 4), (2, 4), "sum_mid"),
        (rank3_last_kernel, (2, 3, 4), (2, 3), "sum_last_rank3"),
        (multi_axis_rank3_kernel, (2, 3, 4), (2,), "sum_axes12"),
        (multi_axis_keepdim_kernel, (2, 3, 4), (2, 1, 1), "sum_axes12_keepdim"),
        (multi_axis_prefix_kernel, (2, 3, 8), (8,), "sum_axes01"),
        (multi_axis_unaligned_kernel, (2, 3, 4), (3,), "sum_axes02"),
        (unaligned_trailing_kernel, (2, 3), (3,), "sum_first_unaligned"),
    ],
)
def test_reduce_device(txda_device: int, kernel, shape, out_shape, reference):
    import torch

    dst = _compile(kernel)
    a = _randlike(shape, torch.float32, torch).float()
    c = torch.full(out_shape, -1.0, dtype=torch.float32, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    expected = {
        "sum_last": lambda x: x.sum(dim=-1),
        "sum_first": lambda x: x.sum(dim=0),
        "max_last": lambda x: x.max(dim=-1).values,
        "min_last": lambda x: x.min(dim=-1).values,
        "sum_all": lambda x: x.sum().reshape(1),
        "sum_mid": lambda x: x.sum(dim=1),
        "sum_last_rank3": lambda x: x.sum(dim=2),
        "sum_axes12": lambda x: x.sum(dim=(1, 2)),
        "sum_axes12_keepdim": lambda x: x.sum(dim=(1, 2), keepdim=True),
        "sum_axes01": lambda x: x.sum(dim=(0, 1)),
        "sum_axes02": lambda x: x.sum(dim=(0, 2)),
        "sum_first_unaligned": lambda x: x.sum(dim=0),
    }[reference](a)
    assert torch.equal(c, expected)


@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
@pytest.mark.parametrize(("factory", "out_shape", "axis"), [(_narrow_inner_kernel, (4,), 1), (_narrow_outer_kernel, (8,), 0)])
def test_reduce_narrow_dtype_device(txda_device: int, dtype, factory, out_shape, axis):
    import torch

    torch_dtype = getattr(torch, str(dtype))
    dst = _compile(factory(dtype))
    a = torch.arange(32, dtype=torch.float32, device="txda").reshape(4, 8).to(torch_dtype)
    c = torch.zeros(out_shape, dtype=torch_dtype, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    assert torch.equal(c.float(), a.float().sum(dim=axis))


def _wide_reduce_kernel(cols, kind):
    op = T.reduce_sum if kind == "sum" else T.reduce_max

    @T.prim_func
    def kernel(A: T.Tensor((4, cols), T.float32), C: T.Tensor((4,), T.float32)):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((4, cols), T.float32)
            r = T.alloc_shared((4,), T.float32)
            T.copy(A, a)
            op(a, r, dim=1, clear=True)
            T.copy(r, C)

    return kernel


@pytest.mark.parametrize("cols", [128, 1024])
def test_lower_wide_innermost_reduce(tmp_path, cols):
    # K77: a reduced extent above one 64-wide channel block is issued once per
    # leading row (shape [1, 1, 1, cols]) instead of one wrong-stride call.
    text = _lower(tmp_path, _wide_reduce_kernel(cols, "sum"), "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert text.stdout.count("tx81.reduce_sum") == 4
    assert f"shape = [1, 1, 1, {cols}]" in text.stdout


@pytest.mark.parametrize("kind", ["sum", "max"])
@pytest.mark.parametrize("cols", [128, 256, 1024])
def test_reduce_wide_innermost_device(txda_device: int, kind, cols):
    import torch

    dst = _compile(_wide_reduce_kernel(cols, kind))
    a = torch.arange(4 * cols, dtype=torch.float32, device="txda").reshape(4, cols) - 7.0
    c = torch.zeros(4, dtype=torch.float32, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    expected = a.sum(dim=1) if kind == "sum" else a.max(dim=1).values
    assert torch.equal(c, expected)


def _pool_kernel(dtype, kind):
    op = {"sum": TX.reduce_sum, "max": TX.reduce_max, "min": TX.reduce_min}[kind]

    @T.prim_func
    def kernel(A: T.Tensor((2, 7, 7, 3), dtype), C: T.Tensor((2, 3), dtype)):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((2, 7, 7, 3), dtype)
            r = T.alloc_shared((2, 3), dtype)
            T.copy(A, a)
            op(a, r, dim=(1, 2))
            T.copy(r, C)

    return kernel


@pytest.mark.parametrize("kind", ["sum", "max", "min"])
@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16])
def test_reduce_unaligned_multi_axis_device(txda_device: int, kind, dtype):
    # K73: global-pool shape [2, 7, 7, 3] -> [2, 3]; the kept channel extent 3
    # is not a tier, so the intermediate is padded (both orders need it).
    import torch

    torch_dtype = getattr(torch, str(dtype))
    dst = _compile(_pool_kernel(dtype, kind))
    a = (torch.arange(2 * 7 * 7 * 3, dtype=torch.float32).remainder(5) - 2.0).to(torch_dtype).to("txda")
    a = a.reshape(2, 7, 7, 3)
    c = torch.zeros((2, 3), dtype=torch_dtype, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    values = a.float().cpu()
    expected = {"sum": torch.sum, "max": torch.amax, "min": torch.amin}[kind](values, dim=(1, 2))
    assert torch.equal(c.float().cpu(), expected)


def _inner_unaligned_kernel(cols, dtype):
    @T.prim_func
    def kernel(A: T.Tensor((4, cols), dtype), C: T.Tensor((4,), dtype)):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((4, cols), dtype)
            r = T.alloc_shared((4,), dtype)
            T.copy(A, a)
            T.reduce_sum(a, r, dim=1)
            T.copy(r, C)

    return kernel


@pytest.mark.parametrize("cols", [1, 2, 3, 5, 6, 7, 12, 20])
@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16])
def test_reduce_innermost_unaligned_device(txda_device: int, cols, dtype):
    # K81: the innermost path also reads the reduced extent as the channel, so
    # a non-tier extent is padded to the next tier.
    import torch

    torch_dtype = getattr(torch, str(dtype))
    dst = _compile(_inner_unaligned_kernel(cols, dtype))
    a = (torch.arange(4 * cols, dtype=torch.float32).remainder(5) - 2.0).to(torch_dtype).to("txda")
    a = a.reshape(4, cols)
    c = torch.zeros(4, dtype=torch_dtype, device="txda")
    dst(a, c)
    torch.txda.synchronize()
    assert torch.equal(c.float().cpu(), a.float().cpu().sum(dim=1))
