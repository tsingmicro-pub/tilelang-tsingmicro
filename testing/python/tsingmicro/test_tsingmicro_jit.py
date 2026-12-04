# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

import os

import pytest

import tilelang
import tilelang.language as T
import tilelang.tsingmicro.language as TX


@T.prim_func
def copy_kernel(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((16,), T.float32),
):
    with T.Kernel(1, threads=32):
        shared = T.alloc_shared((16,), T.float32)
        T.copy(A, shared)
        T.copy(shared, B)


def _select_device() -> int | None:
    """Return the working logical device selected by the test runner."""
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


@tilelang.jit
def make_copy_kernel(n: int = 16):
    @T.prim_func
    def main(
        A: T.Tensor((n,), T.float32),
        B: T.Tensor((n,), T.float32),
    ):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((n,), T.float32)
            T.copy(A, shared)
            T.copy(shared, B)

    return main


@tilelang.jit(target="tx81", execution_backend="txda")
def make_copy_kernel_explicit(n: int = 16):
    @T.prim_func
    def main(
        A: T.Tensor((n,), T.float32),
        B: T.Tensor((n,), T.float32),
    ):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((n,), T.float32)
            T.copy(A, shared)
            T.copy(shared, B)

    return main


def _run_copy_kernel(kernel, size: int = 16) -> None:
    import torch

    src = torch.arange(size, dtype=torch.float32, device="txda")
    dst = torch.zeros(size, dtype=torch.float32, device="txda")
    kernel(src, dst)
    torch.txda.synchronize()
    assert torch.equal(src, dst)


def test_jit_copy_kernel(txda_device: int):
    kernel = tilelang.compile(
        copy_kernel,
        target="tx81",
        execution_backend="txda",
    )
    _run_copy_kernel(kernel)


def test_jit_default_target(txda_device: int):
    kernel = tilelang.compile(copy_kernel, execution_backend="txda")
    _run_copy_kernel(kernel)


def test_jit_default_target_and_execution(txda_device: int):
    kernel = tilelang.compile(copy_kernel)
    _run_copy_kernel(kernel)


def test_jit_decorator_factory(txda_device: int):
    from tilelang.jit import JITKernel

    kernel = make_copy_kernel()
    assert isinstance(kernel, JITKernel)
    _run_copy_kernel(kernel)


def test_jit_decorator_factory_config(txda_device: int):
    _run_copy_kernel(make_copy_kernel(8), size=8)


def test_jit_decorator_factory_explicit(txda_device: int):
    _run_copy_kernel(make_copy_kernel_explicit())


@tilelang.jit
def add_eager(A, B, C, block: int = 32):
    n = T.const("n")
    A: T.Tensor[[n], T.float32]
    B: T.Tensor[[n], T.float32]
    C: T.Tensor[[n], T.float32]
    with T.Kernel(1, threads=block):
        a = T.alloc_shared((n,), T.float32)
        b = T.alloc_shared((n,), T.float32)
        c = T.alloc_shared((n,), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i in T.Parallel(n):
            c[i] = a[i] + b[i]
        T.copy(c, C)


def test_jit_eager_dsl(txda_device: int):
    import torch

    a = torch.arange(16, dtype=torch.float32, device="txda")
    b = torch.full((16,), 10.0, dtype=torch.float32, device="txda")
    c = torch.zeros(16, dtype=torch.float32, device="txda")
    assert add_eager(a, b, c) is None
    torch.txda.synchronize()
    assert torch.equal(c, a + b)


def test_adapter_fallback_uses_device_passes(monkeypatch):
    # An artifact miss must recompile with the codegen pass list, which
    # includes the barrier pass; the old adapter fallback silently dropped it.
    from tilelang.jit.adapter.txda import adapter as adapter_mod
    from tilelang.tsingmicro.codegen import device_passes

    recorded = {}

    def fake_compile(mlir_text, kernel_name, *, passes, workdir=None):
        recorded["passes"] = passes
        recorded["kernel_name"] = kernel_name
        return adapter_mod.KernelArtifact(elf=b"", intermediates={})

    monkeypatch.setattr(adapter_mod, "compile_kernel_artifact", fake_compile)
    instance = adapter_mod.TxdaKernelAdapter.__new__(adapter_mod.TxdaKernelAdapter)
    instance.mlir_text = "module {}"
    artifact = instance._compile_fallback()

    assert artifact.elf == b""
    assert recorded["kernel_name"] == "kernel"
    assert recorded["passes"] == device_passes()
    assert any(value.startswith("--tx81-insert-barrier") for value in recorded["passes"])


# ---------------------------------------------------------------------------
# Runtime-allocated outputs (T.empty / out_idx, and out= reuse)


def _add_out_kernel():
    """Eager form: the kernel allocates and returns its output."""

    @T.prim_func
    def kernel(
        A: T.Tensor((16,), T.float32),
        B: T.Tensor((16,), T.float32),
    ):
        C = T.empty((16,), T.float32)
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((16,), T.float32)
            b = T.alloc_shared((16,), T.float32)
            c = T.alloc_shared((16,), T.float32)
            T.copy(A, a)
            T.copy(B, b)
            for i in T.Parallel(16):
                c[i] = a[i] + b[i]
            T.copy(c, C)
        return C

    return kernel


def _leading_output_kernel():
    """The output is the first parameter, not the last."""

    @T.prim_func
    def kernel(
        C: T.Tensor((16,), T.float32),
        A: T.Tensor((16,), T.float32),
        B: T.Tensor((16,), T.float32),
    ):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((16,), T.float32)
            b = T.alloc_shared((16,), T.float32)
            c = T.alloc_shared((16,), T.float32)
            T.copy(A, a)
            T.copy(B, b)
            for i in T.Parallel(16):
                c[i] = a[i] - b[i]
            T.copy(c, C)

    return kernel


def test_jit_allocates_returned_output(txda_device: int):
    # out_idx resolves to the output parameter position and the call returns a
    # freshly allocated tensor.
    import torch

    kernel = tilelang.compile(_add_out_kernel(), target="tx81", execution_backend="txda")
    assert kernel.adapter.result_idx == [2]

    a = torch.arange(16, dtype=torch.float32, device="txda")
    b = torch.full((16,), 10.0, dtype=torch.float32, device="txda")
    out = kernel(a, b)
    torch.txda.synchronize()
    assert out.shape == (16,)
    assert torch.equal(out, a + b)

    # A second call must not hand back the same buffer.
    again = kernel(a, b)
    torch.txda.synchronize()
    assert again.data_ptr() != out.data_ptr()


def test_jit_out_reuses_a_caller_buffer(txda_device: int):
    import torch

    kernel = tilelang.compile(_add_out_kernel(), target="tx81", execution_backend="txda")
    a = torch.arange(16, dtype=torch.float32, device="txda")
    b = torch.full((16,), 5.0, dtype=torch.float32, device="txda")

    reuse = torch.zeros(16, dtype=torch.float32, device="txda")
    returned = kernel(a, b, out=reuse)
    torch.txda.synchronize()
    assert returned.data_ptr() == reuse.data_ptr()
    assert torch.equal(reuse, a + b)


def test_jit_out_validates_shape_and_dtype(txda_device: int):
    import torch

    kernel = tilelang.compile(_add_out_kernel(), target="tx81", execution_backend="txda")
    a = torch.arange(16, dtype=torch.float32, device="txda")
    b = torch.full((16,), 5.0, dtype=torch.float32, device="txda")

    with pytest.raises(ValueError, match="has shape"):
        kernel(a, b, out=torch.zeros(8, dtype=torch.float32, device="txda"))
    with pytest.raises(ValueError, match="has dtype"):
        kernel(a, b, out=torch.zeros(16, dtype=torch.int32, device="txda"))


def test_jit_allocates_output_before_inputs(txda_device: int):
    # An output parameter may come before the inputs in the signature.
    import torch

    kernel = tilelang.compile(_leading_output_kernel(), target="tx81", execution_backend="txda", out_idx=0)
    assert kernel.adapter.result_idx == [0]

    a = torch.arange(16, dtype=torch.float32, device="txda")
    b = torch.full((16,), 3.0, dtype=torch.float32, device="txda")
    out = kernel(a, b)
    torch.txda.synchronize()
    assert torch.equal(out, a - b)


def test_jit_checks_the_input_count(txda_device: int):
    import torch

    kernel = tilelang.compile(_add_out_kernel(), target="tx81", execution_backend="txda")
    a = torch.arange(16, dtype=torch.float32, device="txda")
    with pytest.raises(ValueError, match="expects 2 inputs"):
        kernel(a)


def _two_outputs_kernel():
    @T.prim_func
    def kernel(
        A: T.Tensor((16,), T.float32),
        B: T.Tensor((16,), T.float32),
    ):
        S = T.empty((16,), T.float32)
        D = T.empty((16,), T.float32)
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((16,), T.float32)
            b = T.alloc_shared((16,), T.float32)
            s = T.alloc_shared((16,), T.float32)
            d = T.alloc_shared((16,), T.float32)
            T.copy(A, a)
            T.copy(B, b)
            for i in T.Parallel(16):
                s[i] = a[i] + b[i]
            for i in T.Parallel(16):
                d[i] = a[i] - b[i]
            T.copy(s, S)
            T.copy(d, D)
        return S, D

    return kernel


def test_jit_allocates_multiple_outputs(txda_device: int):
    import torch

    kernel = tilelang.compile(_two_outputs_kernel(), target="tx81", execution_backend="txda")
    assert len(kernel.adapter.result_idx) == 2

    a = torch.arange(16, dtype=torch.float32, device="txda")
    b = torch.full((16,), 4.0, dtype=torch.float32, device="txda")
    total, diff = kernel(a, b)
    torch.txda.synchronize()
    assert torch.equal(total, a + b)
    assert torch.equal(diff, a - b)


@T.prim_func
def dynamic_grid_kernel(
    A: T.Tensor((1024,), T.float32),
    B: T.Tensor((1024,), T.float32),
):
    blocks = T.dynamic("blocks")
    with T.Kernel(blocks, threads=32) as bx:
        shared = T.alloc_shared((64,), T.float32)
        out = T.alloc_shared((64,), T.float32)
        T.copy(A[bx * 64], shared)
        for j in T.Parallel(64):
            out[j] = shared[j] * 2.0
        T.copy(out, B[bx * 64])


def test_dynamic_grid_is_rejected(txda_device: int):
    # A symbolic block extent used to leave that axis at one block, so the
    # kernel silently wrote only the first tile. It must fail loudly instead:
    # no call tensor names this variable, so no launch can resolve it.
    with pytest.raises(ValueError, match="cannot resolve launch-grid extent"):
        tilelang.compile(
            dynamic_grid_kernel,
            target="tx81",
            execution_backend="txda",
        )


def test_static_grid_reports_its_extents(txda_device: int):
    kernel = tilelang.compile(
        copy_kernel,
        target="tx81",
        execution_backend="txda",
    )
    assert kernel.adapter.grid == (1, 1, 1)


@T.prim_func
def scalar_offset_kernel(
    A: T.Tensor((1024,), T.float32),
    n: T.int32,
    C: T.Tensor((64,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((64,), T.float32)
        T.copy(A[n * 64], a)
        T.copy(a, C)


def test_integer_scalar_parameter_reaches_the_kernel(txda_device: int):
    # An integer kernel parameter arrives by value in the args slot and may
    # drive an address computation; this is the ABI the dynamic-shape plan
    # builds on.
    import torch

    kernel = tilelang.compile(scalar_offset_kernel, execution_backend="txda")
    src = torch.arange(1024, dtype=torch.float32, device="txda")
    for offset in (0, 3, 15):
        dst = torch.full((64,), -1.0, device="txda")
        kernel(src, offset, dst)
        torch.txda.synchronize()
        expected = src[offset * 64 : (offset + 1) * 64]
        assert torch.equal(dst, expected), f"offset {offset}: {dst[:3].tolist()}"


_ROWS = T.dynamic("rows")


@T.prim_func
def dynamic_row_kernel(
    A: T.Tensor((_ROWS, 64), T.float32),
    B: T.Tensor((_ROWS, 64), T.float32),
):
    with T.Kernel(T.ceildiv(_ROWS, 64), threads=32) as bx:
        a = T.alloc_shared((64, 64), T.float32)
        out = T.alloc_shared((64, 64), T.float32)
        T.copy(A[bx * 64, 0], a)
        for i, j in T.Parallel(64, 64):
            out[i, j] = a[i, j] * 2.0
        T.copy(out, B[bx * 64, 0])


def test_dynamic_extent_drives_the_grid_and_the_region(txda_device: int):
    # One compiled kernel serves every row count: the global buffer keeps a
    # symbolic outer extent and the launch folds ceil(rows / 64) from the
    # input tensor. Random data is deliberate: a stride or offset mistake
    # leaves only some lanes correct, which an identity pattern would hide.
    import torch

    kernel = tilelang.compile(dynamic_row_kernel, execution_backend="txda")
    for rows in (64, 128, 192):
        src = torch.randn(rows, 64, device="txda")
        dst = torch.zeros(rows, 64, device="txda")
        kernel(src, dst)
        torch.txda.synchronize()
        assert torch.equal(dst, src * 2), f"rows {rows}"


@T.prim_func
def inner_symbolic_extent_kernel(
    A: T.Tensor((64, _ROWS), T.float32),
    B: T.Tensor((64, _ROWS), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((64, 64), T.float32)
        out = T.alloc_shared((64, 64), T.float32)
        T.copy(A[0, 0], a)
        for i, j in T.Parallel(64, 64):
            out[i, j] = a[i, j] * 2.0
        T.copy(out, B[0, 0])


def test_symbolic_inner_extent_is_rejected(txda_device: int):
    # An inner symbolic extent would make the stride of every axis before it
    # symbolic, which the tile address arithmetic cannot express.
    from tilelang.tsingmicro.emit.emitter import EmitError

    with pytest.raises(EmitError, match="outermost axis"):
        tilelang.compile(inner_symbolic_extent_kernel, execution_backend="txda")


@T.prim_func
def unit_row_copy_kernel(
    A: T.Tensor((2, 64), T.float32),
    B: T.Tensor((1, 64), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((1, 64), T.float32)
        T.copy(A[1, 0], a)
        T.copy(a, B)


def test_unit_row_tile_copy_matches_random_data(txda_device: int):
    # A [1, 64] tile copied from row 1 must move row 1, lane for lane. An
    # identity pattern hides a stride mistake; random data does not.
    import torch

    kernel = tilelang.compile(unit_row_copy_kernel, execution_backend="txda")
    src = torch.randn(2, 64, device="txda")
    dst = torch.zeros(1, 64, device="txda")
    kernel(src, dst)
    torch.txda.synchronize()
    assert torch.equal(dst, src[1:2])


@T.prim_func
def dynamic_loop_kernel(
    A: T.Tensor((1024,), T.float32),
    steps: T.int32,
    C: T.Tensor((64,), T.float32),
):
    with T.Kernel(1, threads=32):
        acc = T.alloc_shared((64,), T.float32)
        tile = T.alloc_shared((64,), T.float32)
        T.fill(acc, 0.0)
        for s in T.serial(steps):
            T.copy(A[s * 64], tile)
            for j in T.Parallel(64):
                acc[j] = acc[j] + tile[j]
        T.copy(acc, C)


@T.prim_func
def chunked_loop_kernel(
    A: T.Tensor((1024,), T.float32),
    count: T.int32,
    C: T.Tensor((64,), T.float32),
):
    with T.Kernel(1, threads=32):
        acc = T.alloc_shared((64,), T.float32)
        tile = T.alloc_shared((64,), T.float32)
        T.fill(acc, 0.0)
        for s in T.serial(T.ceildiv(count, 64)):
            T.copy(A[s * 64], tile)
            for j in T.Parallel(64):
                acc[j] = acc[j] + tile[j]
        T.copy(acc, C)


def _run_accumulating_loop(kernel, cases: tuple[tuple[int, int], ...]) -> None:
    """Run the kernel on ``(argument, accumulated tiles)`` cases."""

    import torch

    src = torch.arange(1024, dtype=torch.float32, device="txda")
    for argument, tiles in cases:
        dst = torch.full((64,), -1.0, device="txda")
        kernel(src, argument, dst)
        torch.txda.synchronize()
        expected = torch.zeros(64, dtype=torch.float32, device="txda")
        for step in range(tiles):
            expected += src[step * 64 : (step + 1) * 64]
        assert torch.equal(dst, expected), f"argument {argument}: {dst[:4].tolist()}"


def test_dynamic_loop_runs_its_run_time_trip_count(txda_device: int):
    # A symbolic serial extent becomes one `xta.loop`, not an unrolled body,
    # so the same compiled kernel serves every trip count, including zero.
    kernel = tilelang.compile(dynamic_loop_kernel, execution_backend="txda")
    assert kernel.adapter.mlir_text.count("xta.loop") == 1
    _run_accumulating_loop(kernel, ((0, 0), (1, 1), (4, 4), (8, 8)))


def test_dynamic_loop_bound_may_be_a_ceildiv(txda_device: int):
    # The bound may be `ceil(count / 64)`, which is a division by a constant:
    # the emitter lowers the numerator and divides it.
    kernel = tilelang.compile(chunked_loop_kernel, execution_backend="txda")
    assert "xta.loop" in kernel.adapter.mlir_text
    _run_accumulating_loop(kernel, ((0, 0), (64, 1), (256, 4), (512, 8)))


@T.prim_func
def extent_loop_kernel(
    A: T.Tensor((_ROWS, 64), T.float32),
    C: T.Tensor((64,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((64,), T.float32)
        acc = T.alloc_shared((64,), T.float32)
        T.fill(acc, 0.0)
        for s in T.serial(_ROWS):
            T.copy(A[s, 0], a)
            for j in T.Parallel(64):
                acc[j] = acc[j] + a[j]
        T.copy(acc, C)


@T.prim_func
def extent_chunk_loop_kernel(
    A: T.Tensor((_ROWS,), T.float32),
    C: T.Tensor((64,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((64,), T.float32)
        acc = T.alloc_shared((64,), T.float32)
        T.fill(acc, 0.0)
        for s in T.serial(T.ceildiv(_ROWS, 64)):
            T.copy(A[s * 64], a)
            for j in T.Parallel(64):
                acc[j] = acc[j] + a[j]
        T.copy(acc, C)


@T.prim_func
def extent_condition_kernel(
    A: T.Tensor((_ROWS, 64), T.float32),
    C: T.Tensor((64,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((64,), T.float32)
        T.fill(a, 0.0)
        if _ROWS > 1:
            T.copy(A[0, 0], a)
        T.copy(a, C)


def test_dynamic_extent_bounds_a_run_time_loop(txda_device: int):
    # The extent is a trailing kernel parameter, so `T.serial(rows)` works on
    # the same compiled kernel for every row count.
    import torch

    kernel = tilelang.compile(extent_loop_kernel, execution_backend="txda")
    for rows in (0, 1, 4, 8):
        src = torch.randn(rows, 64, device="txda")
        dst = torch.full((64,), -1.0, device="txda")
        kernel(src, dst)
        torch.txda.synchronize()
        expected = torch.zeros(64, dtype=torch.float32, device="txda")
        for step in range(rows):
            expected += src[step]
        assert torch.equal(dst, expected), f"rows {rows}: {dst[:4].tolist()}"


def test_dynamic_extent_bounds_a_ceildiv_loop(txda_device: int):
    import torch

    kernel = tilelang.compile(extent_chunk_loop_kernel, execution_backend="txda")
    for rows in (0, 64, 128, 192):
        src = torch.randn(rows, device="txda")
        dst = torch.full((64,), -1.0, device="txda")
        kernel(src, dst)
        torch.txda.synchronize()
        expected = torch.zeros(64, dtype=torch.float32, device="txda")
        for step in range(rows // 64):
            expected += src[step * 64 : (step + 1) * 64]
        assert torch.equal(dst, expected), f"rows {rows}: {dst[:4].tolist()}"


def test_dynamic_extent_in_a_uniform_condition(txda_device: int):
    import torch

    kernel = tilelang.compile(extent_condition_kernel, execution_backend="txda")
    for rows in (0, 1, 4):
        src = torch.randn(rows, 64, device="txda")
        dst = torch.full((64,), -1.0, device="txda")
        kernel(src, dst)
        torch.txda.synchronize()
        expected = src[0] if rows > 1 else torch.zeros(64, device="txda")
        assert torch.equal(dst, expected), f"rows {rows}: {dst[:4].tolist()}"


@T.prim_func
def compute_only_loop_kernel(
    A: T.Tensor((64,), T.float32),
    steps: T.int32,
    C: T.Tensor((64,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((64,), T.float32)
        c = T.alloc_shared((64,), T.float32)
        T.copy(A, a)
        T.fill(c, 0.0)
        for _ in T.serial(steps):
            for j in T.Parallel(64):
                c[j] = a[j] * 2.0
        T.copy(c, C)


def test_dynamic_loop_without_dma_keeps_zero_trip_zero(txda_device: int):
    # A body without a transfer exercises the loop's entry/back-edge barriers
    # alone: the last iteration must still be visible to the copy after it.
    import torch

    kernel = tilelang.compile(compute_only_loop_kernel, execution_backend="txda")
    src = torch.randn(64, device="txda")
    for steps in (0, 1, 5):
        dst = torch.full((64,), -1.0, device="txda")
        kernel(src, steps, dst)
        torch.txda.synchronize()
        expected = src * 2 if steps else torch.zeros(64, device="txda")
        assert torch.equal(dst, expected), f"steps {steps}: {dst[:4].tolist()}"


@T.prim_func
def dynamic_gemm_loop_kernel(
    A: T.Tensor((16, 256), T.float16),
    B: T.Tensor((256, 16), T.float16),
    steps: T.int32,
    C: T.Tensor((16, 16), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16, 64), T.float16)
        b = T.alloc_shared((64, 16), T.float16)
        c = T.alloc_fragment((16, 16), T.float32)
        T.fill(c, 0.0)
        for kk in T.serial(steps):
            T.copy(A[0, kk * 64], a)
            T.copy(B[kk * 64, 0], b)
            T.gemm(a, b, c, clear_accum=False)
        T.copy(c, C)


@T.prim_func
def conditional_copy_kernel(
    A: T.Tensor((64,), T.float32),
    flag: T.int32,
    C: T.Tensor((64,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((64,), T.float32)
        T.fill(a, 0.0)
        if flag > 0:
            T.copy(A, a)
        T.copy(a, C)


@T.prim_func
def conditional_copy_else_kernel(
    A: T.Tensor((64,), T.float32),
    B: T.Tensor((64,), T.float32),
    flag: T.int32,
    C: T.Tensor((64,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((64,), T.float32)
        if flag > 0:
            T.copy(A, a)
        else:
            T.copy(B, a)
        T.copy(a, C)


@T.prim_func
def static_if_folded_kernel(
    A: T.Tensor((64,), T.float32),
    B: T.Tensor((64,), T.float32),
    C: T.Tensor((64,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((64,), T.float32)
        b = T.alloc_shared((64,), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for k in T.serial(2):
            if k == 1:
                for j in T.Parallel(64):
                    b[j] = a[j]
        T.copy(b, C)


def test_dynamic_if_guards_a_copy(txda_device: int):
    # A run-time branch around a DMA: the CPU branch decides whether the
    # transfer is issued, and the copy after the join must see its result.
    import torch

    kernel = tilelang.compile(conditional_copy_kernel, execution_backend="txda")
    src = torch.randn(64, device="txda")
    for flag, expected in ((0, torch.zeros(64, device="txda")), (1, src)):
        dst = torch.full((64,), -1.0, device="txda")
        kernel(src, flag, dst)
        torch.txda.synchronize()
        assert torch.equal(dst, expected), f"flag {flag}: {dst[:4].tolist()}"


def test_dynamic_if_else_picks_one_branch(txda_device: int):
    import torch

    kernel = tilelang.compile(conditional_copy_else_kernel, execution_backend="txda")
    a = torch.randn(64, device="txda")
    b = torch.randn(64, device="txda")
    for flag, expected in ((0, b), (1, a)):
        dst = torch.full((64,), -1.0, device="txda")
        kernel(a, b, flag, dst)
        torch.txda.synchronize()
        assert torch.equal(dst, expected), f"flag {flag}: {dst[:4].tolist()}"


def test_static_if_folds_at_emit_time(txda_device: int):
    # A condition over an unrolled loop constant is folded, so the emitted
    # kernel has no control flow at all.
    import torch

    kernel = tilelang.compile(static_if_folded_kernel, execution_backend="txda")
    assert "scf.if" not in kernel.adapter.mlir_text
    src = torch.randn(64, device="txda")
    other = torch.randn(64, device="txda")
    dst = torch.full((64,), -1.0, device="txda")
    kernel(src, other, dst)
    torch.txda.synchronize()
    assert torch.equal(dst, src)


def test_dynamic_if_condition_may_be_a_ceildiv(txda_device: int):
    # The condition may divide a scalar parameter, the same expression a
    # dynamic loop bound accepts.
    @T.prim_func
    def kernel(
        A: T.Tensor((64,), T.float32),
        count: T.int32,
        C: T.Tensor((64,), T.float32),
    ):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((64,), T.float32)
            T.fill(a, 0.0)
            if T.ceildiv(count, 64) > 1:
                T.copy(A, a)
            T.copy(a, C)

    import torch

    compiled = tilelang.compile(kernel, execution_backend="txda")
    src = torch.randn(64, device="txda")
    for count, expected in ((0, torch.zeros(64, device="txda")), (64, torch.zeros(64, device="txda")), (128, src)):
        dst = torch.full((64,), -1.0, device="txda")
        compiled(src, count, dst)
        torch.txda.synchronize()
        assert torch.equal(dst, expected), f"count {count}: {dst[:4].tolist()}"


@T.prim_func
def if_inside_loop_kernel(
    A: T.Tensor((1024,), T.float32),
    steps: T.int32,
    C: T.Tensor((64,), T.float32),
):
    with T.Kernel(1, threads=32):
        acc = T.alloc_shared((64,), T.float32)
        tile = T.alloc_shared((64,), T.float32)
        T.fill(acc, 0.0)
        for s in T.serial(steps):
            T.copy(A[s * 64], tile)
            if s % 2 == 0:
                for j in T.Parallel(64):
                    acc[j] = acc[j] + tile[j]
        T.copy(acc, C)


def test_dynamic_if_inside_a_run_time_loop(txda_device: int):
    # Control flow nested the other way: the barrier pass recurses through the
    # loop into the branch, and the branch guards a vector store.
    import torch

    kernel = tilelang.compile(if_inside_loop_kernel, execution_backend="txda")
    src = torch.arange(1024, dtype=torch.float32, device="txda")
    for steps in (0, 1, 2, 5):
        dst = torch.full((64,), -1.0, device="txda")
        kernel(src, steps, dst)
        torch.txda.synchronize()
        expected = torch.zeros(64, dtype=torch.float32, device="txda")
        for step in range(0, steps, 2):
            expected += src[step * 64 : (step + 1) * 64]
        assert torch.equal(dst, expected), f"steps {steps}: {dst[:4].tolist()}"


@T.prim_func
def parallel_if_kernel(
    A: T.Tensor((64,), T.float32),
    B: T.Tensor((64,), T.float32),
    C: T.Tensor((64,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((64,), T.float32)
        c = T.alloc_shared((64,), T.float32)
        T.copy(A, a)
        T.copy(B, c)
        for j in T.Parallel(64):
            if j < 32:
                c[j] = a[j] * 2.0
        T.copy(c, C)


@T.prim_func
def parallel_if_else_kernel(
    A: T.Tensor((64,), T.float32),
    B: T.Tensor((64,), T.float32),
    C: T.Tensor((64,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((64,), T.float32)
        b = T.alloc_shared((64,), T.float32)
        c = T.alloc_shared((64,), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for j in T.Parallel(64):
            if j < 32:
                c[j] = a[j]
            else:
                c[j] = b[j]
        T.copy(c, C)


@T.prim_func
def parallel_uniform_if_kernel(
    A: T.Tensor((64,), T.float32),
    B: T.Tensor((64,), T.float32),
    flag: T.int32,
    C: T.Tensor((64,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((64,), T.float32)
        c = T.alloc_shared((64,), T.float32)
        T.copy(A, a)
        T.copy(B, c)
        for j in T.Parallel(64):
            if flag > 0:
                c[j] = a[j]
        T.copy(c, C)


def test_parallel_if_masks_lanes(txda_device: int):
    # The false lanes must keep their previous value, so the branch becomes a
    # select-valued store rather than control flow around the elementwise op.
    import torch

    kernel = tilelang.compile(parallel_if_kernel, execution_backend="txda")
    a = torch.randn(64, device="txda")
    b = torch.randn(64, device="txda")
    out = torch.full((64,), -1.0, device="txda")
    kernel(a, b, out)
    torch.txda.synchronize()
    expected = b.clone()
    expected[:32] = a[:32] * 2
    assert torch.equal(out, expected)


def test_parallel_if_else_selects_per_lane(txda_device: int):
    import torch

    kernel = tilelang.compile(parallel_if_else_kernel, execution_backend="txda")
    a = torch.randn(64, device="txda")
    b = torch.randn(64, device="txda")
    out = torch.full((64,), -1.0, device="txda")
    kernel(a, b, out)
    torch.txda.synchronize()
    expected = torch.cat((a[:32], b[32:]))
    assert torch.equal(out, expected)


def test_parallel_uniform_if_is_a_statement_branch(txda_device: int):
    # A condition that names no loop variable is uniform, so it stays one
    # branch around the whole elementwise op.
    import torch

    kernel = tilelang.compile(parallel_uniform_if_kernel, execution_backend="txda")
    a = torch.randn(64, device="txda")
    b = torch.randn(64, device="txda")
    for flag, expected in ((0, b), (1, a)):
        out = torch.full((64,), -1.0, device="txda")
        kernel(a, b, flag, out)
        torch.txda.synchronize()
        assert torch.equal(out, expected), f"flag {flag}: {out[:4].tolist()}"


@T.prim_func
def parallel_if_2d_kernel(
    A: T.Tensor((4, 8), T.float32),
    B: T.Tensor((4, 8), T.float32),
    C: T.Tensor((4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        c = T.alloc_shared((4, 8), T.float32)
        T.copy(A, a)
        T.copy(B, c)
        for i, j in T.Parallel(4, 8):
            if i < 2:
                c[i, j] = a[i, j] * 2.0
        T.copy(c, C)


@T.prim_func
def parallel_if_middle_axis_kernel(
    A: T.Tensor((2, 4, 8), T.float32),
    B: T.Tensor((2, 4, 8), T.float32),
    C: T.Tensor((2, 4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 4, 8), T.float32)
        c = T.alloc_shared((2, 4, 8), T.float32)
        T.copy(A, a)
        T.copy(B, c)
        for i, j, k in T.Parallel(2, 4, 8):
            if j < 2:
                c[i, j, k] = a[i, j, k] * 2.0
        T.copy(c, C)


@T.prim_func
def parallel_if_data_kernel(
    A: T.Tensor((64,), T.float32),
    B: T.Tensor((64,), T.float32),
    C: T.Tensor((64,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((64,), T.float32)
        b = T.alloc_shared((64,), T.float32)
        c = T.alloc_shared((64,), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        T.fill(c, 0.0)
        for j in T.Parallel(64):
            if a[j] > 0.0:
                c[j] = b[j]
        T.copy(c, C)


def test_parallel_if_on_outer_axis(txda_device: int):
    # The ramp is a row-index tile broadcast along axis 0.
    import torch

    kernel = tilelang.compile(parallel_if_2d_kernel, execution_backend="txda")
    a = torch.randn(4, 8, device="txda")
    b = torch.randn(4, 8, device="txda")
    out = torch.full((4, 8), -1.0, device="txda")
    kernel(a, b, out)
    torch.txda.synchronize()
    expected = b.clone()
    expected[:2] = a[:2] * 2
    assert torch.equal(out, expected)


def test_parallel_if_on_middle_axis(txda_device: int):
    # A middle axis needs the general (positional) broadcast of the ramp.
    import torch

    kernel = tilelang.compile(parallel_if_middle_axis_kernel, execution_backend="txda")
    a = torch.randn(2, 4, 8, device="txda")
    b = torch.randn(2, 4, 8, device="txda")
    out = torch.full((2, 4, 8), -1.0, device="txda")
    kernel(a, b, out)
    torch.txda.synchronize()
    expected = b.clone()
    expected[:, :2] = a[:, :2] * 2
    assert torch.equal(out, expected)


def test_parallel_if_on_a_data_predicate(txda_device: int):
    # The condition may read the lane's data instead of its index.
    import torch

    kernel = tilelang.compile(parallel_if_data_kernel, execution_backend="txda")
    a = torch.randn(64, device="txda")
    b = torch.randn(64, device="txda")
    out = torch.full((64,), -1.0, device="txda")
    kernel(a, b, out)
    torch.txda.synchronize()
    expected = torch.where(a > 0, b, torch.zeros_like(b))
    assert torch.equal(out, expected)
    assert bool((a > 0).any()) and bool((a <= 0).any())


def test_parallel_if_else_on_two_buffers_is_rejected(txda_device: int):
    # Two different destinations need two masked stores; that is the
    # multi-store (K22) step and must not be silently miscompiled.
    from tilelang.tsingmicro.emit.emitter import EmitError

    @T.prim_func
    def kernel(
        A: T.Tensor((64,), T.float32),
        C: T.Tensor((64,), T.float32),
        D: T.Tensor((64,), T.float32),
    ):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((64,), T.float32)
            c = T.alloc_shared((64,), T.float32)
            d = T.alloc_shared((64,), T.float32)
            T.copy(A, a)
            T.copy(A, c)
            T.copy(A, d)
            for j in T.Parallel(64):
                if j < 32:
                    c[j] = a[j]
                else:
                    d[j] = a[j]
            T.copy(c, C)
            T.copy(d, D)

    with pytest.raises(EmitError, match="two different buffers"):
        tilelang.compile(kernel, execution_backend="txda")


@T.prim_func
def multi_store_kernel(
    A: T.Tensor((64,), T.float32),
    C: T.Tensor((64,), T.float32),
    D: T.Tensor((64,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((64,), T.float32)
        c = T.alloc_shared((64,), T.float32)
        d = T.alloc_shared((64,), T.float32)
        T.copy(A, a)
        for j in T.Parallel(64):
            c[j] = a[j] * 2.0
            d[j] = c[j] + 1.0
        T.copy(c, C)
        T.copy(d, D)


@T.prim_func
def element_atomic_add_kernel(
    A: T.Tensor((64,), T.float32),
    C: T.Tensor((64,), T.float32),
):
    with T.Kernel(2, threads=32):
        a = T.alloc_shared((64,), T.float32)
        T.copy(A, a)
        for j in T.Parallel(64):
            T.atomic_add(C[j], a[j] * 2.0)


@T.prim_func
def element_atomic_max_kernel(
    A: T.Tensor((64,), T.float32),
    C: T.Tensor((64,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((64,), T.float32)
        T.copy(A, a)
        for j in T.Parallel(64):
            T.atomic_max(C[j], a[j])


def test_parallel_multi_store_keeps_source_order(txda_device: int):
    # Two stores in one parallel loop are two passes in source order, so the
    # second may read what the first wrote.
    import torch

    kernel = tilelang.compile(multi_store_kernel, execution_backend="txda")
    a = torch.randn(64, device="txda")
    c = torch.full((64,), -1.0, device="txda")
    d = torch.full((64,), -1.0, device="txda")
    kernel(a, c, d)
    torch.txda.synchronize()
    assert torch.equal(c, a * 2)
    assert torch.equal(d, c + 1)


@T.prim_func
def multi_store_if_kernel(
    A: T.Tensor((64,), T.float32),
    C: T.Tensor((64,), T.float32),
    D: T.Tensor((64,), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((64,), T.float32)
        c = T.alloc_shared((64,), T.float32)
        d = T.alloc_shared((64,), T.float32)
        T.copy(A, a)
        for j in T.Parallel(64):
            c[j] = a[j] * 2.0
            if j < 32:
                d[j] = c[j] + 1.0
            else:
                d[j] = 0.0
        T.copy(c, C)
        T.copy(d, D)


def test_parallel_multi_store_with_a_guarded_store(txda_device: int):
    # A guarded store in a multi-statement body still sees the earlier store's
    # result, because the passes run in source order.
    import torch

    kernel = tilelang.compile(multi_store_if_kernel, execution_backend="txda")
    a = torch.randn(64, device="txda")
    c = torch.full((64,), -1.0, device="txda")
    d = torch.full((64,), -1.0, device="txda")
    kernel(a, c, d)
    torch.txda.synchronize()
    expected_c = a * 2
    expected_d = torch.zeros(64, device="txda")
    expected_d[:32] = expected_c[:32] + 1
    assert torch.equal(c, expected_c)
    assert torch.equal(d, expected_d)


def test_element_atomic_add_accumulates_every_block(txda_device: int):
    # Every block atomically adds its tile, and the value may be an
    # expression, so the atomic path also exercises the elementwise lowering.
    import torch

    kernel = tilelang.compile(element_atomic_add_kernel, execution_backend="txda")
    a = torch.randn(64, device="txda")
    initial = torch.randn(64, device="txda")
    out = initial.clone()
    kernel(a, out)
    torch.txda.synchronize()
    # Each of the two blocks adds `a[j] * 2.0`.
    assert torch.allclose(out, initial + 4 * a, rtol=0, atol=1e-5)


def test_element_atomic_max_takes_the_larger_value(txda_device: int):
    import torch

    kernel = tilelang.compile(element_atomic_max_kernel, execution_backend="txda")
    a = torch.randn(64, device="txda")
    initial = torch.randn(64, device="txda")
    out = initial.clone()
    kernel(a, out)
    torch.txda.synchronize()
    assert torch.equal(out, torch.maximum(initial, a))


def test_element_atomic_over_a_sub_region_is_rejected(txda_device: int):
    # The tile atomic addresses whole buffers; a partial destination has no
    # representation yet and must not be silently applied to the wrong region.
    from tilelang.tsingmicro.emit.emitter import EmitError

    @T.prim_func
    def kernel(A: T.Tensor((64,), T.float32), C: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((64,), T.float32)
            T.copy(A, a)
            for j in T.Parallel(64):
                T.atomic_add(C[j], a[j])

    with pytest.raises(EmitError, match="cover the whole destination buffer"):
        tilelang.compile(kernel, execution_backend="txda")


_PACKED = T.dynamic("packed")


@T.prim_func
def tail_copy_kernel(
    A: T.Tensor((_PACKED,), T.float32),
    C: T.Tensor((_PACKED,), T.float32),
):
    with T.Kernel(T.ceildiv(_PACKED, 64), threads=32) as bx:
        a = T.alloc_shared((64,), T.float32)
        out = T.alloc_shared((64,), T.float32)
        rem = T.min(_PACKED - bx * 64, 64)
        TX.copy_1d(A[bx * 64], a, rem)
        for j in T.Parallel(64):
            out[j] = a[j] * 2.0
        TX.copy_1d(out, C[bx * 64], rem)


@T.prim_func
def varlen_copy_kernel(
    X: T.Tensor((1024,), T.float32),
    cu: T.Tensor((5,), T.int32),
    segments: T.int32,
    C: T.Tensor((1024,), T.float32),
):
    with T.Kernel(4, threads=32) as bx:
        a = T.alloc_shared((64,), T.float32)
        out = T.alloc_shared((64,), T.float32)
        if bx < segments:
            rem = T.min(cu[bx + 1] - cu[bx], 64)
            TX.copy_1d(X[cu[bx]], a, rem)
            for j in T.Parallel(64):
                out[j] = a[j] + 1.0
            TX.copy_1d(out, C[cu[bx]], rem)


@T.prim_func
def scalar_load_loop_kernel(
    X: T.Tensor((16, 64), T.float32),
    cu: T.Tensor((5,), T.int32),
    C: T.Tensor((64,), T.float32),
):
    with T.Kernel(1, threads=32):
        tile = T.alloc_shared((64,), T.float32)
        acc = T.alloc_shared((64,), T.float32)
        T.fill(acc, 0.0)
        for s in T.serial(cu[1] - cu[0]):
            T.copy(X[cu[0] + s, 0], tile)
            for j in T.Parallel(64):
                acc[j] = acc[j] + tile[j]
        T.copy(acc, C)


def test_dynamic_tail_copy_moves_only_live_elements(txda_device: int):
    # `copy_1d` takes the element count as an expression, so a tail tile of
    # any size moves exactly its live elements instead of overrunning.
    import torch

    kernel = tilelang.compile(tail_copy_kernel, execution_backend="txda")
    for n in (1, 64, 100, 192):
        src = torch.randn(n, device="txda")
        dst = torch.full((n,), -1.0, device="txda")
        kernel(src, dst)
        torch.txda.synchronize()
        assert torch.equal(dst, src * 2), f"n {n}: {dst[:4].tolist()}"


def test_varlen_segments_read_their_boundaries(txda_device: int):
    # cu_seqlens is read on the CPU at run time; each segment copies its own
    # live elements and the guard skips segments beyond the count.
    import torch

    kernel = tilelang.compile(varlen_copy_kernel, execution_backend="txda")
    x = torch.randn(1024, device="txda")
    cu = torch.tensor([0, 10, 74, 74, 130], dtype=torch.int32, device="txda")
    for segments, written in ((0, 0), (1, 10), (3, 74), (4, 130)):
        out = torch.full((1024,), -1.0, device="txda")
        kernel(x, cu, segments, out)
        torch.txda.synchronize()
        expected = torch.full((1024,), -1.0, device="txda")
        expected[:written] = x[:written] + 1
        assert torch.equal(out, expected), f"segments {segments}: {out[:4].tolist()}"


def test_scalar_load_bounds_a_loop_and_an_offset(txda_device: int):
    # A segment boundary loaded from DDR can both bound a run-time loop and
    # shift an address.
    import torch

    kernel = tilelang.compile(scalar_load_loop_kernel, execution_backend="txda")
    src = torch.arange(1024, dtype=torch.float32, device="txda").reshape(16, 64)
    cu = torch.tensor([7, 12, 0, 0, 0], dtype=torch.int32, device="txda")
    dst = torch.full((64,), -1.0, device="txda")
    kernel(src, cu, dst)
    torch.txda.synchronize()
    expected = torch.zeros(64, dtype=torch.float32, device="txda")
    for step in range(7, 12):
        expected += src[step]
    assert torch.equal(dst, expected), f"{dst[:4].tolist()}"


def test_dynamic_gemm_k_loop(txda_device: int):
    # The engine GEMM inside a run-time loop: the loop body must wait for the
    # accumulator before the next iteration overwrites the staged A/B tiles,
    # and the epilogue must see the last iteration's result.
    import torch

    kernel = tilelang.compile(dynamic_gemm_loop_kernel, execution_backend="txda")
    a = torch.randn(16, 256, dtype=torch.float16, device="txda")
    b = torch.randn(256, 16, dtype=torch.float16, device="txda")
    for steps in (0, 1, 2, 4):
        out = torch.full((16, 16), -1.0, dtype=torch.float32, device="txda")
        kernel(a, b, steps, out)
        torch.txda.synchronize()
        if steps:
            reference = a[:, : steps * 64].float() @ b[: steps * 64, :].float()
        else:
            reference = torch.zeros((16, 16), dtype=torch.float32, device="txda")
        torch.testing.assert_close(out, reference, rtol=2e-2, atol=2e-2, msg=lambda text, steps=steps: f"steps {steps}: {text}")


_RUNTIME_INDEX_ROWS = 8
_RUNTIME_INDEX_WIDTH = 16


@T.prim_func
def runtime_row_gather_kernel(
    H: T.Tensor((_RUNTIME_INDEX_ROWS, _RUNTIME_INDEX_WIDTH), T.float32),
    IDX: T.Tensor((_RUNTIME_INDEX_ROWS,), T.int32),
    O: T.Tensor((_RUNTIME_INDEX_ROWS, _RUNTIME_INDEX_WIDTH), T.float32),
):
    with T.Kernel(1, threads=32):
        row = T.alloc_shared((_RUNTIME_INDEX_WIDTH,), T.float32)
        # The row index is a run-time table entry, not an affine loop expression.
        for i in T.serial(_RUNTIME_INDEX_ROWS):
            T.copy(H[IDX[i], 0], row)
            T.copy(row, O[i, 0])


@T.prim_func
def runtime_row_scatter_kernel(
    H: T.Tensor((_RUNTIME_INDEX_ROWS, _RUNTIME_INDEX_WIDTH), T.float32),
    IDX: T.Tensor((_RUNTIME_INDEX_ROWS,), T.int32),
    O: T.Tensor((_RUNTIME_INDEX_ROWS, _RUNTIME_INDEX_WIDTH), T.float32),
):
    with T.Kernel(1, threads=32):
        row = T.alloc_shared((_RUNTIME_INDEX_WIDTH,), T.float32)
        for i in T.serial(_RUNTIME_INDEX_ROWS):
            T.copy(H[i, 0], row)
            T.copy(row, O[IDX[i], 0])


@T.prim_func
def runtime_row_gather_loop_kernel(
    H: T.Tensor((_RUNTIME_INDEX_ROWS, _RUNTIME_INDEX_WIDTH), T.float32),
    IDX: T.Tensor((_RUNTIME_INDEX_ROWS,), T.int32),
    O: T.Tensor((_RUNTIME_INDEX_ROWS, _RUNTIME_INDEX_WIDTH), T.float32),
    count: T.int32,
):
    with T.Kernel(1, threads=32):
        row = T.alloc_shared((_RUNTIME_INDEX_WIDTH,), T.float32)
        # A run-time trip count keeps a thousands-of-routes permute as one loop.
        for i in T.serial(count):
            T.copy(H[IDX[i], 0], row)
            T.copy(row, O[i, 0])


@T.prim_func
def runtime_row_gather_staged_kernel(
    H: T.Tensor((_RUNTIME_INDEX_ROWS, _RUNTIME_INDEX_WIDTH), T.float32),
    IDX: T.Tensor((_RUNTIME_INDEX_ROWS,), T.int32),
    O: T.Tensor((_RUNTIME_INDEX_ROWS, _RUNTIME_INDEX_WIDTH), T.float32),
):
    with T.Kernel(1, threads=32):
        idx = T.alloc_shared((_RUNTIME_INDEX_ROWS,), T.int32)
        row = T.alloc_shared((_RUNTIME_INDEX_WIDTH,), T.float32)
        # The table is staged into SPM first; the CPU scalar read must drain it.
        T.copy(IDX, idx)
        for i in T.serial(_RUNTIME_INDEX_ROWS):
            T.copy(H[idx[i], 0], row)
            T.copy(row, O[i, 0])


def _runtime_index_inputs():
    import torch

    torch.manual_seed(0)
    h = torch.randn(_RUNTIME_INDEX_ROWS, _RUNTIME_INDEX_WIDTH, device="txda")
    idx = torch.randperm(_RUNTIME_INDEX_ROWS, device="txda", dtype=torch.int32)
    return h, idx


def test_runtime_index_gathers_rows(txda_device: int):
    import torch

    kernel = tilelang.compile(runtime_row_gather_kernel, execution_backend="txda")
    h, idx = _runtime_index_inputs()
    out = torch.full_like(h, -1.0)
    kernel(h, idx, out)
    torch.txda.synchronize()
    assert torch.equal(out, h[idx.long()])


def test_runtime_index_scatters_rows(txda_device: int):
    import torch

    kernel = tilelang.compile(runtime_row_scatter_kernel, execution_backend="txda")
    h, idx = _runtime_index_inputs()
    out = torch.full_like(h, -1.0)
    kernel(h, idx, out)
    torch.txda.synchronize()
    reference = torch.empty_like(h)
    reference[idx.long()] = h
    assert torch.equal(out, reference)


def test_runtime_index_gather_under_a_runtime_count(txda_device: int):
    import torch

    kernel = tilelang.compile(runtime_row_gather_loop_kernel, execution_backend="txda")
    h, idx = _runtime_index_inputs()
    for count in (0, 1, 4, _RUNTIME_INDEX_ROWS):
        out = torch.full_like(h, -1.0)
        kernel(h, idx, out, count)
        torch.txda.synchronize()
        if count:
            assert torch.equal(out[:count], h[idx[:count].long()]), f"count {count}"
        assert torch.equal(out[count:], torch.full_like(out[count:], -1.0)), f"count {count}"


def test_runtime_index_table_staged_to_spm(txda_device: int):
    import torch

    kernel = tilelang.compile(runtime_row_gather_staged_kernel, execution_backend="txda")
    h, idx = _runtime_index_inputs()
    out = torch.full_like(h, -1.0)
    kernel(h, idx, out)
    torch.txda.synchronize()
    assert torch.equal(out, h[idx.long()])
