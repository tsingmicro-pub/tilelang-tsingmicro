# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Second-backend spike: lower the backend-neutral xta interface to host MLIR.

The tests emit real TileLang kernels to the xta interface, lower them with
`--xta-to-cpu`, finish the standard MLIR-to-LLVM pipeline, and execute the
result with `mlir-runner`. A generated `main` fills the kernel arguments with
`flat_index + 0.5`, calls the kernel, and returns the sum of the output
argument as f32 (the runner only supports a single f32 result).
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

import tilelang.language as T
from tilelang.tsingmicro.emit.emitter import emit_prim_func

ROOT = Path(__file__).resolve().parents[3]
LLVM = Path(os.environ.get("LLVM_SYSPATH", ""))


def _tsm_opt() -> Path | None:
    candidate = ROOT / "build-tsm-opt" / "bin" / "tsm-opt"
    return candidate if candidate.is_file() else None


def _mlir_tool(name: str) -> Path | None:
    candidate = LLVM / "bin" / name
    return candidate if candidate.is_file() else None


# --- kernels under test ----------------------------------------------------


@T.prim_func
def copy_kernel(A: T.Tensor((16,), T.float32), C: T.Tensor((16,), T.float32)):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        c = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        T.copy(a, c)
        T.copy(c, C)


@T.prim_func
def scalar_elementwise_kernel(A: T.Tensor((16,), T.float32), C: T.Tensor((16,), T.float32)):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        c = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        for i in T.Parallel(16):
            c[i] = a[i] * 2.0
        T.copy(c, C)


@T.prim_func
def inner_broadcast_kernel(
    A: T.Tensor((4, 8), T.float32),
    B: T.Tensor((8,), T.float32),
    C: T.Tensor((4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        b = T.alloc_shared((8,), T.float32)
        c = T.alloc_shared((4, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j in T.Parallel(4, 8):
            c[i, j] = a[i, j] + b[j]
        T.copy(c, C)


@T.prim_func
def axes_broadcast_kernel(
    A: T.Tensor((2, 4, 8), T.float32),
    B: T.Tensor((2, 8), T.float32),
    C: T.Tensor((2, 4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((2, 4, 8), T.float32)
        b = T.alloc_shared((2, 8), T.float32)
        c = T.alloc_shared((2, 4, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j, k in T.Parallel(2, 4, 8):
            c[i, j, k] = a[i, j, k] + b[i, k]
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
def dual_broadcast_kernel(
    A: T.Tensor((16,), T.float32),
    B: T.Tensor((8,), T.float32),
    C: T.Tensor((16, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        b = T.alloc_shared((8,), T.float32)
        c = T.alloc_shared((16, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j in T.Parallel(16, 8):
            c[i, j] = a[i] + b[j]
        T.copy(c, C)


@T.prim_func
def broadcast_left_sub_kernel(
    A: T.Tensor((4, 8), T.float32),
    B: T.Tensor((8,), T.float32),
    C: T.Tensor((4, 8), T.float32),
):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4, 8), T.float32)
        b = T.alloc_shared((8,), T.float32)
        c = T.alloc_shared((4, 8), T.float32)
        T.copy(A, a)
        T.copy(B, b)
        for i, j in T.Parallel(4, 8):
            c[i, j] = b[j] - a[i, j]
        T.copy(c, C)


@T.prim_func
def fill_kernel(A: T.Tensor((16,), T.float32), C: T.Tensor((16,), T.float32)):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        T.fill(a, 3.0)
        T.copy(a, C)


@T.prim_func
def exp_unary_kernel(A: T.Tensor((16,), T.float32), C: T.Tensor((16,), T.float32)):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        c = T.alloc_shared((16,), T.float32)
        T.copy(A, a)
        for i in T.Parallel(16):
            c[i] = T.exp(a[i])
        T.copy(c, C)


@T.prim_func
def reduce_kernel(A: T.Tensor((16,), T.float32), C: T.Tensor((1,), T.float32)):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((16,), T.float32)
        r = T.alloc_shared((1,), T.float32)
        T.copy(A, a)
        T.reduce_sum(a, r, dim=0)
        T.copy(r, C)


def _narrow_unary_kernel():
    @T.prim_func
    def kernel(A: T.Tensor((16,), T.float16), C: T.Tensor((16,), T.float16)):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((16,), T.float16)
            c = T.alloc_shared((16,), T.float16)
            T.copy(A, a)
            for i in T.Parallel(16):
                c[i] = T.exp(a[i])
            T.copy(c, C)

    return kernel


# --- MLIR harness ----------------------------------------------------------


def _shape_of(memref: str) -> list[int]:
    dims, dtype = memref.rsplit("x", 1)
    return [int(dim) for dim in dims.split("x")]


def _kernel_signature(module: str) -> list[str]:
    match = re.search(r"func\.func @\w+\((.*?)\)", module)
    assert match, module
    return re.findall(r"memref<([^>]+)>", match.group(1))


class _Emitter:
    def __init__(self):
        self.lines: list[str] = []
        self.counter = 0

    def ssa(self, prefix: str = "v") -> str:
        self.counter += 1
        return f"%{prefix}{self.counter}"

    def index_const(self, value: int) -> str:
        name = self.ssa("c")
        self.lines.append(f"  {name} = arith.constant {value} : index")
        return name


def _emit_fill(emitter: _Emitter, name: str, memref: str) -> None:
    shape = _shape_of(memref)
    emitter.lines.append(f"  {name} = memref.alloc() : memref<{memref}>")
    c0 = emitter.index_const(0)
    c1 = emitter.index_const(1)
    bounds = [emitter.index_const(dim) for dim in shape]
    ivs: list[str] = []

    def loops(dim: int) -> None:
        if dim == len(shape):
            flat = ivs[0]
            for index in range(1, len(shape)):
                product = emitter.ssa()
                emitter.lines.append(f"  {product} = arith.muli {flat}, {bounds[index]} : index")
                summed = emitter.ssa()
                emitter.lines.append(f"  {summed} = arith.addi {product}, {ivs[index]} : index")
                flat = summed
            cast = emitter.ssa()
            emitter.lines.append(f"  {cast} = arith.index_cast {flat} : index to i32")
            as_float = emitter.ssa()
            emitter.lines.append(f"  {as_float} = arith.sitofp {cast} : i32 to f32")
            half = emitter.ssa()
            emitter.lines.append(f"  {half} = arith.constant 5.0e-01 : f32")
            shifted = emitter.ssa()
            emitter.lines.append(f"  {shifted} = arith.addf {as_float}, {half} : f32")
            indices = ", ".join(ivs)
            emitter.lines.append(f"  memref.store {shifted}, {name}[{indices}] : memref<{memref}>")
            return
        iv = emitter.ssa("i")
        emitter.lines.append(f"  scf.for {iv} = {c0} to {bounds[dim]} step {c1} {{")
        ivs.append(iv)
        loops(dim + 1)
        ivs.pop()
        emitter.lines.append("  }")

    loops(0)


def _emit_sum(emitter: _Emitter, name: str, memref: str) -> str:
    shape = _shape_of(memref)
    c0 = emitter.index_const(0)
    c1 = emitter.index_const(1)
    bounds = [emitter.index_const(dim) for dim in shape]
    acc = emitter.ssa("acc")
    emitter.lines.append(f"  {acc} = memref.alloca() : memref<1xf32>")
    zero = emitter.ssa()
    emitter.lines.append(f"  {zero} = arith.constant 0.0 : f32")
    emitter.lines.append(f"  memref.store {zero}, {acc}[{c0}] : memref<1xf32>")
    ivs: list[str] = []

    def loops(dim: int) -> None:
        if dim == len(shape):
            indices = ", ".join(ivs)
            value = emitter.ssa()
            emitter.lines.append(f"  {value} = memref.load {name}[{indices}] : memref<{memref}>")
            current = emitter.ssa()
            emitter.lines.append(f"  {current} = memref.load {acc}[{c0}] : memref<1xf32>")
            summed = emitter.ssa()
            emitter.lines.append(f"  {summed} = arith.addf {current}, {value} : f32")
            emitter.lines.append(f"  memref.store {summed}, {acc}[{c0}] : memref<1xf32>")
            return
        iv = emitter.ssa("i")
        emitter.lines.append(f"  scf.for {iv} = {c0} to {bounds[dim]} step {c1} {{")
        ivs.append(iv)
        loops(dim + 1)
        ivs.pop()
        emitter.lines.append("  }")

    loops(0)
    result = emitter.ssa("r")
    emitter.lines.append(f"  {result} = memref.load {acc}[{c0}] : memref<1xf32>")
    return result


def _wrap_main(module: str) -> str:
    signature = _kernel_signature(module)
    symbol = re.search(r"func\.func @(\w+)\(", module).group(1)
    emitter = _Emitter()
    emitter.lines.append("func.func @main() -> f32 {")
    names = []
    for index, memref in enumerate(signature):
        name = f"%arg{index}"
        _emit_fill(emitter, name, memref)
        names.append(name)
    types = ", ".join(f"memref<{memref}>" for memref in signature)
    emitter.lines.append(f"  call @{symbol}({', '.join(names)}) : ({types}) -> ()")
    result = _emit_sum(emitter, names[-1], signature[-1])
    emitter.lines.append(f"  return {result} : f32")
    emitter.lines.append("}")
    text = module.rstrip()
    assert text.endswith("}")
    return text[:-1] + "\n".join(emitter.lines) + "\n}\n"


def _run_cpu(kernel) -> float:
    tool = _tsm_opt()
    mlir_opt = _mlir_tool("mlir-opt")
    runner = _mlir_tool("mlir-runner")
    if tool is None or mlir_opt is None or runner is None:
        pytest.skip("tsm-opt or the LLVM MLIR tools are not available")

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        source = tmp / "kernel.mlir"
        source.write_text(emit_prim_func(kernel))
        cpu = tmp / "cpu.mlir"
        lowered = subprocess.run([str(tool), str(source), "--xta-to-cpu"], capture_output=True, text=True)
        assert lowered.returncode == 0, lowered.stderr
        cpu.write_text(_wrap_main(lowered.stdout))

        pipeline = (
            "builtin.module(convert-scf-to-cf,convert-cf-to-llvm,"
            "convert-arith-to-llvm,convert-index-to-llvm,convert-math-to-llvm,"
            "finalize-memref-to-llvm,convert-func-to-llvm,reconcile-unrealized-casts)"
        )
        llvm_ir = tmp / "llvm.mlir"
        converted = subprocess.run(
            [str(mlir_opt), str(cpu), f"--pass-pipeline={pipeline}", "-o", str(llvm_ir)],
            capture_output=True,
            text=True,
        )
        assert converted.returncode == 0, converted.stderr

        libraries = ",".join(str(LLVM / "lib" / name) for name in ("libmlir_runner_utils.so", "libmlir_c_runner_utils.so"))
        executed = subprocess.run(
            [
                str(runner),
                str(llvm_ir),
                "-e",
                "main",
                "--entry-point-result=f32",
                f"--shared-libs={libraries}",
            ],
            capture_output=True,
            text=True,
        )
        assert executed.returncode == 0, executed.stderr
        return float(executed.stdout.strip())


def _fill_pattern(shape: list[int]) -> list[float]:
    count = 1
    for dim in shape:
        count *= dim
    return [index + 0.5 for index in range(count)]


def _sum_with_broadcast(shape, broadcast_shape, axes=None, prefix=False):
    """Sum `a[flat] + b[broadcast index]` over the output shape."""
    a_values = _fill_pattern(shape)
    b_values = _fill_pattern(broadcast_shape)

    def b_index(indices):
        if axes is not None:
            pieces = [indices[axis] for axis in axes]
        elif prefix:
            pieces = indices[: len(broadcast_shape)]
        else:
            pieces = indices[len(shape) - len(broadcast_shape) :]
        flat = 0
        for index, extent in zip(pieces, broadcast_shape):
            flat = flat * extent + index
        return flat

    total = 0.0
    indices = [0] * len(shape)
    for flat_a in range(len(a_values)):
        remainder = flat_a
        for dim in range(len(shape) - 1, -1, -1):
            indices[dim] = remainder % shape[dim]
            remainder //= shape[dim]
        total += a_values[flat_a] + b_values[b_index(indices)]
    return total


# --- tests -----------------------------------------------------------------


def test_second_backend_copy():
    expected = sum(_fill_pattern([16]))
    assert abs(_run_cpu(copy_kernel) - expected) < 1e-3


def test_second_backend_scalar_elementwise():
    expected = sum(value * 2.0 for value in _fill_pattern([16]))
    assert abs(_run_cpu(scalar_elementwise_kernel) - expected) < 1e-3


def test_second_backend_inner_broadcast():
    expected = _sum_with_broadcast([4, 8], [8])
    assert abs(_run_cpu(inner_broadcast_kernel) - expected) < 1e-3


def test_second_backend_outer_broadcast():
    expected = _sum_with_broadcast([4, 8], [4], prefix=True)
    assert abs(_run_cpu(outer_broadcast_kernel) - expected) < 1e-3


def test_second_backend_fill():
    assert abs(_run_cpu(fill_kernel) - 16 * 3.0) < 1e-3


def test_second_backend_axes_broadcast():
    expected = _sum_with_broadcast([2, 4, 8], [2, 8], axes=[0, 2])
    assert abs(_run_cpu(axes_broadcast_kernel) - expected) < 1e-3


def test_second_backend_dual_broadcast():
    # K82: two broadcast operands expand into the output buffer; verify the
    # in-place expansion produces the right values.
    a = _fill_pattern([16])
    b = _fill_pattern([8])
    expected = sum(a[i] + b[j] for i in range(16) for j in range(8))
    assert abs(_run_cpu(dual_broadcast_kernel) - expected) < 1e-3


def test_second_backend_broadcast_left_sub():
    # K82: a non-commutative op with the broadcast on the left must keep the
    # operand order (b - a, not a - b).
    a = _fill_pattern([4, 8])
    b = _fill_pattern([8])
    expected = sum(b[j] - a[i * 8 + j] for i in range(4) for j in range(8))
    assert abs(_run_cpu(broadcast_left_sub_kernel) - expected) < 1e-3


def test_second_backend_unary():
    import math

    import numpy as np

    # The generated main accumulates the checksum in f32, so mirror that.
    acc = np.float32(0.0)
    for value in _fill_pattern([16]):
        acc = np.float32(acc + np.float32(math.exp(value)))
    expected = float(acc)
    actual = _run_cpu(exp_unary_kernel)
    assert abs(actual - expected) <= 1e-6 * abs(expected) + 1.0


def test_second_backend_rejects_unsupported_op():
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt is not built")
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "kernel.mlir"
        source.write_text(emit_prim_func(reduce_kernel))
        completed = subprocess.run([str(tool), str(source), "--xta-to-cpu"], capture_output=True, text=True)
    assert completed.returncode != 0
    assert "does not support" in completed.stderr
    assert "reduce" in completed.stderr


def test_second_backend_rejects_narrow_unary():
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt is not built")
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "kernel.mlir"
        source.write_text(emit_prim_func(_narrow_unary_kernel()))
        completed = subprocess.run([str(tool), str(source), "--xta-to-cpu"], capture_output=True, text=True)
    assert completed.returncode != 0
    assert "f32 unary only" in completed.stderr


def test_second_backend_rejects_non_row_major_layout():
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt is not built")
    import tempfile

    text = """module {
  func.func @kernel(%arg0: memref<16xf32>, %arg1: memref<16xf32>) {
    %0 = xta.alloc {alignment = 256 : i64, layout = #xta.layout<"swizzled">, memory_space = 1 : i32} : memref<16xf32>
    xta.copy %arg0, %0 {layout = #xta.layout<"row_major">} : memref<16xf32> to memref<16xf32>
    xta.copy %0, %arg1 {layout = #xta.layout<"row_major">} : memref<16xf32> to memref<16xf32>
    return
  }
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "kernel.mlir"
        source.write_text(text)
        completed = subprocess.run([str(tool), str(source), "--xta-to-cpu"], capture_output=True, text=True)
    assert completed.returncode != 0
    assert "row_major" in completed.stderr


def test_xta_interface_is_backend_neutral():
    # Genericity check: the shared interface IR carries no TX81 operation or
    # CRT symbol.
    for kernel in (copy_kernel, inner_broadcast_kernel, axes_broadcast_kernel):
        text = emit_prim_func(kernel)
        assert "xta." in text
        assert "tx81." not in text
        assert "llvm.call @__" not in text
