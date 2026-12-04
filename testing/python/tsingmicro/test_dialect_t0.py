# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _load_native():
    loader_path = Path(__file__).resolve().parents[3] / "tilelang" / "tsingmicro" / "emit" / "_loader.py"
    spec = importlib.util.spec_from_file_location("_tsm_mlir_loader", loader_path)
    assert spec is not None and spec.loader is not None
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    try:
        return loader.load_native()
    except ImportError as error:
        pytest.skip(str(error))


@pytest.fixture(scope="module")
def native():
    return _load_native()


def test_builder_constructs_and_verifies(native):
    builder = native.TileBuilder()
    builder.program_id(0)
    src = builder.alloc([16], "f32", "shared", 256, "row_major")
    dst = builder.alloc([16], "f32", "shared", 256, "row_major")
    builder.copy(src, dst, "row_major")
    builder.sync()

    text = builder.verify_and_print()
    assert "xta.program_id" in text
    assert "xta.alloc" in text
    assert "xta.copy" in text
    assert "xta.sync" in text
    assert "memref<16xf32>" in text


def test_builder_fill(native):
    builder = native.TileBuilder()
    dst = builder.alloc([16], "f32", "shared", 256, "row_major")
    builder.fill(dst, 0.0)
    text = builder.verify_and_print()
    assert "xta.fill" in text
    assert "memref<16xf32>" in text


def test_builder_kernel_buffer_parameters(native):
    builder = native.TileBuilder()
    src = builder.buffer_param([16], "f32")
    dst = builder.buffer_param([16], "f32")
    shared = builder.alloc([16], "f32", "shared", 256, "row_major")
    builder.copy(src, shared, "row_major")
    builder.copy(shared, dst, "row_major")

    text = builder.verify_and_print()
    assert "@kernel(%arg0: memref<16xf32>, %arg1: memref<16xf32>)" in text
    assert "xta.copy %arg0" in text
    assert ", %arg1 {" in text


def test_builder_kernel_scalar_parameter(native):
    builder = native.TileBuilder()
    builder.buffer_param([16], "f32")
    builder.scalar_param("i32")

    text = builder.verify_and_print()
    assert "@kernel(%arg0: memref<16xf32>, %arg1: i32)" in text


def test_builder_rejects_invalid_buffer_parameter(native):
    builder = native.TileBuilder()
    with pytest.raises(RuntimeError):
        builder.buffer_param([16], "f64")
    with pytest.raises(RuntimeError):
        builder.buffer_param([], "f32")
    with pytest.raises(RuntimeError):
        builder.buffer_param([0], "f32")


def test_builder_rejects_invalid_scalar_parameter(native):
    builder = native.TileBuilder()
    with pytest.raises(RuntimeError):
        builder.scalar_param("f64")


def test_builder_rejects_unknown_dtype(native):
    builder = native.TileBuilder()
    with pytest.raises(RuntimeError):
        builder.alloc([16], "f64", "shared", 0, "")


def test_builder_rejects_invalid_value_handle(native):
    builder = native.TileBuilder()
    with pytest.raises(RuntimeError):
        builder.copy(0, 1, "")


def test_builder_runs_standard_pipeline(native):
    builder = native.TileBuilder()
    builder.sync()
    text = builder.run_pipeline(["canonicalize"])
    assert "xta.sync" in text


def test_main_package_light_import(native):
    repo_root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    env["TSM_MLIR_ONLY"] = "1"
    env["TSM_MLIR_LIB"] = str(Path(native.__file__))
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    code = (
        "import tilelang\n"
        "from tilelang.tsingmicro.emit import TileBuilder\n"
        "builder = TileBuilder()\n"
        "builder.sync()\n"
        "text = builder.verify_and_print()\n"
        "assert 'xta.sync' in text\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
