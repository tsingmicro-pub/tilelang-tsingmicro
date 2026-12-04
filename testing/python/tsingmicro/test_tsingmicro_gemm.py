# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

import os
import re
import subprocess
from pathlib import Path

import pytest

import tilelang
import tilelang.language as T
from tilelang.tsingmicro.emit.emitter import EmitError, emit_prim_func

ROOT = Path(__file__).resolve().parents[3]


def _gemm_kernel(m, n, k, dtype=T.float16, accum=T.float32, transpose_a=False, transpose_b=False):
    # Stored layouts follow the TileLang convention: a transposed operand is
    # materialized already transposed, so the kernel only sees the stored
    # [K, M] / [N, K] shape.
    a_shape = (k, m) if transpose_a else (m, k)
    b_shape = (n, k) if transpose_b else (k, n)

    @T.prim_func
    def kernel(
        A: T.Tensor(a_shape, dtype),
        B: T.Tensor(b_shape, dtype),
        C: T.Tensor((m, n), accum),
    ):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared(a_shape, dtype)
            b = T.alloc_shared(b_shape, dtype)
            c = T.alloc_fragment((m, n), accum)
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, c, transpose_A=transpose_a, transpose_B=transpose_b, clear_accum=True)
            T.copy(c, C)

    return kernel


# Device cases build their kernel from (m, n, k, dtype, transposes) so the same
# shape table covers f16, bf16, and f32 without per-dtype kernel copies.
_GEMM_TEST_DTYPES = {"float16": T.float16, "bfloat16": T.bfloat16, "float32": T.float32}

gemm_64_kernel = _gemm_kernel(64, 64, 64)
gemm_16_kernel = _gemm_kernel(16, 16, 16)
# M is a non-channel axis, so it carries no alignment constraint and may be any
# extent in [4, 16384]. A and C simply grow; no relayout is needed. (A
# transposed makes M a channel axis, which is re-laid when it does not match a
# tier.)
gemm_m128_kernel = _gemm_kernel(128, 16, 16)
gemm_m128_n64k64_kernel = _gemm_kernel(128, 64, 64)
gemm_m256_kernel = _gemm_kernel(256, 16, 16)
gemm_rect_kernel = _gemm_kernel(32, 16, 64)
# K > 64 re-lays A into the engine's blocked (K/64, M, 64) channel layout.
gemm_k128_kernel = _gemm_kernel(16, 16, 128)
gemm_k128_square_kernel = _gemm_kernel(64, 64, 128)
gemm_k256_kernel = _gemm_kernel(64, 64, 256)
gemm_trans_a_k128_kernel = _gemm_kernel(16, 16, 128, transpose_a=True)

# Non-square dims exercise every transpose combination: A channel is K (M when
# transposed), B channel is N (K when transposed), and C channel is always N.
gemm_trans_a_kernel = _gemm_kernel(32, 16, 64, transpose_a=True)
gemm_trans_b_kernel = _gemm_kernel(32, 16, 64, transpose_b=True)
gemm_trans_ab_kernel = _gemm_kernel(32, 16, 64, transpose_a=True, transpose_b=True)

# K = 100 does not divide into whole 64-wide blocks: A is re-laid with a padded
# 64-wide remainder block.
gemm_k100_kernel = _gemm_kernel(4, 4, 100)
# M beyond the old 256 bound; it is a non-channel axis and just grows A and C.
gemm_m512_kernel = _gemm_kernel(512, 16, 16)


# SPM capacity is per tile (3 MiB minus reserved windows), so the allocator
# must reject an oversized allocation or lowering scratch at compile time,
# before any launch.
@T.prim_func
def gemm_oversized_shared_kernel(A: T.Tensor((4096, 1024), T.float16)):
    with T.Kernel(1, threads=32):
        a = T.alloc_shared((4096, 1024), T.float16)
        T.copy(A, a)


@T.prim_func
def gemm_scratch_overflow_kernel(
    A: T.Tensor((256, 256), T.float16),
    B: T.Tensor((256, 256), T.float16),
    F: T.Tensor((1300000,), T.float16),
):
    # The shared buffers fit on their own (the allocator reuses the freed fill
    # buffer for A and B), but the K=256 GEMM's channel-norm scratches push the
    # function past the capacity.
    with T.Kernel(1, threads=32):
        f = T.alloc_shared((1300000,), T.float16)
        a = T.alloc_shared((256, 256), T.float16)
        b = T.alloc_shared((256, 256), T.float16)
        c = T.alloc_fragment((256, 256), T.float32)
        T.copy(F, f)
        T.copy(A, a)
        T.copy(B, b)
        T.gemm(a, b, c, clear_accum=True)


# Partial channel extents: N = 100 pads B's channel and dechannel-normalizes C;
# transposed A [K, M] = [64, 100] pads its M channel.
gemm_n100_kernel = _gemm_kernel(32, 100, 64)
gemm_trans_a_m100_kernel = _gemm_kernel(100, 16, 64, transpose_a=True)

# N > 64 re-lays B into the blocked (N/64, K, 64) layout and dechannel-
# normalizes the blocked C accumulator back into the row-major C fragment.
gemm_n128_kernel = _gemm_kernel(16, 128, 16)
gemm_n128_square_kernel = _gemm_kernel(64, 128, 64)
gemm_n128_k128_kernel = _gemm_kernel(16, 128, 128)
gemm_n256_kernel = _gemm_kernel(64, 256, 64)
# Large M combines with the N > 64 channel-norm path.
gemm_m128_n128_kernel = _gemm_kernel(128, 128, 16)
# N > 64 combined with transposes. Each operand is channel-normalized only
# when its own channel extent exceeds 64, so these exercise every combination.
gemm_trans_a_n128_kernel = _gemm_kernel(32, 128, 64, transpose_a=True)
gemm_trans_b_n128_kernel = _gemm_kernel(32, 128, 64, transpose_b=True)

# T4.4b: transposes combine with K > 64 and/or N > 64. The channel axis is A's
# K (M when transposed), B's N (K when transposed), and C's N.
# gemm_trans_a_k128_kernel above: A channel = M = 16, B channel = N = 16, so
# it needs no channel norm at all despite K = 128.
# B channel = K = 16 -> no B norm; only C's N = 128 needs dechannel.
gemm_trans_b_n128_k16_kernel = _gemm_kernel(16, 128, 16, transpose_b=True)
# A channel = M = 16 (no norm); B channel = N = 128 -> B norm; C dechannel.
gemm_trans_a_k128_n128_kernel = _gemm_kernel(16, 128, 128, transpose_a=True)
# A channel = M = 16 (no norm); B stored [N,K] channel = K = 128 -> B norm.
gemm_trans_ab_k128_n128_kernel = _gemm_kernel(16, 128, 128, transpose_a=True, transpose_b=True)
# A channel = K = 128 -> A norm; B stored [N,K] channel = K = 128 -> B norm.
gemm_trans_b_k128_n16_kernel = _gemm_kernel(16, 16, 128, transpose_b=True)
# Partial channel extent on a transposed B: stored [N,K] = [16,100]. A is also
# transposed so its channel is M = 16 and the B channel is the only one that
# needs a padded remainder block.
gemm_trans_b_k100_kernel = _gemm_kernel(16, 16, 100, transpose_a=True, transpose_b=True)

# N and K may grow to the engine limit: the blocked channel layout then has
# many 64-wide blocks. The per-tile SPM capacity check remains the capacity
# gate.
gemm_k512_kernel = _gemm_kernel(16, 16, 512)
gemm_k1024_kernel = _gemm_kernel(16, 16, 1024)
gemm_n512_kernel = _gemm_kernel(16, 512, 16)
gemm_n1024_kernel = _gemm_kernel(16, 1024, 16)
gemm_n512_k512_kernel = _gemm_kernel(16, 512, 512)
# Beyond the old 1024 bound: these still fit the per-tile SPM budget.
gemm_k2048_kernel = _gemm_kernel(16, 16, 2048)
gemm_n2048_kernel = _gemm_kernel(16, 2048, 16)
# This combination does not fit the per-tile SPM budget: the shared A, B, and C
# buffers alone request more than the 2,949,120-byte capacity.
gemm_oversized_n1024_k1024_kernel = _gemm_kernel(256, 1024, 1024)

# T4.5: the NE reads and writes 256-byte SPM bank words. Small operand
# buffers, and small buffers allocated before an operand, used to land off the
# bank boundary and silently compute wrong results.
gemm_4_kernel = _gemm_kernel(4, 4, 4)
gemm_8_kernel = _gemm_kernel(8, 8, 8)


def _gemm_bias_before_c_kernel(m, n, k):
    # The 64-byte bias buffer is allocated before C; with 64-byte allocation
    # alignment it used to push the accumulator off the 256-byte boundary.
    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), T.float16),
        B: T.Tensor((k, n), T.float16),
        Bias: T.Tensor((n,), T.float32),
        C: T.Tensor((m, n), T.float32),
    ):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((m, k), T.float16)
            b = T.alloc_shared((k, n), T.float16)
            bias = T.alloc_shared((n,), T.float32)
            c = T.alloc_fragment((m, n), T.float32)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(Bias, bias)
            T.gemm(a, b, c, clear_accum=True)
            T.sync_threads()
            for i, j in T.Parallel(m, n):
                c[i, j] = c[i, j] + bias[j]
            T.sync_threads()
            T.copy(c, C)

    return kernel


def _gemm_scratch_shift_kernel(m, n, k, transpose_a=False, transpose_b=False):
    # A 64-byte buffer allocated after A/B/C moves the channel-norm scratch
    # start; the scratch must still be 256-byte aligned.
    a_shape = (k, m) if transpose_a else (m, k)
    b_shape = (n, k) if transpose_b else (k, n)

    @T.prim_func
    def kernel(
        A: T.Tensor(a_shape, T.float16),
        B: T.Tensor(b_shape, T.float16),
        Pad: T.Tensor((16,), T.float32),
        C: T.Tensor((m, n), T.float32),
    ):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared(a_shape, T.float16)
            b = T.alloc_shared(b_shape, T.float16)
            c = T.alloc_fragment((m, n), T.float32)
            pad = T.alloc_shared((16,), T.float32)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(Pad, pad)
            T.gemm(a, b, c, transpose_A=transpose_a, transpose_B=transpose_b, clear_accum=True)
            T.copy(c, C)

    return kernel


gemm_bias_before_c_kernel = _gemm_bias_before_c_kernel(16, 16, 16)
gemm_a_scratch_shift_kernel = _gemm_scratch_shift_kernel(16, 16, 128)
gemm_b_scratch_shift_kernel = _gemm_scratch_shift_kernel(16, 16, 128, transpose_a=True, transpose_b=True)
gemm_c_scratch_shift_kernel = _gemm_scratch_shift_kernel(16, 128, 16)


def _gemm_epilogue_kernel(m, n, k, pattern, transpose_a=False, transpose_b=False, scale=2.0):
    # T4.6: bias/scale/relu run as a tile elementwise pass on the C fragment
    # after T.gemm. The engine's fused bias/scale/relu parameters are not used.
    a_shape = (k, m) if transpose_a else (m, k)
    b_shape = (n, k) if transpose_b else (k, n)

    @T.prim_func
    def kernel(
        A: T.Tensor(a_shape, T.float16),
        B: T.Tensor(b_shape, T.float16),
        Bias: T.Tensor((n,), T.float32),
        Scale: T.Tensor((n,), T.float32),
        C: T.Tensor((m, n), T.float32),
    ):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared(a_shape, T.float16)
            b = T.alloc_shared(b_shape, T.float16)
            c = T.alloc_fragment((m, n), T.float32)
            bias = T.alloc_shared((n,), T.float32)
            scale_v = T.alloc_shared((n,), T.float32)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(Bias, bias)
            T.copy(Scale, scale_v)
            T.gemm(a, b, c, transpose_A=transpose_a, transpose_B=transpose_b, clear_accum=True)
            if pattern == "relu":
                for i, j in T.Parallel(m, n):
                    c[i, j] = T.max(c[i, j], 0)
            elif pattern == "bias":
                for i, j in T.Parallel(m, n):
                    c[i, j] = c[i, j] + bias[j]
            elif pattern == "scalar":
                for i, j in T.Parallel(m, n):
                    c[i, j] = c[i, j] * scale
            elif pattern == "colscale":
                for i, j in T.Parallel(m, n):
                    c[i, j] = c[i, j] * scale_v[j]
            elif pattern == "bias_relu":
                for i, j in T.Parallel(m, n):
                    c[i, j] = T.max(c[i, j] + bias[j], 0)
            elif pattern == "full":
                for i, j in T.Parallel(m, n):
                    c[i, j] = T.max(c[i, j] * scale + bias[j], 0)
            T.copy(c, C)

    return kernel


gemm_epilogue_bias_relu_kernel = _gemm_epilogue_kernel(16, 16, 16, "bias_relu")


def _gemm_accumulate_kernel(m, n, k, dtype=T.float16, accum=T.float32, transpose_a=False, transpose_b=False):
    # Two sequential GEMMs accumulate into the same C fragment: the first
    # overwrites it (clear_accum=True), the second reads it and adds its
    # product (clear_accum=False).
    a_shape = (k, m) if transpose_a else (m, k)
    b_shape = (n, k) if transpose_b else (k, n)

    @T.prim_func
    def kernel(
        A1: T.Tensor(a_shape, dtype),
        B1: T.Tensor(b_shape, dtype),
        A2: T.Tensor(a_shape, dtype),
        B2: T.Tensor(b_shape, dtype),
        C: T.Tensor((m, n), accum),
    ):
        with T.Kernel(1, threads=32):
            a1 = T.alloc_shared((m, k), dtype)
            b1 = T.alloc_shared((k, n), dtype)
            a2 = T.alloc_shared((m, k), dtype)
            b2 = T.alloc_shared((k, n), dtype)
            c = T.alloc_fragment((m, n), accum)
            T.copy(A1, a1)
            T.copy(B1, b1)
            T.gemm(a1, b1, c, transpose_A=transpose_a, transpose_B=transpose_b, clear_accum=True)
            T.copy(A2, a2)
            T.copy(B2, b2)
            T.gemm(a2, b2, c, transpose_A=transpose_a, transpose_B=transpose_b, clear_accum=False)
            T.copy(c, C)

    return kernel


def _gemm_preinit_accumulate_kernel(m, n, k, dtype=T.float16, accum=T.float32):
    # Prime the fragment from a global buffer, then accumulate the product on
    # top of it.
    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((k, n), dtype),
        C_in: T.Tensor((m, n), accum),
        C: T.Tensor((m, n), accum),
    ):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((m, k), dtype)
            b = T.alloc_shared((k, n), dtype)
            c = T.alloc_fragment((m, n), accum)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(C_in, c)
            T.gemm(a, b, c, clear_accum=False)
            T.copy(c, C)

    return kernel


gemm_two_accum_kernel = _gemm_accumulate_kernel(16, 16, 16)
gemm_preinit_accum_kernel = _gemm_preinit_accumulate_kernel(16, 16, 16)
# N > 64 accumulates in the blocked C scratch: the pre-initialized C is
# channel-normalized into it first, then dechannel-normalized back.
gemm_n128_two_accum_kernel = _gemm_accumulate_kernel(16, 128, 16)
gemm_n128_preinit_accum_kernel = _gemm_preinit_accumulate_kernel(16, 128, 16)
# Accumulation with a large C channel and a transposed B: C is pre-normalized
# into the blocked scratch and dechannel-normalized back, independent of the
# transpose flags.
gemm_n128_trans_b_two_accum_kernel = _gemm_accumulate_kernel(16, 128, 128, transpose_b=True)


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


def test_emit_gemm():
    text = emit_prim_func(gemm_64_kernel)
    assert "xta.gemm" in text
    assert "m = 64 : i64" in text
    assert "n = 64 : i64" in text
    assert "k = 64 : i64" in text
    assert "accumulate = false" in text
    assert "transpose_a = false" in text
    assert "transpose_b = false" in text


def test_emit_gemm_m256():
    text = emit_prim_func(gemm_m256_kernel)
    assert "xta.gemm" in text
    assert "m = 256 : i64" in text


def test_lower_gemm_m512(tmp_path):
    # M = 512 is beyond the old 256 bound but within the engine's 16384 limit.
    text = _lower(tmp_path, gemm_m512_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "dims = [512, 16, 16]" in text.stdout


def test_gemm_rejects_oversized_shared_allocation(tmp_path):
    text = _lower(tmp_path, gemm_oversized_shared_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode != 0
    # 4096 * 1024 f16 elements = 8 MiB, past the 2,949,120-byte capacity.
    assert "SPM allocation exceeds the per-core capacity" in text.stderr
    assert "8388608 bytes requested" in text.stderr
    assert "capacity 2949120" in text.stderr


def test_gemm_rejects_scratch_overflow(tmp_path):
    text = _lower(tmp_path, gemm_scratch_overflow_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode != 0
    # The shared buffers fit, but the K > 64 GEMM scratch does not. Buffer
    # liveness reuse (T5.2) lowers the shared peak, so the first overflowing
    # operand can be A or B depending on the layout; either is a valid gate.
    assert "SPM allocation exceeds the per-core capacity" in text.stderr
    assert "scratch" in text.stderr
    assert "M=256" in text.stderr and "K=256" in text.stderr
    assert "capacity 2949120" in text.stderr


def test_lower_gemm_m128_n64k64(tmp_path):
    text = _lower(tmp_path, gemm_m128_n64k64_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "dims = [128, 64, 64]" in text.stdout
    # M is not a channel axis, so no relayout is introduced.
    assert "tx81.channel_norm" not in text.stdout
    assert "tx81.dechannel_norm" not in text.stdout


def test_lower_gemm_m128_n128_uses_n_channel_norm(tmp_path):
    text = _lower(tmp_path, gemm_m128_n128_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "dims = [128, 16, 128]" in text.stdout
    assert "shape = [1, 1, 16, 128]" in text.stdout
    assert "shape = [1, 1, 128, 128]" in text.stdout
    assert "tx81.dechannel_norm" in text.stdout


def test_emit_gemm_transposes():
    text = emit_prim_func(gemm_trans_ab_kernel)
    assert "xta.gemm" in text
    assert "m = 32 : i64" in text
    assert "n = 16 : i64" in text
    assert "k = 64 : i64" in text
    assert "transpose_a = true" in text
    assert "transpose_b = true" in text


def test_lower_gemm(tmp_path):
    text = _lower(tmp_path, gemm_64_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "tx81.gemm" in text.stdout
    assert "dims = [64, 64, 64]" in text.stdout
    # enTransB is the inverse of TileLang transpose_B.
    assert "en_trans_b = 1 : i32" in text.stdout
    assert "en_psum = 0 : i32" in text.stdout
    assert "src_fmt = 2 : i32" in text.stdout
    assert "dst_fmt = 5 : i32" in text.stdout


def test_lower_gemm_dims_order(tmp_path):
    text = _lower(tmp_path, gemm_rect_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    # The engine takes dims as [M, K, N], not [M, N, K].
    assert "dims = [32, 64, 16]" in text.stdout


def test_lower_gemm_to_crt(tmp_path):
    text = _lower(
        tmp_path,
        gemm_64_kernel,
        "--xta-spm-allocate",
        "--xta-to-tx81",
        "--tx81-to-llvm",
    )
    assert text.returncode == 0, text.stderr
    assert "llvm.call @__Gemm" in text.stdout


def test_lower_gemm_k128_channel_norm(tmp_path):
    text = _lower(tmp_path, gemm_k128_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "tx81.channel_norm" in text.stdout
    # A[M,K] maps to NHWC (n=1, h=1, w=M, c=K); c0 is 0 because K % 64 == 0.
    assert "shape = [1, 1, 16, 128]" in text.stdout
    assert "c0_align = 0 : i32" in text.stdout
    assert "bit_width = 16 : i32" in text.stdout
    assert "dims = [16, 128, 16]" in text.stdout


def test_lower_gemm_k128_to_crt(tmp_path):
    text = _lower(
        tmp_path,
        gemm_k128_kernel,
        "--xta-spm-allocate",
        "--xta-to-tx81",
        "--tx81-to-llvm",
    )
    assert text.returncode == 0, text.stderr
    assert "llvm.call @__ChannelNorm" in text.stdout
    assert "llvm.call @__Gemm" in text.stdout


def test_lower_gemm_k64_skips_channel_norm(tmp_path):
    text = _lower(tmp_path, gemm_64_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "tx81.channel_norm" not in text.stdout
    assert "tx81.dechannel_norm" not in text.stdout


def test_emit_gemm_n128():
    text = emit_prim_func(gemm_n128_kernel)
    assert "xta.gemm" in text
    assert "n = 128 : i64" in text


def test_lower_gemm_n128_channel_norm(tmp_path):
    text = _lower(tmp_path, gemm_n128_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    # B[K,N] maps to NHWC (n=1, h=1, w=K, c=N), and the blocked C is
    # dechannel-normalized with (n=1, h=1, w=M, c=N). N % 64 == 0, so c0 is 0.
    assert "tx81.channel_norm" in text.stdout
    assert "tx81.dechannel_norm" in text.stdout
    assert text.stdout.count("shape = [1, 1, 16, 128]") == 2
    assert "bit_width = 16 : i32" in text.stdout
    assert "bit_width = 32 : i32" in text.stdout
    assert "dims = [16, 16, 128]" in text.stdout


def test_lower_gemm_n128_to_crt(tmp_path):
    text = _lower(
        tmp_path,
        gemm_n128_kernel,
        "--xta-spm-allocate",
        "--xta-to-tx81",
        "--tx81-to-llvm",
    )
    assert text.returncode == 0, text.stderr
    assert "llvm.call @__ChannelNorm" in text.stdout
    assert "llvm.call @__DechannelNorm" in text.stdout
    assert "llvm.call @__Gemm" in text.stdout


def test_lower_gemm_n128_accumulate(tmp_path):
    text = _lower(tmp_path, gemm_n128_two_accum_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    # Two B channel norms plus one pre-normalized C; both GEMMs dechannel.
    assert text.stdout.count("tx81.channel_norm") == 3
    assert text.stdout.count("tx81.dechannel_norm") == 2
    assert text.stdout.count("en_psum = 0 : i32") == 1
    assert text.stdout.count("en_psum = 1 : i32") == 1


def test_emit_gemm_k1024():
    text = emit_prim_func(gemm_k1024_kernel)
    assert "xta.gemm" in text
    assert "k = 1024 : i64" in text


def test_lower_gemm_k1024_channel_norm(tmp_path):
    text = _lower(tmp_path, gemm_k1024_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "tx81.channel_norm" in text.stdout
    # A[M,K] maps to NHWC (n=1, h=1, w=M, c=K); K % 64 == 0 so c0 is 0.
    assert "shape = [1, 1, 16, 1024]" in text.stdout
    assert "c0_align = 0 : i32" in text.stdout
    assert "bit_width = 16 : i32" in text.stdout
    assert "dims = [16, 1024, 16]" in text.stdout


def test_lower_gemm_k512_channel_norm(tmp_path):
    text = _lower(tmp_path, gemm_k512_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "shape = [1, 1, 16, 512]" in text.stdout
    assert "dims = [16, 512, 16]" in text.stdout


def test_emit_gemm_n1024():
    text = emit_prim_func(gemm_n1024_kernel)
    assert "xta.gemm" in text
    assert "n = 1024 : i64" in text


def test_lower_gemm_n1024_channel_norm(tmp_path):
    text = _lower(tmp_path, gemm_n1024_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    # B[K,N] maps to NHWC (n=1, h=1, w=K, c=N); the blocked C is
    # dechannel-normalized with (n=1, h=1, w=M, c=N). N % 64 == 0 so c0 is 0.
    assert "tx81.channel_norm" in text.stdout
    assert "tx81.dechannel_norm" in text.stdout
    assert text.stdout.count("shape = [1, 1, 16, 1024]") == 2
    assert "dims = [16, 16, 1024]" in text.stdout


def test_lower_gemm_n512_k512_channel_norm(tmp_path):
    text = _lower(tmp_path, gemm_n512_k512_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    # A is re-laid once for K > 64 and B once for N > 64; C dechannel-normalizes.
    assert text.stdout.count("tx81.channel_norm") == 2
    assert text.stdout.count("tx81.dechannel_norm") == 1
    assert "shape = [1, 1, 16, 512]" in text.stdout
    assert "shape = [1, 1, 512, 512]" in text.stdout
    assert "dims = [16, 512, 512]" in text.stdout


def test_lower_gemm_large_k(tmp_path):
    # K = 2048 exceeds the old 1024 bound; A is re-laid through channel norm.
    text = _lower(tmp_path, gemm_k2048_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "shape = [1, 1, 16, 2048]" in text.stdout


def test_lower_gemm_large_n(tmp_path):
    # N = 2048 pads B's channel and dechannel-normalizes C.
    text = _lower(tmp_path, gemm_n2048_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "shape = [1, 1, 16, 2048]" in text.stdout
    assert "tx81.dechannel_norm" in text.stdout


def test_gemm_rejects_extent_over_16384():
    # The NE instruction accepts M/N/K up to 16384. K and N are channel axes
    # here, so the channel check reports them.
    with pytest.raises(EmitError, match=r"M to be in \[4, 16384\]"):
        emit_prim_func(_gemm_kernel(16385, 16, 16))
    with pytest.raises(EmitError, match=r"B channel axis N = 16385 must be in \[4, 16384\]"):
        emit_prim_func(_gemm_kernel(16, 16385, 16))
    with pytest.raises(EmitError, match=r"A channel axis K = 16385 must be in \[4, 16384\]"):
        emit_prim_func(_gemm_kernel(16, 16, 16385))
    with pytest.raises(EmitError, match=r"A channel axis K = 16385 must be in \[4, 16384\] for int8"):
        emit_prim_func(_gemm_kernel(16, 16, 16385, dtype=T.int8, accum=T.int32))


def test_gemm_rejects_oversized_n1024_k1024(tmp_path):
    text = _lower(tmp_path, gemm_oversized_n1024_k1024_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode != 0
    # 256x1024 f16 A (512 KiB) + 1024x1024 f16 B (2 MiB) + 256x1024 f32 C
    # (1 MiB) = 3.5 MiB, past the 2,949,120-byte per-tile capacity.
    assert "SPM allocation exceeds the per-core capacity" in text.stderr
    assert "3670016 bytes requested" in text.stderr
    assert "capacity 2949120" in text.stderr


def test_emit_gemm_transposed_large_channels():
    text = emit_prim_func(gemm_trans_ab_k128_n128_kernel)
    assert "xta.gemm" in text
    assert "m = 16 : i64" in text
    assert "n = 128 : i64" in text
    assert "k = 128 : i64" in text
    assert "transpose_a = true" in text
    assert "transpose_b = true" in text


def test_lower_gemm_trans_a_k128_needs_no_channel_norm(tmp_path):
    # A is stored [K, M] = [128, 16] with channel M = 16; B is [K, N] = [128,
    # 16] with channel N = 16. Neither needs a channel norm despite K = 128.
    text = _lower(tmp_path, gemm_trans_a_k128_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "tx81.channel_norm" not in text.stdout
    assert "tx81.dechannel_norm" not in text.stdout
    assert "dims = [16, 128, 16]" in text.stdout
    assert "en_trans_a = 1 : i32" in text.stdout


def test_lower_gemm_trans_b_n128_dechannel_only(tmp_path):
    # B is stored [N, K] = [128, 16] with channel K = 16, so it is consumed
    # directly; only C (channel N = 128) is dechannel-normalized.
    text = _lower(tmp_path, gemm_trans_b_n128_k16_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert text.stdout.count("tx81.channel_norm") == 0
    assert text.stdout.count("tx81.dechannel_norm") == 1
    assert "shape = [1, 1, 16, 128]" in text.stdout
    assert "dims = [16, 16, 128]" in text.stdout
    assert "en_trans_b = 0 : i32" in text.stdout


def test_lower_gemm_trans_a_k128_n128_b_channel_norm(tmp_path):
    # A [K, M] = [128, 16] has channel M = 16 (direct); B [K, N] = [128, 128]
    # has channel N = 128 (norm), and C's N = 128 is dechannel-normalized.
    text = _lower(tmp_path, gemm_trans_a_k128_n128_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert text.stdout.count("tx81.channel_norm") == 1
    assert text.stdout.count("tx81.dechannel_norm") == 1
    assert "shape = [1, 1, 128, 128]" in text.stdout
    assert "dims = [16, 128, 128]" in text.stdout


def test_lower_gemm_trans_ab_k128_n128_b_channel_norm(tmp_path):
    # With both transposes B is stored [N, K] = [128, 128] and its channel is
    # K = 128, so the norm shape is (w=N, c=K) = [1, 1, 128, 128]. A's channel
    # is M = 16 and needs no norm.
    text = _lower(tmp_path, gemm_trans_ab_k128_n128_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert text.stdout.count("tx81.channel_norm") == 1
    assert text.stdout.count("tx81.dechannel_norm") == 1
    assert "shape = [1, 1, 128, 128]" in text.stdout
    assert "en_trans_a = 1 : i32" in text.stdout
    assert "en_trans_b = 0 : i32" in text.stdout


def test_lower_gemm_trans_b_k128_a_and_b_channel_norm(tmp_path):
    # A [M, K] = [16, 128] has channel K = 128 (norm, w=M) and B [N, K] =
    # [16, 128] has channel K = 128 (norm, w=N); C's N = 16 needs no
    # dechannel.
    text = _lower(tmp_path, gemm_trans_b_k128_n16_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert text.stdout.count("tx81.channel_norm") == 2
    assert text.stdout.count("tx81.dechannel_norm") == 0
    assert text.stdout.count("shape = [1, 1, 16, 128]") == 2
    assert "dims = [16, 128, 16]" in text.stdout


def test_emit_gemm_epilogue_sequence():
    # The epilogue is a tile elementwise pass after the async GEMM; the NCC
    # SPM busy tracking orders the two, so no explicit sync is needed.
    text = emit_prim_func(gemm_epilogue_bias_relu_kernel)
    assert text.index("xta.gemm") < text.index("xta.elementwise")


def test_emit_gemm_allocs_are_bank_aligned():
    # T4.5: every SPM allocation is a 256-byte bank word, so no buffer order
    # or shape can leave a GEMM operand off the boundary.
    for kernel in (gemm_4_kernel, gemm_16_kernel, gemm_64_kernel):
        text = emit_prim_func(kernel)
        assert "alignment = 256 : i64" in text
        assert "alignment = 64 : i64" not in text


def test_lower_gemm_scratch_is_reused_across_ops(tmp_path):
    # Scratch is owned by one xta op at a time, so two sequential GEMMs share
    # the same arena instead of summing their channel-norm scratch (T5.1).
    text = _lower(tmp_path, _gemm_accumulate_kernel(16, 16, 128), "--xta-spm-allocate")
    assert text.returncode == 0, text.stderr
    values = [int(value) for value in re.findall(r"gemm_a_scratch = (\d+)", text.stdout)]
    assert len(values) == 2
    assert values[0] == values[1]


def test_lower_gemm_offsets_are_bank_aligned(tmp_path):
    for kernel in (gemm_4_kernel, gemm_16_kernel, gemm_k128_kernel, gemm_n128_k128_kernel):
        text = _lower(tmp_path, kernel, "--xta-spm-allocate")
        assert text.returncode == 0, text.stderr
        offsets = [int(value) for value in re.findall(r"allocation\.offset = (\d+)", text.stdout)]
        scratch = [int(value) for value in re.findall(r"gemm_[abc]_scratch = (\d+)", text.stdout)]
        assert offsets
        assert all(offset % 256 == 0 for offset in offsets)
        assert all(offset % 256 == 0 for offset in scratch)


def test_lower_gemm_rejects_misaligned_operand(tmp_path):
    # The emitter always aligns to 256; force 64 to prove the allocator fails
    # loudly instead of silently computing on a misaligned bank word.
    tool = _tsm_opt()
    if tool is None:
        pytest.skip("tsm-opt not built; run ./build_tsm_mlir.sh (full build)")
    source = tmp_path / "misaligned.mlir"
    source.write_text(emit_prim_func(gemm_4_kernel).replace("alignment = 256 : i64", "alignment = 64 : i64"))
    result = subprocess.run([str(tool), str(source), "--xta-spm-allocate"], capture_output=True, text=True)
    assert result.returncode != 0
    assert "must be 256-byte aligned" in result.stderr


@pytest.mark.parametrize(
    ("kernel", "en_trans_a", "en_trans_b"),
    [
        (gemm_rect_kernel, 0, 1),
        (gemm_trans_a_kernel, 1, 1),
        (gemm_trans_b_kernel, 0, 0),
        (gemm_trans_ab_kernel, 1, 0),
    ],
)
def test_lower_gemm_transposes(tmp_path, kernel, en_trans_a, en_trans_b):
    text = _lower(tmp_path, kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "dims = [32, 64, 16]" in text.stdout
    # enTransA matches transpose_A; enTransB is its inverse.
    assert f"en_trans_a = {en_trans_a} : i32" in text.stdout
    assert f"en_trans_b = {en_trans_b} : i32" in text.stdout


def test_lower_gemm_partial_channel_k(tmp_path):
    # K = 100 is not a multiple of 64: A is re-laid into the blocked layout
    # plus a padded 64-wide remainder block (c0_align = 64). B's channel is
    # N = 4, which needs no norm.
    text = _lower(tmp_path, gemm_k100_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert text.stdout.count("tx81.channel_norm") == 1
    assert "shape = [1, 1, 4, 100]" in text.stdout
    assert "c0_align = 64 : i32" in text.stdout


def test_lower_gemm_partial_channel_n(tmp_path):
    # N = 100: B is channel-normalized (w = K) and C is dechannel-normalized,
    # both with a 64-wide padded remainder block.
    text = _lower(tmp_path, gemm_n100_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert text.stdout.count("tx81.channel_norm") == 1
    assert text.stdout.count("tx81.dechannel_norm") == 1
    assert "shape = [1, 1, 64, 100]" in text.stdout
    assert text.stdout.count("c0_align = 64 : i32") == 2


def test_lower_gemm_partial_transposed_channels(tmp_path):
    # Transposed A [K, M] = [64, 100] has channel M = 100; transposed B
    # [N, K] = [16, 100] has channel K = 100.
    a_text = _lower(tmp_path, gemm_trans_a_m100_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert a_text.returncode == 0, a_text.stderr
    assert a_text.stdout.count("tx81.channel_norm") == 1
    assert "shape = [1, 1, 64, 100]" in a_text.stdout
    b_text = _lower(tmp_path, gemm_trans_b_k100_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert b_text.returncode == 0, b_text.stderr
    assert b_text.stdout.count("tx81.channel_norm") == 1
    assert "shape = [1, 1, 16, 100]" in b_text.stdout


def test_lower_gemm_partial_channel_tier(tmp_path):
    # K = 70 pads its 6-channel remainder up to the 8-element tier.
    text = _lower(tmp_path, _gemm_kernel(16, 16, 70), "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "shape = [1, 1, 16, 70]" in text.stdout
    assert "c0_align = 8 : i32" in text.stdout


def test_emit_gemm_accumulate():
    text = emit_prim_func(gemm_two_accum_kernel)
    assert "xta.gemm" in text
    # clear_accum=True maps to accumulate=false, clear_accum=False to true.
    assert text.count("accumulate = false") == 1
    assert text.count("accumulate = true") == 1


def test_lower_gemm_accumulate(tmp_path):
    text = _lower(tmp_path, gemm_two_accum_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    # enPsum = !clear_accum, so the two GEMMs carry opposite enable values.
    assert text.stdout.count("en_psum = 0 : i32") == 1
    assert text.stdout.count("en_psum = 1 : i32") == 1


def test_lower_gemm_preinit_accumulate(tmp_path):
    text = _lower(tmp_path, gemm_preinit_accum_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "en_psum = 1 : i32" in text.stdout


def _int8_kernel(m, n, k, transpose_a=False, transpose_b=False):
    return _gemm_kernel(m, n, k, dtype=T.int8, accum=T.int32, transpose_a=transpose_a, transpose_b=transpose_b)


def _int8_dequant_kernel(m, n, k):
    # W8A8 dequant epilogue: int32 accumulator -> f32 with a per-column scale
    # and bias. The emitter raises an int->f32 cast and the lowering converts
    # the accumulator through an f32 shadow.
    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), T.int8),
        B: T.Tensor((n, k), T.int8),
        Scale: T.Tensor((n,), T.float32),
        Bias: T.Tensor((n,), T.float32),
        C: T.Tensor((m, n), T.float32),
    ):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((m, k), T.int8)
            b = T.alloc_shared((n, k), T.int8)
            scale = T.alloc_shared((n,), T.float32)
            bias = T.alloc_shared((n,), T.float32)
            acc = T.alloc_fragment((m, n), T.int32)
            out = T.alloc_fragment((m, n), T.float32)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(Scale, scale)
            T.copy(Bias, bias)
            T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
            T.sync_threads()
            for i, j in T.Parallel(m, n):
                out[i, j] = acc[i, j] * scale[j] + bias[j]
            T.sync_threads()
            T.copy(out, C)

    return kernel


def _int8_requant_kernel(m, n, k):
    # W8A8 requantized epilogue: int32 accumulator -> f32 scale/bias/relu ->
    # int8 output (truncation, the hardware RND_ZERO conversion).
    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), T.int8),
        B: T.Tensor((n, k), T.int8),
        Scale: T.Tensor((n,), T.float32),
        Bias: T.Tensor((n,), T.float32),
        C: T.Tensor((m, n), T.int8),
    ):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((m, k), T.int8)
            b = T.alloc_shared((n, k), T.int8)
            scale = T.alloc_shared((n,), T.float32)
            bias = T.alloc_shared((n,), T.float32)
            acc = T.alloc_fragment((m, n), T.int32)
            out = T.alloc_fragment((m, n), T.int8)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(Scale, scale)
            T.copy(Bias, bias)
            T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
            T.sync_threads()
            for i, j in T.Parallel(m, n):
                out[i, j] = T.cast(T.max(acc[i, j] * scale[j] + bias[j], 0), "int8")
            T.sync_threads()
            T.copy(out, C)

    return kernel


_NARROW_EPILOGUE_DTYPES = {"float16": T.float16, "bfloat16": T.bfloat16}


def _gemm_narrow_epilogue_kernel(m, n, k, out_dtype_name):
    # f32 accumulator -> f32 scale/bias/relu -> f16/bf16 output. The epilogue
    # computes in the CT f32 vector format and narrows the result with
    # tx81.fp32_fp16 / tx81.fp32_bf16 (round-to-nearest-even).
    narrow = _NARROW_EPILOGUE_DTYPES[out_dtype_name]

    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), T.float16),
        B: T.Tensor((n, k), T.float16),
        Scale: T.Tensor((n,), T.float32),
        Bias: T.Tensor((n,), T.float32),
        C: T.Tensor((m, n), narrow),
    ):
        with T.Kernel(1, threads=32):
            a = T.alloc_shared((m, k), T.float16)
            b = T.alloc_shared((n, k), T.float16)
            scale = T.alloc_shared((n,), T.float32)
            bias = T.alloc_shared((n,), T.float32)
            acc = T.alloc_fragment((m, n), T.float32)
            out = T.alloc_fragment((m, n), narrow)
            T.copy(A, a)
            T.copy(B, b)
            T.copy(Scale, scale)
            T.copy(Bias, bias)
            T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
            T.sync_threads()
            for i, j in T.Parallel(m, n):
                out[i, j] = T.cast(T.max(acc[i, j] * scale[j] + bias[j], 0), out_dtype_name)
            T.sync_threads()
            T.copy(out, C)

    return kernel


def test_emit_gemm_int8_uses_int8_int32_formats(tmp_path):
    text = _lower(
        tmp_path,
        _int8_kernel(16, 16, 16),
        "--xta-spm-allocate",
        "--xta-to-tx81",
    )
    assert text.returncode == 0, text.stderr
    assert "src_fmt = 0 : i32" in text.stdout
    assert "dst_fmt = 4 : i32" in text.stdout


def test_lower_gemm_int8_materializes_native_layout(tmp_path):
    # Transposed A and row-major [K, N] B go through a gather-scatter into the
    # native layout; the engine then sees enTransA = enTransB = 0.
    text = _lower(
        tmp_path,
        _int8_kernel(16, 16, 16, transpose_a=True, transpose_b=False),
        "--xta-spm-allocate",
        "--xta-to-tx81",
    )
    assert text.returncode == 0, text.stderr
    assert text.stdout.count("tx81.gatherscatter") == 2
    assert "en_trans_a = 0 : i32" in text.stdout
    assert "en_trans_b = 0 : i32" in text.stdout


def test_gemm_f32_input_uses_tf32_format(tmp_path):
    text = _lower(
        tmp_path,
        _gemm_kernel(16, 16, 16, dtype=T.float32),
        "--xta-spm-allocate",
        "--xta-to-tx81",
    )
    assert text.returncode == 0, text.stderr
    # f32 inputs run in the engine's TF32 mode; the accumulator stays f32.
    assert "src_fmt = 6 : i32" in text.stdout
    assert "dst_fmt = 5 : i32" in text.stdout


def test_lower_gemm_f32_channel_norm_uses_32bit(tmp_path):
    # K = 128 exceeds the 64-base for a 32-bit operand, so A must go through
    # the 32-bit channel norm.
    text = _lower(
        tmp_path,
        _gemm_kernel(16, 16, 128, dtype=T.float32),
        "--xta-spm-allocate",
        "--xta-to-tx81",
    )
    assert text.returncode == 0, text.stderr
    assert "tx81.channel_norm" in text.stdout
    assert "bit_width = 32 : i32" in text.stdout


def test_gemm_rejects_f32_input_with_int32_accumulator():
    with pytest.raises(EmitError, match="accumulator for float32 inputs"):
        emit_prim_func(_gemm_kernel(16, 16, 16, dtype=T.float32, accum=T.int32))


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


def _make_gemm_inputs(m, n, k, dtype_name, transpose_a=False, transpose_b=False):
    # Small integer values are exact in f16/bf16, so the f32 accumulator result
    # is exact too. Build the CPU inputs and reference before touching the
    # device: torch.matmul on "txda" tensors would run on the device under
    # test. The stored layouts follow the kernel's transpose flags.
    import torch

    input_dtype = getattr(torch, dtype_name)
    a_shape = (k, m) if transpose_a else (m, k)
    b_shape = (n, k) if transpose_b else (k, n)
    a_host = torch.randint(-8, 9, a_shape, dtype=torch.int32).to(input_dtype)
    b_host = torch.randint(-8, 9, b_shape, dtype=torch.int32).to(input_dtype)
    lhs = a_host.float().T if transpose_a else a_host.float()
    rhs = b_host.float().T if transpose_b else b_host.float()
    return a_host, b_host, lhs @ rhs


def _check_gemm(
    kernel,
    m: int,
    n: int,
    k: int,
    dtype_name: str,
    transpose_a: bool = False,
    transpose_b: bool = False,
) -> None:
    import torch

    torch.manual_seed(0)
    dst = _compile(kernel)
    a_host, b_host, expected = _make_gemm_inputs(m, n, k, dtype_name, transpose_a, transpose_b)
    a = a_host.to("txda")
    b = b_host.to("txda")
    c = torch.zeros((m, n), dtype=torch.float32, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=1e-3)


def _check_gemm_int8(kernel, m: int, n: int, k: int, transpose_a: bool = False, transpose_b: bool = False) -> None:
    import torch

    torch.manual_seed(0)
    dst = _compile(kernel)
    a_host = torch.randint(-8, 9, (k, m) if transpose_a else (m, k), dtype=torch.int32).to(torch.int8)
    b_host = torch.randint(-8, 9, (n, k) if transpose_b else (k, n), dtype=torch.int32).to(torch.int8)
    lhs = a_host.to(torch.int32).T if transpose_a else a_host.to(torch.int32)
    rhs = b_host.to(torch.int32).T if transpose_b else b_host.to(torch.int32)
    expected = lhs @ rhs
    c = torch.zeros((m, n), dtype=torch.int32, device="txda")
    dst(a_host.to("txda"), b_host.to("txda"), c)
    torch.txda.synchronize()
    assert torch.equal(c.cpu(), expected)


def _check_gemm_int8_dequant(kernel, m: int, n: int, k: int) -> None:
    import torch

    torch.manual_seed(0)
    dst = _compile(kernel)
    a_host = torch.randint(-8, 9, (m, k), dtype=torch.int32).to(torch.int8)
    b_host = torch.randint(-8, 9, (n, k), dtype=torch.int32).to(torch.int8)
    scale = torch.rand(n, dtype=torch.float32) + 0.5
    bias = torch.randn(n, dtype=torch.float32)
    expected = (a_host.to(torch.int32) @ b_host.to(torch.int32).T).float() * scale + bias
    c = torch.zeros((m, n), dtype=torch.float32, device="txda")
    dst(a_host.to("txda"), b_host.to("txda"), scale.to("txda"), bias.to("txda"), c)
    torch.txda.synchronize()
    torch.testing.assert_close(c.cpu(), expected, rtol=1e-4, atol=1e-3)


def _check_gemm_int8_requant(kernel, m: int, n: int, k: int) -> None:
    import torch

    torch.manual_seed(0)
    dst = _compile(kernel)
    a_host = torch.randint(-8, 9, (m, k), dtype=torch.int32).to(torch.int8)
    b_host = torch.randint(-8, 9, (n, k), dtype=torch.int32).to(torch.int8)
    # Keep the dequantized values inside the int8 range to avoid saturating.
    scale = torch.rand(n, dtype=torch.float32) * 0.01 + 0.01
    bias = torch.randn(n, dtype=torch.float32)
    value = (a_host.to(torch.int32) @ b_host.to(torch.int32).T).float() * scale + bias
    # The hardware conversion truncates toward zero (RND_ZERO).
    expected = value.clamp(min=0).trunc().clamp(-128, 127).to(torch.int8)
    c = torch.zeros((m, n), dtype=torch.int8, device="txda")
    dst(a_host.to("txda"), b_host.to("txda"), scale.to("txda"), bias.to("txda"), c)
    torch.txda.synchronize()
    assert torch.equal(c.cpu(), expected)


def _check_gemm_narrow_epilogue(kernel, m: int, n: int, k: int, out_dtype_name: str) -> None:
    import torch

    torch.manual_seed(0)
    dst = _compile(kernel)
    a_host = torch.randint(-8, 9, (m, k), dtype=torch.int32).to(torch.float16)
    b_host = torch.randint(-8, 9, (n, k), dtype=torch.int32).to(torch.float16)
    scale = torch.rand(n, dtype=torch.float32) * 0.5 + 0.25
    bias = torch.randn(n, dtype=torch.float32)
    value = (a_host.float() @ b_host.float().T) * scale + bias
    narrow = getattr(torch, out_dtype_name)
    # The hardware narrows with round-to-nearest-even, matching torch's cast.
    expected = value.clamp(min=0).to(narrow)
    c = torch.zeros((m, n), dtype=narrow, device="txda")
    dst(a_host.to("txda"), b_host.to("txda"), scale.to("txda"), bias.to("txda"), c)
    torch.txda.synchronize()
    torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=0)


def _check_gemm_accumulate(kernel, m: int, n: int, k: int, dtype_name: str, transpose_a=False, transpose_b=False) -> None:
    import torch

    torch.manual_seed(0)
    dst = _compile(kernel)
    input_dtype = getattr(torch, dtype_name)
    a_shape = (k, m) if transpose_a else (m, k)
    b_shape = (n, k) if transpose_b else (k, n)

    def make(*shape):
        return torch.randint(-8, 9, shape, dtype=torch.int32).to(input_dtype)

    def reference(a_host, b_host):
        lhs = a_host.float().T if transpose_a else a_host.float()
        rhs = b_host.float().T if transpose_b else b_host.float()
        return lhs @ rhs

    a1_host, b1_host = make(*a_shape), make(*b_shape)
    a2_host, b2_host = make(*a_shape), make(*b_shape)
    # Keep the reference on the CPU: torch.matmul on "txda" tensors would run
    # on the device under test. Small integers are exact in f16/bf16.
    expected = reference(a1_host, b1_host) + reference(a2_host, b2_host)
    a1, b1, a2, b2 = (t.to("txda") for t in (a1_host, b1_host, a2_host, b2_host))
    c = torch.zeros((m, n), dtype=torch.float32, device="txda")
    dst(a1, b1, a2, b2, c)
    torch.txda.synchronize()
    torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=1e-3)


def _check_gemm_preinit_accumulate(kernel, m: int, n: int, k: int, dtype_name: str) -> None:
    import torch

    torch.manual_seed(0)
    dst = _compile(kernel)
    input_dtype = getattr(torch, dtype_name)
    a_host = torch.randint(-8, 9, (m, k), dtype=torch.int32).to(input_dtype)
    b_host = torch.randint(-8, 9, (k, n), dtype=torch.int32).to(input_dtype)
    c_in_host = torch.randint(-8, 9, (m, n), dtype=torch.int32).float()
    expected = c_in_host + a_host.float() @ b_host.float()
    a, b = a_host.to("txda"), b_host.to("txda")
    c_in = c_in_host.to("txda")
    c = torch.zeros((m, n), dtype=torch.float32, device="txda")
    dst(a, b, c_in, c)
    torch.txda.synchronize()
    torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=1e-3)


def _check_gemm_bias_epilogue(kernel, m: int, n: int, k: int, dtype_name: str = "float16") -> None:
    import torch

    torch.manual_seed(0)
    dst = _compile(kernel)
    a_host, b_host, product = _make_gemm_inputs(m, n, k, dtype_name)
    bias_host = torch.randint(-8, 9, (n,), dtype=torch.int32).to(torch.float32)
    expected = product + bias_host
    c = torch.zeros((m, n), dtype=torch.float32, device="txda")
    dst(a_host.to("txda"), b_host.to("txda"), bias_host.to("txda"), c)
    torch.txda.synchronize()
    torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=1e-3)


def _check_gemm_scratch_shift(kernel, m: int, n: int, k: int, dtype_name: str, transpose_a: bool, transpose_b: bool) -> None:
    import torch

    torch.manual_seed(0)
    dst = _compile(kernel)
    a_host, b_host, expected = _make_gemm_inputs(m, n, k, dtype_name, transpose_a, transpose_b)
    pad = torch.zeros((16,), dtype=torch.float32, device="txda")
    c = torch.zeros((m, n), dtype=torch.float32, device="txda")
    dst(a_host.to("txda"), b_host.to("txda"), pad, c)
    torch.txda.synchronize()
    torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=1e-3)


def _check_gemm_epilogue(
    kernel,
    m: int,
    n: int,
    k: int,
    pattern: str,
    dtype_name: str = "float16",
    transpose_a: bool = False,
    transpose_b: bool = False,
    scale: float = 2.0,
) -> None:
    import torch

    torch.manual_seed(0)
    dst = _compile(kernel)
    a_host, b_host, base = _make_gemm_inputs(m, n, k, dtype_name, transpose_a, transpose_b)
    bias_host = torch.randint(-3, 4, (n,), dtype=torch.int32).to(torch.float32)
    scale_host = torch.randint(1, 3, (n,), dtype=torch.int32).to(torch.float32)
    if pattern == "relu":
        expected = base.clamp(min=0)
    elif pattern == "bias":
        expected = base + bias_host
    elif pattern == "scalar":
        expected = base * scale
    elif pattern == "colscale":
        expected = base * scale_host
    elif pattern == "bias_relu":
        expected = (base + bias_host).clamp(min=0)
    elif pattern == "full":
        expected = (base * scale + bias_host).clamp(min=0)
    else:
        raise AssertionError(f"unknown epilogue pattern {pattern!r}")
    c = torch.zeros((m, n), dtype=torch.float32, device="txda")
    dst(a_host.to("txda"), b_host.to("txda"), bias_host.to("txda"), scale_host.to("txda"), c)
    torch.txda.synchronize()
    torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=1e-3)


@pytest.mark.parametrize(
    ("m", "n", "k", "dtype_name", "transpose_a", "transpose_b"),
    [
        (64, 64, 64, "float16", False, False),
        (16, 16, 16, "float16", False, False),
        # T4.5: small operands (32/64-byte buffers) must still land on the
        # 256-byte SPM bank boundary.
        (4, 4, 4, "float16", False, False),
        (8, 8, 8, "float16", False, False),
        (32, 16, 64, "float16", False, False),
        (64, 64, 64, "bfloat16", False, False),
        (16, 16, 128, "float16", False, False),
        (64, 64, 128, "float16", False, False),
        (64, 64, 256, "float16", False, False),
        (32, 16, 64, "float16", True, False),
        (32, 16, 64, "float16", False, True),
        (32, 16, 64, "float16", True, True),
        (32, 16, 64, "bfloat16", True, True),
        # T4.4b: transposes combined with K > 64 and/or N > 64. Each operand
        # is normalized only when its own channel extent exceeds 64.
        # A channel M = 16 and B channel N = 16 -> no norm (K = 128).
        (16, 16, 128, "float16", True, False),
        # B channel K = 16 -> no B norm; C channel N = 128 -> dechannel.
        (16, 128, 16, "float16", False, True),
        # A channel M = 16 (direct); B channel N = 128 -> B norm + C dechannel.
        (16, 128, 128, "float16", True, False),
        # Both transposed: A direct; B channel K = 128 -> B norm + C dechannel.
        (16, 128, 128, "float16", True, True),
        # A channel K = 128 and B channel K = 128 both need a norm; N = 16.
        (16, 16, 128, "float16", False, True),
        # N > 64 with a single transpose on the other operand.
        (32, 128, 64, "float16", True, False),
        (32, 128, 64, "float16", False, True),
        (16, 128, 16, "float16", False, False),
        (64, 128, 64, "float16", False, False),
        (16, 128, 128, "float16", False, False),
        (16, 128, 16, "bfloat16", False, False),
        (64, 256, 64, "float16", False, False),
        (128, 16, 16, "float16", False, False),
        (128, 64, 64, "float16", False, False),
        (256, 16, 16, "float16", False, False),
        (128, 128, 16, "float16", False, False),
        # T4.3b: K and N up to 1024 through the existing channel-norm paths.
        (16, 16, 512, "float16", False, False),
        (16, 16, 1024, "float16", False, False),
        (16, 512, 16, "float16", False, False),
        (16, 1024, 16, "float16", False, False),
        # Combined large K and N: A and B each need a channel norm.
        (16, 512, 512, "float16", False, False),
        # T4-A2: f32 inputs run in the engine's TF32 mode. Integer inputs are
        # exact in TF32, so these cases use the same exact check.
        (16, 16, 16, "float32", False, False),
        (64, 64, 64, "float32", False, False),
        # K = 128 exercises the f32 (32-bit) channel norm on A.
        (16, 16, 128, "float32", False, False),
        # N = 128 uses the f32 B norm and the C dechannel.
        (16, 128, 128, "float32", False, False),
        (32, 16, 64, "float32", True, False),
        (32, 16, 64, "float32", False, True),
        (32, 16, 64, "float32", True, True),
    ],
)
def test_gemm_device(txda_device: int, m, n, k, dtype_name, transpose_a, transpose_b):
    kernel = _gemm_kernel(
        m,
        n,
        k,
        dtype=_GEMM_TEST_DTYPES[dtype_name],
        transpose_a=transpose_a,
        transpose_b=transpose_b,
    )
    _check_gemm(kernel, m, n, k, dtype_name, transpose_a, transpose_b)


def test_gemm_prepacked_b_device(txda_device: int, monkeypatch):
    # A static weight is laid out in the engine's blocked order once, outside
    # the kernel: the kernel then copies large contiguous runs and needs no B
    # channel norm (tsm_mlir_tx81_blocked_prepack.md).
    import torch

    from tilelang.tsingmicro import prepack_blocked

    m, n, k = 64, 128, 128
    kernel = _gemm_kernel(m, n, k, dtype=T.float16, accum=T.float32)
    monkeypatch.setenv("TSM_PREPACKED_B", "1")
    dst = _compile(kernel)
    a_host, b_host, expected = _make_gemm_inputs(m, n, k, "float16")
    a = a_host.to("txda")
    b = prepack_blocked(b_host.to("txda"))
    c = torch.zeros((m, n), dtype=torch.float32, device="txda")
    dst(a, b, c)
    torch.txda.synchronize()
    torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=1e-3)


@pytest.mark.parametrize(
    ("m", "n", "k", "dtype_name", "transpose_a", "transpose_b"),
    [
        # Channel extents that are not multiples of 64 use a padded remainder
        # block: K = 100 pads its 36-channel remainder to 64, K = 70 pads its
        # 6-channel remainder to 8, and K = 50 pads to 64.
        (16, 16, 100, "float16", False, True),
        (16, 16, 70, "float16", False, True),
        (16, 16, 50, "float16", False, True),
        # N = 100 pads B's channel and dechannel-normalizes C.
        (16, 100, 16, "float16", False, False),
        (16, 70, 70, "float16", False, False),
        # Transposed A's channel is M, so a non-power-of-two M is padded.
        (100, 16, 64, "float16", True, True),
        (100, 100, 100, "float16", True, True),
        (16, 16, 100, "float16", True, True),
        (16, 70, 70, "bfloat16", False, False),
        (16, 100, 100, "float32", False, False),
        # A large partial channel (15 full blocks plus a remainder) still stays
        # within the 16-block budget.
        (16, 16, 1000, "float16", False, True),
        # Odd width: the remainder block starts at a non-256-byte-aligned
        # internal offset (h*w*base*dtype_size = 640 B).
        (5, 4, 100, "float16", False, False),
    ],
)
def test_gemm_partial_channel_device(txda_device: int, m, n, k, dtype_name, transpose_a, transpose_b):
    kernel = _gemm_kernel(
        m,
        n,
        k,
        dtype=_GEMM_TEST_DTYPES[dtype_name],
        transpose_a=transpose_a,
        transpose_b=transpose_b,
    )
    _check_gemm(kernel, m, n, k, dtype_name, transpose_a, transpose_b)


@pytest.mark.parametrize(
    ("m", "n", "k", "transpose_a", "transpose_b"),
    [
        # M beyond the old 256 bound; M is a non-channel axis.
        (1024, 4, 16, False, False),
        # K beyond the old 1024 bound; K = 1500 pads to 1536.
        (4, 4, 2048, False, False),
        (4, 4, 1500, False, False),
        (4, 4, 4096, False, True),
        # N beyond the old 1024 bound with the C dechannel.
        (4, 2048, 4, False, False),
        # Transposed A makes M a channel: 1020 pads to 1024.
        (1020, 4, 64, True, True),
    ],
)
def test_gemm_large_extent_device(txda_device: int, m, n, k, transpose_a, transpose_b):
    kernel = _gemm_kernel(m, n, k, transpose_a=transpose_a, transpose_b=transpose_b)
    _check_gemm(kernel, m, n, k, "float16", transpose_a, transpose_b)


@pytest.mark.parametrize(
    ("m", "n", "k", "transpose_a", "transpose_b"),
    [
        # Native layouts (A [M, K], B [N, K]).
        (16, 16, 16, False, True),
        (64, 64, 64, False, True),
        (16, 16, 128, False, True),
        (16, 128, 128, False, True),
        # T4-B: K > 128 uses the 128-wide int8 channel norm on the native
        # operands.
        (16, 16, 256, False, True),
        (16, 16, 512, False, True),
        (16, 16, 1024, False, True),
        (16, 128, 256, False, True),
        # T4-B: transposed A and row-major [K, N] B are materialized into the
        # native layout by a gather-scatter.
        (16, 16, 16, False, False),
        (16, 16, 256, False, False),
        (16, 16, 16, True, True),
        (16, 16, 256, True, True),
        (16, 16, 256, True, False),
        (16, 128, 256, False, False),
    ],
)
def test_gemm_int8_device(txda_device: int, m, n, k, transpose_a, transpose_b):
    kernel = _int8_kernel(m, n, k, transpose_a=transpose_a, transpose_b=transpose_b)
    _check_gemm_int8(kernel, m, n, k, transpose_a, transpose_b)


@pytest.mark.parametrize(
    ("m", "n", "k", "transpose_a", "transpose_b"),
    [
        # C's channel N may be a padded remainder (64-base dechannel), with B
        # materialized (row-major B) or channel-normalized (transposed B).
        (16, 100, 128, False, False),
        (16, 100, 128, False, True),
        (16, 100, 256, False, True),
        (16, 70, 512, False, False),
        # int8 remainder K blocks: norm path (native layouts) and materialized
        # path (transposed A / row-major B), including the no-whole-block case
        # (K = 50/70 pad to 64/128) and a large K with 39 whole blocks.
        (16, 16, 70, False, True),
        (16, 16, 150, False, True),
        (16, 16, 50, False, False),
        (16, 16, 70, False, False),
        (16, 16, 150, True, False),
        (16, 16, 200, True, False),
        (16, 16, 5000, False, True),
        # Odd width: the materialized remainder block starts at a
        # non-256-byte-aligned internal offset (blocks*W*128 = 640 B).
        (5, 4, 200, True, False),
    ],
)
def test_gemm_int8_partial_channel_device(txda_device: int, m, n, k, transpose_a, transpose_b):
    kernel = _int8_kernel(m, n, k, transpose_a=transpose_a, transpose_b=transpose_b)
    _check_gemm_int8(kernel, m, n, k, transpose_a, transpose_b)


def test_lower_gemm_int8_partial_channel_k(tmp_path):
    # int8 remainder K: the 128-wide channel norm pads the 22-element remainder
    # of K = 150 up to the 32-element tier.
    text = _lower(tmp_path, _int8_kernel(16, 16, 150), "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "shape = [1, 1, 16, 150]" in text.stdout
    assert "c0_align = 32 : i32" in text.stdout


def test_lower_gemm_int8_partial_channel_k_materialized(tmp_path):
    # A row-major B is materialized: one gather-scatter per whole 128-wide
    # block plus one for the remainder block. The TDMA nchw2nhwc transform is
    # not emitted: it times out in the integrated pipeline (NPU LSU TDMA
    # Timeout), see tsm_mlir_tx81_dma.md.
    text = _lower(tmp_path, _int8_kernel(16, 16, 150, transpose_b=False), "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "tx81.nchw2nhwc" not in text.stdout
    assert text.stdout.count("tx81.gatherscatter") == 2
    # K = 70 has no whole block, so only the padded remainder copy runs.
    text = _lower(tmp_path, _int8_kernel(16, 16, 70, transpose_b=False), "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    assert "tx81.nchw2nhwc" not in text.stdout
    assert text.stdout.count("tx81.gatherscatter") == 1


def test_lower_gemm_int8_dequant_epilogue(tmp_path):
    # The int32 accumulator is converted through an f32 shadow before the
    # per-column scale/bias arithmetic.
    text = _lower(
        tmp_path,
        _int8_dequant_kernel(16, 16, 16),
        "--xta-spm-allocate",
        "--xta-to-tx81",
    )
    assert text.returncode == 0, text.stderr
    assert "tx81.int32_fp32" in text.stdout
    assert "tx81.mulvv" in text.stdout
    assert "tx81.addvv" in text.stdout


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (16, 16, 16),
        (16, 128, 128),
        (64, 64, 64),
    ],
)
def test_gemm_int8_dequant_epilogue_device(txda_device: int, m, n, k):
    _check_gemm_int8_dequant(_int8_dequant_kernel(m, n, k), m, n, k)


def test_lower_gemm_int8_requant_epilogue(tmp_path):
    # f32 epilogue result converted back to int8 through tx81.fp32_int8.
    text = _lower(
        tmp_path,
        _int8_requant_kernel(16, 16, 16),
        "--xta-spm-allocate",
        "--xta-to-tx81",
    )
    assert text.returncode == 0, text.stderr
    assert "tx81.int32_fp32" in text.stdout
    assert "tx81.maxvs" in text.stdout
    assert "tx81.fp32_int8" in text.stdout


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (16, 16, 16),
        (16, 128, 128),
        (64, 64, 64),
    ],
)
def test_gemm_int8_requant_epilogue_device(txda_device: int, m, n, k):
    _check_gemm_int8_requant(_int8_requant_kernel(m, n, k), m, n, k)


@pytest.mark.parametrize("out_dtype_name", ["float16", "bfloat16"])
def test_lower_gemm_narrow_requant_epilogue(tmp_path, out_dtype_name):
    # The f32 epilogue result is narrowed through tx81.fp32_fp16/bf16 after the
    # CT vector ops, which all run in the f32 format.
    text = _lower(
        tmp_path,
        _gemm_narrow_epilogue_kernel(16, 16, 16, out_dtype_name),
        "--xta-spm-allocate",
        "--xta-to-tx81",
    )
    assert text.returncode == 0, text.stderr
    assert "tx81.maxvs" in text.stdout
    symbol = "tx81.fp32_fp16" if out_dtype_name == "float16" else "tx81.fp32_bf16"
    assert symbol in text.stdout
    assert "fmt = 5 : i32" in text.stdout


@pytest.mark.parametrize(
    ("m", "n", "k", "out_dtype_name"),
    [
        (16, 16, 16, "float16"),
        (64, 64, 64, "float16"),
        # N = 128 exercises the C dechannel followed by the narrowing.
        (16, 128, 128, "float16"),
        (16, 128, 128, "bfloat16"),
        (64, 64, 64, "bfloat16"),
    ],
)
def test_gemm_narrow_requant_epilogue_device(txda_device: int, m, n, k, out_dtype_name):
    _check_gemm_narrow_epilogue(_gemm_narrow_epilogue_kernel(m, n, k, out_dtype_name), m, n, k, out_dtype_name)


def test_gemm_f32_input_float_tolerance(txda_device: int):
    import torch

    torch.manual_seed(0)
    dst = _compile(_gemm_kernel(16, 16, 16, dtype=T.float32))
    a_host = torch.randn((16, 16), dtype=torch.float32)
    b_host = torch.randn((16, 16), dtype=torch.float32)
    expected = a_host @ b_host
    c = torch.zeros((16, 16), dtype=torch.float32, device="txda")
    dst(a_host.to("txda"), b_host.to("txda"), c)
    torch.txda.synchronize()
    # TF32 keeps a 10-bit mantissa, so non-integer inputs are approximate.
    torch.testing.assert_close(c.cpu(), expected, rtol=2e-2, atol=2e-2)


def test_gemm_f32_accumulate_device(txda_device: int):
    # clear_accum=False with f32 inputs: the second GEMM reads the first
    # result through the f32 psum path.
    kernel = _gemm_accumulate_kernel(16, 16, 16, dtype=T.float32)
    _check_gemm_accumulate(kernel, 16, 16, 16, "float32")


def test_gemm_device_bias_before_c(txda_device: int):
    # A 64-byte bias buffer is allocated before the accumulator; 256-byte
    # allocation alignment must keep C on a bank word anyway.
    _check_gemm_bias_epilogue(gemm_bias_before_c_kernel, 16, 16, 16)


@pytest.mark.parametrize(
    ("kernel", "m", "n", "k", "transpose_a", "transpose_b"),
    [
        # A channel-norm scratch only.
        (gemm_a_scratch_shift_kernel, 16, 16, 128, False, False),
        # B channel-norm scratch only (transA keeps A's channel at M = 16).
        (gemm_b_scratch_shift_kernel, 16, 16, 128, True, True),
        # B and C channel-norm scratch.
        (gemm_c_scratch_shift_kernel, 16, 128, 16, False, False),
    ],
)
def test_gemm_device_scratch_shift(txda_device: int, kernel, m, n, k, transpose_a, transpose_b):
    # A 64-byte buffer allocated after A/B/C used to move the scratch start
    # off the 256-byte boundary.
    _check_gemm_scratch_shift(kernel, m, n, k, "float16", transpose_a, transpose_b)


@pytest.mark.parametrize(
    ("pattern", "m", "n", "k", "transpose_a", "transpose_b"),
    [
        ("relu", 16, 16, 16, False, False),
        ("bias", 16, 16, 16, False, False),
        ("scalar", 16, 16, 16, False, False),
        ("colscale", 16, 16, 16, False, False),
        ("bias_relu", 16, 16, 16, False, False),
        ("full", 16, 16, 16, False, False),
        ("bias_relu", 64, 64, 64, False, False),
        ("full", 64, 64, 64, False, False),
        # N > 64: the epilogue runs on the dechannel-normalized C fragment.
        ("bias_relu", 16, 128, 16, False, False),
        ("full", 16, 128, 128, False, False),
        # Partial channel extents: the epilogue runs after the padded channel
        # norm and the C dechannel.
        ("full", 16, 70, 70, False, False),
        ("bias_relu", 16, 16, 100, False, True),
        # Transposes.
        ("bias_relu", 32, 64, 64, True, False),
        ("bias_relu", 32, 64, 64, False, True),
        ("full", 32, 64, 64, True, True),
    ],
)
def test_gemm_epilogue_device(txda_device: int, pattern, m, n, k, transpose_a, transpose_b):
    kernel = _gemm_epilogue_kernel(m, n, k, pattern, transpose_a, transpose_b)
    _check_gemm_epilogue(kernel, m, n, k, pattern, "float16", transpose_a, transpose_b)


@pytest.mark.parametrize(
    ("kernel", "m", "n", "k", "dtype_name", "transpose_a", "transpose_b"),
    [
        (gemm_two_accum_kernel, 16, 16, 16, "float16", False, False),
        (gemm_n128_two_accum_kernel, 16, 128, 16, "float16", False, False),
        # Large C channel with a transposed B: the blocked C pre-normalization
        # and dechannel are independent of the A/B transposes.
        (gemm_n128_trans_b_two_accum_kernel, 16, 128, 128, "float16", False, True),
        # Partial channel extents exercise the padded remainder block on both
        # the operand norms and the C pre-normalization/dechannel.
        (_gemm_accumulate_kernel(16, 70, 70), 16, 70, 70, "float16", False, False),
        (_gemm_accumulate_kernel(16, 100, 100), 16, 100, 100, "float16", False, False),
    ],
)
def test_gemm_accumulate_device(txda_device: int, kernel, m, n, k, dtype_name, transpose_a, transpose_b):
    _check_gemm_accumulate(kernel, m, n, k, dtype_name, transpose_a, transpose_b)


@pytest.mark.parametrize(
    ("kernel", "m", "n", "k", "dtype_name"),
    [
        (gemm_preinit_accum_kernel, 16, 16, 16, "float16"),
        (gemm_n128_preinit_accum_kernel, 16, 128, 16, "float16"),
        # Partial N: the pre-initialized C is padded into the blocked scratch
        # and dechannel-normalized back after the GEMM.
        (_gemm_preinit_accumulate_kernel(16, 70, 70), 16, 70, 70, "float16"),
    ],
)
def test_gemm_preinit_accumulate_device(txda_device: int, kernel, m, n, k, dtype_name):
    _check_gemm_preinit_accumulate(kernel, m, n, k, dtype_name)


# ---------------------------------------------------------------------------
# Tiled GEMM (block tiling, K loop, strided region copies)


def _tiled_gemm_kernel(m, n, k, bm, bn, bk, dtype=T.float16, stages=2):
    """The CUDA-style tiled form: a block grid, a K loop, and region copies."""

    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((k, n), dtype),
        C: T.Tensor((m, n), dtype),
    ):
        with T.Kernel(T.ceildiv(n, bn), T.ceildiv(m, bm)) as (bx, by):
            a = T.alloc_shared((bm, bk), dtype)
            b = T.alloc_shared((bk, bn), dtype)
            c = T.alloc_fragment((bm, bn), T.float32)
            T.clear(c)
            for kk in T.Pipelined(T.ceildiv(k, bk), num_stages=stages):
                T.copy(A[by * bm, kk * bk], a)
                T.copy(B[kk * bk, bx * bn], b)
                T.gemm(a, b, c)
            if dtype == T.float32:
                T.copy(c, C[by * bm, bx * bn])
            else:
                c_out = T.alloc_shared((bm, bn), dtype)
                for i, j in T.Parallel(bm, bn):
                    c_out[i, j] = T.cast(c[i, j], dtype)
                T.copy(c_out, C[by * bm, bx * bn])

    return kernel


tiled_gemm_kernel = _tiled_gemm_kernel(256, 256, 256, 128, 128, 64)
tiled_gemm_bf16_kernel = _tiled_gemm_kernel(256, 256, 256, 128, 128, 64, dtype=T.bfloat16)
tiled_gemm_f32_kernel = _tiled_gemm_kernel(256, 256, 256, 128, 128, 64, dtype=T.float32)


def test_emit_tiled_gemm_regions():
    # The K loop is unrolled and each staged tile becomes one copy_region whose
    # offset folds the program id and the (unrolled) loop constant.
    text = emit_prim_func(tiled_gemm_kernel)
    assert text.count("xta.copy_region") == 4 * 2 + 1
    assert text.count("xta.gemm") == 4
    assert "accumulate = true" in text
    assert "xta.program_id" in text
    # 4 K steps of 64 over a 256-wide row: the second copy starts at 64.
    assert "arith.constant 64 : i64" in text


def test_emit_tiled_gemm_dtypes():
    for kernel in (tiled_gemm_bf16_kernel, tiled_gemm_f32_kernel):
        text = emit_prim_func(kernel)
        assert "xta.copy_region" in text
        assert text.count("xta.gemm") == 4


def test_lower_tiled_gemm_strided_dma(tmp_path):
    text = _lower(tmp_path, tiled_gemm_kernel, "--xta-spm-allocate", "--xta-to-tx81")
    assert text.returncode == 0, text.stderr
    # 4 staged A tiles + 4 staged B tiles + 1 output store, each a strided
    # descriptor with the 256-element row pitch of the global matrices.
    assert text.stdout.count("tx81.rdma4d") == 8
    assert text.stdout.count("tx81.wdma4d") == 1
    assert "strides = array<i64: 256, 0, 0>" in text.stdout
    # The descriptor takes (count, then three (stride, iteration) pairs). An
    # unused axis is one block of stride 0, matching the vendor __Rdma4d call;
    # iteration 0 would mean "zero blocks" and is not a valid encoding.
    assert "iterations = array<i64: 128, 1, 1>" in text.stdout
    assert "iterations = array<i64: 64, 1, 1>" in text.stdout
    assert text.stdout.count("tx81.gemm") == 4
    assert "en_psum = 1" in text.stdout


def test_lower_tiled_gemm_crt_calls(tmp_path):
    text = _lower(
        tmp_path,
        tiled_gemm_kernel,
        "--xta-spm-allocate",
        "--xta-to-tx81",
        "--tx81-insert-barrier",
        "--tx81-to-llvm",
    )
    assert text.returncode == 0, text.stderr
    assert "__Rdma4d" in text.stdout
    assert "__Wdma4d" in text.stdout
    assert "__Gemm" in text.stdout
    # Reusing one SPM tile across K steps needs a wait between the GEMM read
    # and the next staged write.
    assert "__Barrier" in text.stdout


@pytest.mark.parametrize(
    ("kernel", "m", "n", "k", "dtype_name"),
    [
        (tiled_gemm_kernel, 256, 256, 256, "float16"),
        (tiled_gemm_bf16_kernel, 256, 256, 256, "bfloat16"),
        (tiled_gemm_f32_kernel, 256, 256, 256, "float32"),
        (_tiled_gemm_kernel(128, 128, 256, 64, 64, 64), 128, 128, 256, "float16"),
    ],
)
def test_tiled_gemm_device(txda_device: int, kernel, m, n, k, dtype_name):
    # A block grid with a K loop: each block stages its M/N tiles from DDR with
    # a strided DMA and accumulates block_K at a time.
    import torch

    torch_dtype = getattr(torch, dtype_name)
    compiled = _compile(kernel)
    a = torch.randint(-8, 8, (m, k), device="txda").to(torch_dtype)
    b = torch.randint(-8, 8, (k, n), device="txda").to(torch_dtype)
    c = torch.zeros((m, n), dtype=torch_dtype, device="txda")
    compiled(a, b, c)
    torch.txda.synchronize()
    expected = torch.mm(a.cpu().float(), b.cpu().float()).to(torch_dtype)
    tolerance = 2e-2 if dtype_name == "float32" else 1e-2
    actual = c.float().cpu()
    assert torch.allclose(actual, expected.float(), rtol=tolerance, atol=tolerance)


def _whole_extent_tiled_kernel(m, n, k, bm, bn, bk, dtype=T.float16):
    """A tiled kernel whose tile covers the whole matrix on both sides."""

    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((k, n), dtype),
        C: T.Tensor((m, n), dtype),
    ):
        with T.Kernel(T.ceildiv(n, bn), T.ceildiv(m, bm)) as (bx, by):
            a = T.alloc_shared((bm, bk), dtype)
            b = T.alloc_shared((bk, bn), dtype)
            c = T.alloc_fragment((bm, bn), T.float32)
            T.clear(c)
            for kk in T.Pipelined(T.ceildiv(k, bk), num_stages=2):
                T.copy(A[by * bm, kk * bk], a)
                T.copy(B[kk * bk, bx * bn], b)
                T.gemm(a, b, c)
            c_out = T.alloc_shared((bm, bn), dtype)
            for i, j in T.Parallel(bm, bn):
                c_out[i, j] = T.cast(c[i, j], dtype)
            T.copy(c_out, C[by * bm, bx * bn])

    return kernel


whole_extent_kernel = _whole_extent_tiled_kernel(512, 512, 512, 256, 512, 512)


def test_lower_whole_extent_copy_keeps_the_offset():
    # A tile that spans the whole matrix is still contiguous, so the copy
    # takes the 1-D path -- but it must keep the (dynamic) start offset. The
    # block index has to appear in the emitted address arithmetic.
    import re

    text = emit_prim_func(whole_extent_kernel)
    assert "xta.copy_region" in text
    assert "xta.program_id" in text
    # The offset is built from the program id, never a bare constant.
    offsets = re.findall(r"xta\.copy_region [^,]+, [^,]+, ([^,]+), ([^{]+)\{", text)
    assert offsets
    assert any("program_id" in text for _ in offsets)


@pytest.mark.parametrize("tile", [(256, 512, 512), (128, 512, 512), (256, 512, 256)])
def test_whole_extent_tile_device(txda_device: int, tile):
    # Regression for the offset bug: with a tile spanning the whole matrix the
    # copy is contiguous, and dropping the start offset made every block write
    # block 0 (rows >= bm stayed zero).
    import torch

    m = n = k = 512
    bm, bn, bk = tile
    compiled = _compile(_whole_extent_tiled_kernel(m, n, k, bm, bn, bk))
    a = torch.randint(-4, 4, (m, k), device="txda").to(torch.float16)
    b = torch.randint(-4, 4, (k, n), device="txda").to(torch.float16)
    c = torch.zeros((m, n), dtype=torch.float16, device="txda")
    compiled(a, b, c)
    torch.txda.synchronize()
    expected = torch.mm(a.cpu().float(), b.cpu().float())
    assert torch.allclose(c.float().cpu(), expected, rtol=1e-2, atol=1e-2)


def _k_loop_accum_kernel(m, n, k, bm, bn, bk, dtype=T.float16):
    """A tiled GEMM whose accumulator is one chain across the K loop."""

    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((k, n), dtype),
        C: T.Tensor((m, n), dtype),
    ):
        with T.Kernel(T.ceildiv(n, bn), T.ceildiv(m, bm)) as (bx, by):
            a = T.alloc_shared((bm, bk), dtype)
            b = T.alloc_shared((bk, bn), dtype)
            c = T.alloc_fragment((bm, bn), T.float32)
            T.clear(c)
            for kk in T.Pipelined(T.ceildiv(k, bk), num_stages=2):
                T.copy(A[by * bm, kk * bk], a)
                T.copy(B[kk * bk, bx * bn], b)
                T.gemm(a, b, c)
            c_out = T.alloc_shared((bm, bn), dtype)
            for i, j in T.Parallel(bm, bn):
                c_out[i, j] = T.cast(c[i, j], dtype)
            T.copy(c_out, C[by * bm, bx * bn])

    return kernel


k_loop_accum_kernel = _k_loop_accum_kernel(512, 512, 512, 128, 128, 128)


def test_emit_k_loop_accumulator_chain():
    # K85: only the first step seeds the blocked accumulator (c_prime) and only
    # the last one writes it back (c_drain). K88 takes over this shape by
    # default, so pin the pre-K88 form here.
    import os

    os.environ["TSM_SINGLE_REGION_ACCUM"] = "0"
    try:
        text = emit_prim_func(k_loop_accum_kernel)
    finally:
        os.environ.pop("TSM_SINGLE_REGION_ACCUM", None)
    gemms = [line for line in text.splitlines() if "xta.gemm" in line]
    assert len(gemms) == 4
    assert text.count("c_prime = true") == 1
    assert text.count("c_prime = false") == 3
    assert text.count("c_drain = true") == 1
    assert text.count("c_drain = false") == 3


def test_lower_k_loop_accumulator_dechannels_once(tmp_path):
    # With the chain enabled the K loop carries one dechannel (after the last
    # GEMM) instead of one per step. Pin the pre-K88 form: K88 removes the
    # prime and converts through the epilogue instead.
    import os

    os.environ["TSM_SINGLE_REGION_ACCUM"] = "0"
    try:
        text = _lower(tmp_path, k_loop_accum_kernel, "--xta-spm-allocate", "--xta-to-tx81", "--tx81-insert-barrier")
    finally:
        os.environ.pop("TSM_SINGLE_REGION_ACCUM", None)
    assert text.returncode == 0, text.stderr
    assert text.stdout.count("tx81.dechannel_norm") == 1
    # 4 steps: A norm + B norm per step, plus one C prime.
    assert text.stdout.count("tx81.channel_norm") == 4 + 4 + 1


def test_lower_k_loop_accumulator_opt_out(tmp_path):
    # TSM_BLOCKED_ACCUM=0 restores the per-step prime + dechannel form.
    import os

    os.environ["TSM_BLOCKED_ACCUM"] = "0"
    try:
        text = _lower(tmp_path, k_loop_accum_kernel, "--xta-spm-allocate", "--xta-to-tx81", "--tx81-insert-barrier")
    finally:
        os.environ.pop("TSM_BLOCKED_ACCUM", None)
    assert text.returncode == 0, text.stderr
    assert text.stdout.count("tx81.dechannel_norm") == 4


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_k_loop_accumulator_device(txda_device: int, dtype_name):
    import torch

    m = n = k = 512
    torch_dtype = getattr(torch, dtype_name)
    compiled = _compile(_k_loop_accum_kernel(m, n, k, 128, 128, 128, _GEMM_TEST_DTYPES[dtype_name]))
    a = torch.randint(-4, 4, (m, k), device="txda").to(torch_dtype)
    b = torch.randint(-4, 4, (k, n), device="txda").to(torch_dtype)
    c = torch.zeros((m, n), dtype=torch_dtype, device="txda")
    compiled(a, b, c)
    torch.txda.synchronize()
    expected = torch.mm(a.cpu().float(), b.cpu().float())
    assert torch.allclose(c.float().cpu(), expected, rtol=1e-2, atol=1e-2)


def _k_loop_kernel(m, n, k, bm, bn, bk, stages, dtype=T.float16):
    """A tiled GEMM with an explicit pipeline depth (K86)."""

    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((k, n), dtype),
        C: T.Tensor((m, n), dtype),
    ):
        with T.Kernel(T.ceildiv(n, bn), T.ceildiv(m, bm)) as (bx, by):
            a = T.alloc_shared((bm, bk), dtype)
            b = T.alloc_shared((bk, bn), dtype)
            c = T.alloc_fragment((bm, bn), T.float32)
            T.clear(c)
            for kk in T.Pipelined(T.ceildiv(k, bk), num_stages=stages):
                T.copy(A[by * bm, kk * bk], a)
                T.copy(B[kk * bk, bx * bn], b)
                T.gemm(a, b, c)
            c_out = T.alloc_shared((bm, bn), dtype)
            for i, j in T.Parallel(bm, bn):
                c_out[i, j] = T.cast(c[i, j], dtype)
            T.copy(c_out, C[by * bm, bx * bn])

    return kernel


def _staging_allocs(text: str) -> list[str]:
    return [line for line in text.splitlines() if "xta.alloc" in line and "memref<128x128xf16>" in line]


def _staging_copies(text: str) -> list[str]:
    return [line for line in text.splitlines() if "xta.copy_region" in line and "memref<512x512xf16>, memref<128x128xf16>" in line]


@pytest.mark.parametrize("stages,slots", [(1, 1), (2, 2), (3, 3)])
def test_emit_pipeline_slots_follow_num_stages(stages, slots):
    # K86: the kernel chooses the depth through num_stages, with no environment
    # switch. Each staged operand gets `num_stages` independent SPM buffers and
    # the steps rotate through them.
    text = emit_prim_func(_k_loop_kernel(512, 512, 512, 128, 128, 128, stages))
    # a and b slots, plus the epilogue's c_out and the blocked-order temp (K88).
    assert len(_staging_allocs(text)) == 2 * slots + 2
    copies = _staging_copies(text)
    assert len(copies) == 8
    a_slots = [line.split(",")[1].strip() for line in copies[0::2]]
    assert len(set(a_slots)) == slots
    for index, slot in enumerate(a_slots):
        assert slot == a_slots[index % slots]


def test_emit_pipeline_single_slot_reuses_the_buffer():
    # num_stages=1 keeps the pre-K86 form: one staging buffer per operand.
    text = emit_prim_func(_k_loop_kernel(512, 512, 512, 128, 128, 128, 1))
    copies = _staging_copies(text)
    a_slots = {line.split(",")[1].strip() for line in copies[0::2]}
    assert len(a_slots) == 1


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_pipeline_device(txda_device: int, dtype_name):
    # num_stages=3 in the kernel body is the only switch: the rotated form must
    # produce the same result as the single-slot one.
    import torch

    m = n = k = 512
    torch_dtype = getattr(torch, dtype_name)
    compiled = _compile(_k_loop_kernel(m, n, k, 128, 128, 128, 3, _GEMM_TEST_DTYPES[dtype_name]))
    a = torch.randint(-4, 4, (m, k), device="txda").to(torch_dtype)
    b = torch.randint(-4, 4, (k, n), device="txda").to(torch_dtype)
    c = torch.zeros((m, n), dtype=torch_dtype, device="txda")
    compiled(a, b, c)
    torch.txda.synchronize()
    expected = torch.mm(a.cpu().float(), b.cpu().float())
    assert torch.allclose(c.float().cpu(), expected, rtol=1e-2, atol=1e-2)


# -- K88 single-region blocked accumulator ---------------------------------


def _blocked_accum_alloc(text: str) -> list[str]:
    return [line for line in text.splitlines() if "xta.alloc" in line and "memref<128x128xf32>" in line]


def _bias_epilogue_kernel(m, n, k, bm, bn, bk, dtype=T.float16):
    """The same K loop but with an epilogue that reads a second buffer."""

    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((k, n), dtype),
        C: T.Tensor((m, n), dtype),
        bias: T.Tensor((n,), dtype),
    ):
        with T.Kernel(T.ceildiv(n, bn), T.ceildiv(m, bm)) as (bx, by):
            a = T.alloc_shared((bm, bk), dtype)
            b = T.alloc_shared((bk, bn), dtype)
            bias_s = T.alloc_shared((bn,), dtype)
            c = T.alloc_fragment((bm, bn), T.float32)
            T.copy(bias[bx * bn], bias_s)
            T.clear(c)
            for kk in T.Pipelined(T.ceildiv(k, bk), num_stages=1):
                T.copy(A[by * bm, kk * bk], a)
                T.copy(B[kk * bk, bx * bn], b)
                T.gemm(a, b, c)
            c_out = T.alloc_shared((bm, bn), dtype)
            for i, j in T.Parallel(bm, bn):
                c_out[i, j] = T.cast(c[i, j], dtype) + bias_s[j]
            T.copy(c_out, C[by * bm, bx * bn])

    return kernel


def test_emit_single_region_accumulator():
    # K88: the engine writes its blocked layout into the kernel's C buffer, so
    # C is allocated blocked, the GEMM neither primes nor drains it, and the
    # epilogue converts once through a channel-blocked copy.
    text = emit_prim_func(_k_loop_kernel(512, 512, 512, 128, 128, 128, 1))
    allocs = _blocked_accum_alloc(text)
    assert len(allocs) == 1
    assert "channel_blocked" in allocs[0]
    assert "c_prime = false" in text
    assert "c_drain = false" in text
    assert text.count("channel_blocked") == 2


def test_emit_single_region_accumulator_opt_out():
    import os

    os.environ["TSM_SINGLE_REGION_ACCUM"] = "0"
    try:
        text = emit_prim_func(_k_loop_kernel(512, 512, 512, 128, 128, 128, 1))
    finally:
        os.environ.pop("TSM_SINGLE_REGION_ACCUM", None)
    assert "channel_blocked" not in text


def test_emit_single_region_accumulator_keeps_row_major_for_bias():
    # A broadcast epilogue reads the accumulator in row-major order, so the
    # single-region form must not engage.
    text = emit_prim_func(_bias_epilogue_kernel(512, 512, 512, 128, 128, 128))
    assert "channel_blocked" not in text


def _grouped_kernel(m, n, k, bm, bn, bk, group, dtype=T.float16):
    """G M tiles per block with one shared B tile (K87)."""

    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((k, n), dtype),
        C: T.Tensor((m, n), dtype),
    ):
        with T.Kernel(T.ceildiv(n, bn), T.ceildiv(m, bm * group)) as (bx, by):
            b = T.alloc_shared((bk, bn), dtype)
            a = [T.alloc_shared((bm, bk), dtype) for _ in range(group)]
            c = [T.alloc_fragment((bm, bn), T.float32) for _ in range(group)]
            pairs = list(enumerate(zip(a, c)))
            for _g, (_a, c_g) in pairs:
                T.clear(c_g)
            for kk in T.Pipelined(T.ceildiv(k, bk), num_stages=1):
                T.copy(B[kk * bk, bx * bn], b)
                for g, (a_g, _c) in pairs:
                    T.copy(A[by * bm * group + g * bm, kk * bk], a_g)
                for _g, (a_g, c_g) in pairs:
                    T.gemm(a_g, b, c_g)
            c_out = T.alloc_shared((bm, bn), dtype)
            for g, (_a, c_g) in pairs:
                for i, j in T.Parallel(bm, bn):
                    c_out[i, j] = T.cast(c_g[i, j], dtype)
                T.copy(c_out, C[by * bm * group + g * bm, bx * bn])

    return kernel


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_grouped_m_device(txda_device: int, dtype_name):
    import torch

    m = n = k = 512
    torch_dtype = getattr(torch, dtype_name)
    compiled = _compile(_grouped_kernel(m, n, k, 128, 128, 128, 2, _GEMM_TEST_DTYPES[dtype_name]))
    a = torch.randint(-4, 4, (m, k), device="txda").to(torch_dtype)
    b = torch.randint(-4, 4, (k, n), device="txda").to(torch_dtype)
    c = torch.zeros((m, n), dtype=torch_dtype, device="txda")
    compiled(a, b, c)
    torch.txda.synchronize()
    expected = torch.mm(a.cpu().float(), b.cpu().float())
    assert torch.allclose(c.float().cpu(), expected, rtol=1e-2, atol=1e-2)


def test_gemm_config_selector():
    from tilelang.tsingmicro import GemmConfig, select_gemm_config

    # The big tile wins once the grid still fills the device (2048^3, 4096^3).
    assert select_gemm_config(2048, 2048, 2048) == GemmConfig(512, 512, 512, 1, True)
    assert select_gemm_config(4096, 4096, 4096) == GemmConfig(512, 512, 512, 1, True)
    # 1024^3 leaves 4 blocks either way, so the baseline tile is safer.
    assert select_gemm_config(1024, 1024, 1024) == GemmConfig(256, 512, 512, 1, True)
    # Narrow N cannot use the blocked layout.
    assert select_gemm_config(256, 100, 256) == GemmConfig(256, 512, 512, 1, False)
    # f32 doubles the footprint, so the big tile does not fit; from 2048^3 up it
    # uses the wide-N f32 tile, and 1024^3 falls back (its grid would be 4).
    assert select_gemm_config(2048, 2048, 2048, element_bytes=4) == GemmConfig(256, 1024, 128, 1, True)
    assert select_gemm_config(1024, 1024, 1024, element_bytes=4) == GemmConfig(256, 512, 512, 1, True)
    # A static activation can be prepacked too; on the largest f32 shape that
    # widens the tile and removes the per-step A channel norm.
    assert select_gemm_config(4096, 4096, 4096, element_bytes=4, static_a=True) == GemmConfig(512, 512, 128, 1, True, True)
    assert select_gemm_config(2048, 2048, 2048, element_bytes=4, static_a=True) == GemmConfig(256, 1024, 128, 1, True, True)
    assert select_gemm_config(4096, 4096, 4096, element_bytes=2, static_a=True) == GemmConfig(512, 512, 512, 1, True)
    # K87: when the 512-tile cannot fill a wave, two M tiles per block share one
    # B tile. 1536x2048 leaves 12 blocks at the 512-tile but 24 at 256, so the
    # grouped grid still covers the device (0.8538 -> 0.6823 ms on device 31).
    assert select_gemm_config(1536, 2048, 2048) == GemmConfig(256, 512, 512, group=2, prepack_b=False)
    # One wave or fewer does not group: the grid would collapse.
    assert select_gemm_config(1024, 2048, 2048) == GemmConfig(256, 512, 512, 1, True)
    assert select_gemm_config(2048, 1024, 2048) == GemmConfig(256, 512, 512, 1, True)
    # A grouped block copies two whole M tiles, so M must be a multiple of
    # block_m * group; 1280 is not (2.5 tiles), and falls back to the ungrouped
    # 256-tile even though its grid would allow grouping.
    assert select_gemm_config(1280, 2048, 2048) == GemmConfig(256, 512, 512, 1, True)


def _grouped_builder_kernel():
    from tilelang.tsingmicro import build_gemm_kernel
    from tilelang.tsingmicro import GemmConfig

    return build_gemm_kernel(1536, 2048, 2048, GemmConfig(256, 512, 512, group=2, prepack_b=False))


def test_emit_gemm_builder_groups_two_m_tiles():
    # The builder turns GemmConfig.group into two A staging buffers and two
    # accumulators, and issues one GEMM per M tile per K step.
    text = emit_prim_func(_grouped_builder_kernel())
    steps = 2048 // 512
    accs = [line for line in text.splitlines() if "xta.alloc" in line and "memref<256x512xf32>" in line]
    a_copies = [line for line in text.splitlines() if "xta.copy_region %arg0" in line and "extents = array<i64: 256, 512>" in line]
    assert len(accs) == 2
    assert len(a_copies) == 2 * steps
    assert text.count("xta.gemm") == 2 * steps


def test_emit_gemm_builder_rejects_a_partial_tile():
    from tilelang.tsingmicro import build_gemm_kernel
    from tilelang.tsingmicro import GemmConfig

    # 1792 is not a whole number of 512-row blocks; the kernel copies whole
    # tiles and has no boundary predicate, so the builder must refuse.
    with pytest.raises(ValueError, match="whole number of tiles"):
        build_gemm_kernel(1792, 2048, 2048, GemmConfig(256, 512, 512, group=2, prepack_b=False))
    with pytest.raises(ValueError, match="whole number of tiles"):
        build_gemm_kernel(1536, 2000, 2048, GemmConfig(256, 512, 512, group=2, prepack_b=False))


@pytest.mark.parametrize("group", [1, 2])
def test_gemm_builder_device(txda_device: int, group):
    # The builder must produce the same numbers as torch.mm for both the plain
    # and the grouped form (K87).
    import torch

    from tilelang.tsingmicro import build_gemm_kernel
    from tilelang.tsingmicro import GemmConfig

    m = n = 512
    k = 512
    kernel = build_gemm_kernel(m, n, k, GemmConfig(256, 512, 512, group=group, prepack_b=False))
    compiled = _compile(kernel)
    a = torch.randint(-4, 4, (m, k), device="txda").to(torch.float16)
    b = torch.randint(-4, 4, (k, n), device="txda").to(torch.float16)
    c = torch.zeros((m, n), dtype=torch.float16, device="txda")
    compiled(a, b, c)
    torch.txda.synchronize()
    expected = torch.mm(a.cpu().float(), b.cpu().float())
    assert torch.allclose(c.float().cpu(), expected, rtol=1e-2, atol=1e-2)
