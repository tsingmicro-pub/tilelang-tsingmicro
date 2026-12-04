# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Build a TX81 GEMM kernel for a selected :class:`GemmConfig`.

`select_gemm_config` picks the tile and the M-grouping from measurements; this
module turns that choice into a real ``PrimFunc``, so a caller does not have to
reproduce the kernel body (and its SPM layout assumptions) by hand.

The grouping ("G") serves G M tiles per block with one B tile held in SPM. B is
two thirds of the DDR traffic at the usual tile, so grouping cuts the B stream
by G at the cost of one accumulator per M tile (K87). It only pays when the
ungrouped grid would need more than one wave of the chip's 16 tiles
(`tsm_mlir_tx81_worker_tile_model.md`); `select_gemm_config` enforces that.

Example:

    from tilelang.tsingmicro import build_gemm_kernel, select_gemm_config

    config = select_gemm_config(M, N, K)
    kernel = build_gemm_kernel(M, N, K, config)
    compiled = tilelang.compile(kernel, target="tx81", execution_backend="txda")
    compiled(A, B, C)

A pre-packed weight is a compile-time switch, not a kernel-body change: pass
``prepack_blocked(B)`` and compile with ``TSM_PREPACKED_PARAMS=<b index>`` (see
`tsm_mlir_tx81_blocked_prepack.md`). The kernel body below is the same either
way, which is why this module does not take a ``prepack_b`` flag.
"""

from .gemm_config import GemmConfig

DEFAULT_DTYPE = "float16"


def build_gemm_kernel(m: int, n: int, k: int, config: GemmConfig, dtype: str = DEFAULT_DTYPE):
    """Return ``C = A @ B`` as a TX81 ``PrimFunc`` for one measured config.

    ``m``, ``n`` and ``k`` are the static problem shape (the backend requires
    static shapes). ``dtype`` is the input/output element type; the accumulator
    is always f32. ``config.group`` must tile M exactly: the last block may be
    short on M only if ``m`` is a multiple of ``block_m * group``.
    """

    import tilelang.tsingmicro.language as T

    block_m = config.block_m
    block_n = config.block_n
    block_k = config.block_k
    group = config.group
    if group < 1:
        raise ValueError(f"group must be at least 1, got {group}")
    if block_m <= 0 or block_n <= 0 or block_k <= 0:
        raise ValueError(f"tile extents must be positive, got ({block_m}, {block_n}, {block_k})")
    # Every copy moves a whole tile, so a partial trailing tile would read past
    # the operand. The emitter requires static shapes and has no boundary
    # predicate (no `if` support), so reject instead of reading out of bounds.
    if m % (block_m * group) or n % block_n or k % block_k:
        raise ValueError(
            "the problem shape must be a whole number of tiles: "
            f"M % (block_m * group) = {m % (block_m * group)}, "
            f"N % block_n = {n % block_n}, K % block_k = {k % block_k} "
            f"for M,N,K = {m},{n},{k} and tile ({block_m},{block_n},{block_k}) with group {group}"
        )

    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((k, n), dtype),
        C: T.Tensor((m, n), dtype),
    ):
        with T.Kernel(T.ceildiv(n, block_n), T.ceildiv(m, block_m * group)) as (bx, by):
            b = T.alloc_shared((block_k, block_n), dtype)
            a = [T.alloc_shared((block_m, block_k), dtype) for _ in range(group)]
            c = [T.alloc_fragment((block_m, block_n), T.float32) for _ in range(group)]
            pairs = list(enumerate(zip(a, c)))
            for _g, (_a, c_g) in pairs:
                T.clear(c_g)
            # num_stages=1 keeps the single staging slot: the multi-slot
            # rotation is measured-neutral on this backend (pipeline doc §9).
            for kk in T.Pipelined(T.ceildiv(k, block_k), num_stages=1):
                T.copy(B[kk * block_k, bx * block_n], b)
                for g, (a_g, _c) in pairs:
                    T.copy(A[by * block_m * group + g * block_m, kk * block_k], a_g)
                for _g, (a_g, c_g) in pairs:
                    T.gemm(a_g, b, c_g)
            # The epilogue converts one M tile at a time through one shared
            # buffer, so grouping does not add a second output staging area.
            c_out = T.alloc_shared((block_m, block_n), dtype)
            for g, (_a, c_g) in pairs:
                for i, j in T.Parallel(block_m, block_n):
                    c_out[i, j] = T.cast(c_g[i, j], dtype)
                T.copy(c_out, C[by * block_m * group + g * block_m, bx * block_n])

    return kernel
