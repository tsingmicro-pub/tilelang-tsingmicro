# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Pick a TX81 GEMM tile and grouping for a shape.

The choice is based on measurements recorded in
`docs/compiler_internals/tsm_mlir_tx81_blocked_prepack.md` and the backlog doc
`docs/compiler_internals/tsm_mlir_tx81_backlog.md` §4. On 2048-cubed f16 with a
pre-packed static weight B:

    (512,512,512)     0.787 ms
    (256,512,512) x2  0.793 ms
    (256,512,512)     1.021 ms
    no pre-pack       1.006 ms

The big tile and the grouping only win when they still fill the device: below
about 16 blocks the grid is too small and the baseline tile is faster.
`build_gemm_kernel` (``tilelang/tsingmicro/kernels/gemm.py``) turns the returned config
into a kernel, including the M-grouping.
"""

from __future__ import annotations

from dataclasses import dataclass

BLOCK = 64
# One wave is the chip's 16 tiles (tsm_mlir_tx81_worker_tile_model.md). A tile
# needs at least one wave to be worth using, and the M-grouping divides the
# block count by G, so it only pays once the ungrouped grid needs more than one
# wave to absorb that reduction.
TILE_WAVE = 16
MIN_BLOCKS = TILE_WAVE


@dataclass(frozen=True)
class GemmConfig:
    """Tile shape, M-grouping, and whether B is pre-packed."""

    block_m: int
    block_n: int
    block_k: int
    group: int = 1
    prepack_b: bool = True
    prepack_a: bool = False


def _blocks(m: int, n: int, block_m: int, block_n: int, group: int = 1) -> int:
    return -(-m // (block_m * group)) * -(-n // block_n)


def select_gemm_config(m: int, n: int, k: int, element_bytes: int = 2, static_a: bool = False) -> GemmConfig:
    """Return the measured-best tile for a static-weight GEMM.

    A caller that uses `prepack_b=True` passes ``prepack_blocked(B)`` to the
    kernel and compiles it with ``TSM_PREPACKED_PARAMS=<b index>``.
    ``element_bytes`` is 4 for f32: the (512,512,512) tile then needs about
    4 MiB of SPM and does not fit, so it is only offered for 2-byte inputs.
    ``group > 1`` needs ``m % (block_m * group) == 0``; use
    :func:`tilelang.tsingmicro.build_gemm_kernel` to build the kernel and it
    rejects a shape it cannot tile instead of reading out of bounds.

    ``static_a`` marks an activation that the caller can prepack once (its
    producer already writes the blocked layout, or it is a reused buffer).
    For f32 that is the largest single win: the A channel norm copies a
    bm*bk*4B tile per step, and 4096^3 drops from 13.15 to 9.90 ms.
    """

    # f32 moves twice the bytes per FLOP; a wide N tile (matching the Triton
    # autotune winner) keeps the B stream down and wins from 2048^3 up. With a
    # static A the wider 512x512x128 tile wins on the largest shapes because
    # both operands arrive blocked and the copy is contiguous.
    if element_bytes == 4 and n > BLOCK and n % 512 == 0:
        if static_a and n % 512 == 0 and _blocks(m, n, 512, 512) >= MIN_BLOCKS and m >= 4096:
            return GemmConfig(512, 512, 128, group=1, prepack_b=True, prepack_a=True)
        if n % 1024 == 0 and _blocks(m, n, 256, 1024) >= MIN_BLOCKS:
            return GemmConfig(256, 1024, 128, group=1, prepack_b=True, prepack_a=static_a)
    if n > BLOCK and n % 512 == 0:
        if element_bytes == 2 and _blocks(m, n, 512, 512) >= MIN_BLOCKS:
            return GemmConfig(512, 512, 512, group=1, prepack_b=True)
        # The 512-tile leaves the chip under-filled here. Grouping serves two M
        # tiles per block with one shared B tile, which halves the B stream; it
        # pays once the ungrouped 256-tile grid needs more than one wave, so
        # the reduced grid still covers the device. Measured (f16, device 31,
        # 256,512,512): 1536x2048x2048 0.8538 -> 0.6823 ms. At one wave or
        # fewer the grid collapses and the 256-tile with G=1 wins
        # (2048x1024x2048: 0.5733 vs 0.6060 ms).
        # `m % 512 == 0` keeps both M tiles whole: the kernel copies a whole
        # tile per group member and has no boundary predicate.
        if element_bytes == 2 and m % 512 == 0 and _blocks(m, n, 256, 512) > TILE_WAVE:
            # At the 256-tile size a pre-packed B is neutral or slightly
            # negative (2048-cubed: 0.8413 plain vs 0.8400 packed), so the
            # grouped path leaves it off and saves the caller the extra pass.
            return GemmConfig(256, 512, 512, group=2, prepack_b=False)
        # A pre-packed B is also what makes the f32 tile fit: without it the
        # B staging plus its channel-norm scratch exceed the capacity.
        return GemmConfig(256, 512, 512, group=1, prepack_b=True)
    # Narrow or unaligned N: the pre-packed blocked layout does not apply.
    return GemmConfig(256, 512, 512, group=1, prepack_b=False)
