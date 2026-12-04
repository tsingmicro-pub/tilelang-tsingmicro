# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""TileLang kernel: row-major DDR -> engine blocked layout.

`prepack_blocked` uses this instead of torch's `permute().contiguous()`, whose
non-contiguous copy runs at about 0.1 GB/s on the device (see
`docs/compiler_internals/tsm_mlir_tx81_blocked_prepack.md`). One block copies a
`rows x 64` channel slice into the blocked position, so both sides move whole
rows through the DMA engines.
"""

from __future__ import annotations

import tilelang
import tilelang.tsingmicro.language as T

BLOCK = 64


@tilelang.jit(target="tx81", execution_backend="txda")
def prepack_kernel(src, dst, block: int = BLOCK, rows: int = 256, dtype: str = "float16"):
    K, N = T.const("K, N")
    src: T.Tensor((K, N), dtype)
    dst: T.Tensor((N // block * K, block), dtype)
    with T.Kernel(T.ceildiv(N, block), T.ceildiv(K, rows)) as (bx, by):
        tile = T.alloc_shared((rows, block), dtype)
        T.copy(src[by * rows, bx * block], tile)
        T.copy(tile, dst[bx * K + by * rows, 0])
