# Copyright (c) 2026 TsingMicro Tech. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""TX81 language dialect: the default TileLang surface plus TX81 extensions.

Selected statically by import path, like the other backends::

    import tilelang.tsingmicro.language as T

The only overrides are multi-axis reductions (expanded by the TX81 emitter)
and TX81-only tile-region atomics.
"""

from __future__ import annotations

from tilelang.language import *  # noqa: F401,F403
from tilelang.language import __all__ as _BASE_ALL

from .atomic import atomic_mul  # noqa: F401
from .copy_1d import copy_1d  # noqa: F401
from .reduce import reduce, reduce_max, reduce_min, reduce_sum  # noqa: F401

__tilelang_dialect__ = "tsingmicro"
__all__ = list(dict.fromkeys([*_BASE_ALL, "atomic_mul", "copy_1d", "reduce", "reduce_max", "reduce_min", "reduce_sum"]))
