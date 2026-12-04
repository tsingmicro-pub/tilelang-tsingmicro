#!/usr/bin/env bash
#
# Convenience wrapper for maint/scripts/run_tsm_mlir_tests.py.
#
#   ./run_tsm_mlir_tests.sh                 # project host tests + summary
#   ./run_tsm_mlir_tests.sh --scope all     # all discovered testing/ suites
#   ./run_tsm_mlir_tests.sh --build         # build/install, then test
#   ./run_tsm_mlir_tests.sh --list          # show discovered suites
#
# The project scope includes testing/tileops_tsm, the TileOPs wave-1 suite
# (elementwise, norm, softmax, reduction). It needs the sibling TileOPs
# checkout and a TX81 device; without either, its cases skip instead of failing.
#
# The default validation target is the async gather-scatter entry plus the
# matching barrier mode. Set TSM_ASYNC_GATHER_SCATTER=0 to compare against the
# synchronous entry when diagnosing a new problem.

set -euo pipefail

export TSM_ASYNC_GATHER_SCATTER="${TSM_ASYNC_GATHER_SCATTER:-1}"

# Clear the kernel JIT cache so stale entries cannot mask compiler or codegen
# changes. Respect TILELANG_CACHE_DIR when the caller overrides it.
cache_dir="${TILELANG_CACHE_DIR:-$HOME/.tilelang/cache}"
rm -rf "$cache_dir"

exec python3 "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/maint/scripts/run_tsm_mlir_tests.py" "$@"
