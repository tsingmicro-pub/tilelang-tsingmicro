#!/usr/bin/env bash
#
# Convenience wrapper for maint/scripts/build_tsm_mlir.sh.
#
#   ./build_tsm_mlir.sh                 # full build (default)
#   ./build_tsm_mlir.sh --test          # full build + T0 tests
#   ./build_tsm_mlir.sh --whl --test    # wheel + import verification
#   ./build_tsm_mlir.sh --help

set -euo pipefail

exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/maint/scripts/build_tsm_mlir.sh" "$@"
