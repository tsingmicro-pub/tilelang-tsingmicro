#!/usr/bin/env bash
#
# One-click build for the TSM MLIR interface layer.
#
#   ./maint/scripts/build_tsm_mlir.sh                 # full build (default)
#   ./maint/scripts/build_tsm_mlir.sh --test          # full build + T0 tests
#   ./maint/scripts/build_tsm_mlir.sh --editable      # full build + editable install
#   ./maint/scripts/build_tsm_mlir.sh --whl           # build a wheel
#   ./maint/scripts/build_tsm_mlir.sh --check-only    # toolchain check only
#
# The full build configures the main tree with TSM_USE_MLIR=ON, builds every
# target, then builds the tsm-opt tool and the vendored CRT. Paths can be
# overridden with LLVM_SYSPATH, MLIR_DIR, LLVM_DIR, or PYBIND11_DIR. The main
# build defaults to CUDA, ROCm, Ascend, and the TVM LLVM backend off; override
# EXTRA_CMAKE_ARGS to change the backend set.
#
# Exit status is non-zero on the first failed step. Build command output goes
# to BUILD_LOG (default /tmp/tsm_mlir_build.log) unless --verbose is used.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LLVM_SYSPATH="${LLVM_SYSPATH:-/login_home/chengwei/workspace/gerrit/llvm-22}"
MLIR_DIR="${MLIR_DIR:-${LLVM_SYSPATH}/lib/cmake/mlir}"
LLVM_DIR="${LLVM_DIR:-${LLVM_SYSPATH}/lib/cmake/llvm}"
# The vendored TX81 CRT is part of the CMake build and needs the deps tree.
TX8_DEPS_ROOT="${TX8_DEPS_ROOT:-/login_home/chengwei/workspace/gerrit/tx81_deps}"
export LLVM_SYSPATH TX8_DEPS_ROOT

MAIN_BUILD_DIR="${MAIN_BUILD_DIR:-${ROOT}/build}"
TX81_BUILD_DIR="${TX81_BUILD_DIR:-${ROOT}/build-tsm-opt}"
DEFAULT_MAIN_CMAKE_ARGS="${DEFAULT_MAIN_CMAKE_ARGS:--DUSE_CUDA=OFF -DUSE_ROCM=OFF -DUSE_ASCEND=OFF -DUSE_LLVM=OFF}"
BUILD_LOG="${BUILD_LOG:-/tmp/tsm_mlir_build.log}"

MODE="full"
DO_CLEAN_ONLY=0
DO_TEST=0
DO_INSTALL=0
DO_EDITABLE=0
DO_CHECK_ONLY=0
WHEEL_PATH=""
VERBOSE=0
JOBS="${JOBS:-$(command -v nproc >/dev/null 2>&1 && nproc || sysctl -n hw.ncpu)}"
STEP=0
TOTAL_STEPS=0
BUILD_START=$SECONDS

# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

if [[ -t 1 && -z "${NO_COLOR:-}" ]]; then
  C_RESET=$'\033[0m'
  C_BOLD=$'\033[1m'
  C_BLUE=$'\033[1;34m'
  C_GREEN=$'\033[1;32m'
  C_RED=$'\033[1;31m'
  C_YELLOW=$'\033[1;33m'
  C_DIM=$'\033[2m'
else
  C_RESET=""
  C_BOLD=""
  C_BLUE=""
  C_GREEN=""
  C_RED=""
  C_YELLOW=""
  C_DIM=""
fi

usage() {
  cat <<'EOF'
One-click build for the TSM MLIR interface layer.

Usage: ./build_tsm_mlir.sh [options]

  --editable     After the full build, install the package in editable mode
  --whl          Build a wheel with TSM_USE_MLIR=ON (output: $WHL_DIR or ./dist)
  --test         Run the T0 C++ and Python tests after building
  --install      After the full build, install to INSTALL_PREFIX (default ./install)
  --clean        Remove project build caches, __pycache__/.pytest_cache, and
                 exit (keeps ccache)
  --check-only   Print the toolchain check and exit
  --jobs N       Parallel build jobs (default: nproc)
  --verbose, -v  Stream build command output instead of writing BUILD_LOG
  -h, --help     Show this help

Default: full build (main tree, tsm-opt, and the CRT).

Environment:
  LLVM_SYSPATH   LLVM/MLIR installation (default: /login_home/chengwei/workspace/gerrit/llvm-22)
  MLIR_DIR       MLIR CMake package directory
  LLVM_DIR       LLVM CMake package directory
  PYBIND11_DIR   pybind11 CMake package directory
  TX8_DEPS_ROOT  TX81 deps tree used to build the vendored CRT
                 (default: /login_home/chengwei/workspace/gerrit/tx81_deps)
  EXTRA_CMAKE_ARGS  Extra CMake options for the main build; defaults to
                    "-DUSE_CUDA=OFF -DUSE_ROCM=OFF -DUSE_ASCEND=OFF -DUSE_LLVM=OFF"
  BUILD_LOG      Build command log (default: /tmp/tsm_mlir_build.log)
EOF
  exit "${1:-0}"
}

banner() {
  printf '\n%s%s%s\n' "$C_BOLD" "TSM MLIR build" "$C_RESET"
  printf '%s\n' "${C_DIM}────────────────────────────────────────────${C_RESET}"
  local build_dir="${MAIN_BUILD_DIR}"
  local mode_suffix=""
  if [[ "$MODE" == "clean" ]]; then
    build_dir="(all project build caches)"
  elif [[ "$MODE" == "full" ]]; then
    build_dir="${MAIN_BUILD_DIR} + ${TX81_BUILD_DIR}"
    if [[ "$DO_EDITABLE" == 1 ]]; then
      mode_suffix=" (editable install)"
    fi
  fi
  printf '  %-12s %s\n' "Mode" "${MODE}${mode_suffix}"
  printf '  %-12s %s\n' "Build dir" "${build_dir}"
  printf '  %-12s %s\n' "Jobs" "${JOBS}"
  printf '  %-12s %s\n' "Log" "$([[ "$VERBOSE" == 1 ]] && echo "(streaming)" || echo "$BUILD_LOG")"
  printf '  %-12s %s\n' "LLVM" "${LLVM_SYSPATH}"
}

step() {
  STEP=$((STEP + 1))
  printf '\n%s[%d/%d]%s %s\n' "$C_BLUE" "$STEP" "$TOTAL_STEPS" "$C_RESET" "$*"
}

ok()   { printf '  %s✔%s %s\n' "$C_GREEN" "$C_RESET" "$*"; }
info() { printf '  %s·%s %s\n' "$C_DIM" "$C_RESET" "$*"; }
warn() { printf '  %s!%s %s\n' "$C_YELLOW" "$C_RESET" "$*" >&2; }
fail() { printf '  %s✖%s %s\n' "$C_RED" "$C_RESET" "$*" >&2; }
die()  { fail "$*"; exit 1; }

run() {
  local start=$SECONDS
  info "→ $*"
  if [[ "$VERBOSE" == 1 ]]; then
    "$@" || { fail "command failed: $*"; return 1; }
  else
    "$@" >>"${BUILD_LOG}" 2>&1 || {
      fail "command failed: $*"
      info "log: ${BUILD_LOG}"
      return 1
    }
  fi
  ok "done in $((SECONDS - start))s"
}

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------

while [[ $# -gt 0 ]]; do
  case "$1" in
    --editable)   DO_EDITABLE=1 ;;
    --whl)        MODE="whl" ;;
    --clean)      DO_CLEAN_ONLY=1 ;;
    --test)       DO_TEST=1 ;;
    --install)    DO_INSTALL=1 ;;
    --check-only) DO_CHECK_ONLY=1 ;;
    --jobs)       shift; JOBS="${1:?--jobs requires a value}" ;;
    --jobs=*)     JOBS="${1#--jobs=}" ;;
    --verbose|-v) VERBOSE=1 ;;
    -h|--help)    usage 0 ;;
    *) echo "unknown option: $1" >&2; usage 1 ;;
  esac
  shift
done

if [[ "$DO_CLEAN_ONLY" == 1 ]]; then
  MODE="clean"
  TOTAL_STEPS=1
elif [[ "$DO_CHECK_ONLY" == 1 ]]; then
  TOTAL_STEPS=1
elif [[ "$MODE" == "full" ]]; then
  TOTAL_STEPS=4
  if [[ "$DO_EDITABLE" == 1 ]]; then TOTAL_STEPS=$((TOTAL_STEPS + 1)); fi
  if [[ "$DO_INSTALL" == 1 ]]; then TOTAL_STEPS=$((TOTAL_STEPS + 1)); fi
  if [[ "$DO_TEST" == 1 ]]; then TOTAL_STEPS=$((TOTAL_STEPS + 1)); fi
else
  TOTAL_STEPS=2
  if [[ "$DO_TEST" == 1 ]]; then TOTAL_STEPS=$((TOTAL_STEPS + 1)); fi
fi

resolve_pybind11_dir() {
  if [[ -n "${PYBIND11_DIR:-}" ]]; then
    printf '%s\n' "$PYBIND11_DIR"
    return
  fi
  python3 -m pybind11 --cmakedir 2>/dev/null || true
}

find_module() {
  local dir="$1"
  [[ -d "$dir" ]] || return 0
  find "$dir" -maxdepth 1 -name 'tilelang_tsm_exchange*.so' -print -quit 2>/dev/null || true
}

# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

check_toolchain() {
  step "Toolchain"
  [[ -x "${LLVM_SYSPATH}/bin/llvm-config" ]] || die "missing ${LLVM_SYSPATH}/bin/llvm-config"
  [[ -f "${MLIR_DIR}/MLIRConfig.cmake" ]] || die "missing ${MLIR_DIR}/MLIRConfig.cmake"
  [[ -f "${LLVM_DIR}/LLVMConfig.cmake" ]] || die "missing ${LLVM_DIR}/LLVMConfig.cmake"

  local version
  version="$("${LLVM_SYSPATH}/bin/llvm-config" --version)"
  ok "LLVM ${version}  ${LLVM_SYSPATH}"
  ok "MLIR        ${MLIR_DIR}"
  ok "LLVM        ${LLVM_DIR}"
  ok "pybind11    ${PYBIND11_DIR}"

  if [[ "${version}" != 22.* ]]; then
    die "expected LLVM 22.x, found ${version}"
  fi

  if [[ -d "${LLVM_SYSPATH}/python_packages/mlir_core" ]]; then
    local mlir_path
    mlir_path="$(PYTHONPATH="${LLVM_SYSPATH}/python_packages/mlir_core${PYTHONPATH:+:${PYTHONPATH}}" \
      python3 -c 'import mlir.ir as ir; print(ir.__file__)' 2>/dev/null || true)"
    if [[ -n "${mlir_path}" ]]; then
      ok "mlir python ${mlir_path}"
    fi
  fi

  [[ -n "${PYBIND11_DIR}" ]] || die "pybind11 not found; install pybind11 or set PYBIND11_DIR"
  [[ -f "${PYBIND11_DIR}/pybind11Config.cmake" ]] || die "missing ${PYBIND11_DIR}/pybind11Config.cmake"

  if command -v ccache >/dev/null 2>&1; then
    ok "ccache      $(ccache --version | sed -n '1s/^ccache version //p')"
  else
    info "ccache not found; full rebuilds will not reuse compiled objects"
  fi
}

configure_main() {
  step "Configure main tree"
  [[ -f "${ROOT}/3rdparty/tvm/CMakeLists.txt" ]] || \
    die "3rdparty/tvm is not initialized; run: git submodule update --init --recursive"
  local main_args="${EXTRA_CMAKE_ARGS-${DEFAULT_MAIN_CMAKE_ARGS}}"
  local extra_args=()
  if [[ -n "${main_args}" ]]; then
    read -r -a extra_args <<< "${main_args}"
  fi
  info "backends: ${main_args:-project defaults}"
  run cmake -G Ninja -S "${ROOT}" -B "${MAIN_BUILD_DIR}" \
    -DTSM_USE_MLIR=ON \
    -DMLIR_DIR="${MLIR_DIR}" \
    -DLLVM_DIR="${LLVM_DIR}" \
    -Dpybind11_DIR="${PYBIND11_DIR}" \
    -DTX8_DEPS_ROOT="${TX8_DEPS_ROOT}" \
    -DLLVM_SYSPATH="${LLVM_SYSPATH}" \
    -DTSM_MLIR_BUILD_TEST=ON \
    -DCMAKE_BUILD_TYPE=Release \
    "${extra_args[@]}"
}

build_main() {
  step "Build main tree"
  run cmake --build "${MAIN_BUILD_DIR}" -j "${JOBS}"
  local module
  module="$(find_module "${MAIN_BUILD_DIR}/lib")"
  [[ -n "${module}" ]] || die "main-tree module not found under ${MAIN_BUILD_DIR}/lib"
  ok "module ${module}"
}

test_main() {
  step "Test"
  local module
  module="$(find_module "${MAIN_BUILD_DIR}/lib")"
  if TSM_MLIR_LIB="${module}" \
    python3 -m pytest "${ROOT}/testing/python/tsingmicro/test_dialect_t0.py" -q; then
    ok "Python T0 tests"
  else
    fail "Python T0 tests"
    exit 1
  fi
}

editable_install() {
  step "Editable pip install"
  local main_args="${EXTRA_CMAKE_ARGS-${DEFAULT_MAIN_CMAKE_ARGS}}"
  local label="${TILELANG_BACKEND_LABEL:-tx81}"
  info "label  ${label}"
  info "backends: ${main_args:-project defaults}"
  run env TILELANG_BACKEND_LABEL="${label}" \
    CMAKE_ARGS="-DTSM_USE_MLIR=ON -DMLIR_DIR=${MLIR_DIR} -DLLVM_DIR=${LLVM_DIR} -Dpybind11_DIR=${PYBIND11_DIR} -DTX8_DEPS_ROOT=${TX8_DEPS_ROOT} -DLLVM_SYSPATH=${LLVM_SYSPATH} ${main_args}" \
    python3 -m pip install -e "${ROOT}" --no-build-isolation
}

test_installed() {
  step "Test"
  local module
  module="$(find_module "${ROOT}/build/lib")"
  if TSM_MLIR_LIB="${module}" \
    python3 -m pytest "${ROOT}/testing/python/tsingmicro/test_dialect_t0.py" -q; then
    ok "Python T0 tests"
  else
    fail "Python T0 tests"
    exit 1
  fi
}

build_wheel() {
  step "Build wheel"
  local whl_dir="${WHL_DIR:-${ROOT}/dist}"
  local label="${TILELANG_BACKEND_LABEL:-tx81}"
  local main_args="${EXTRA_CMAKE_ARGS-${DEFAULT_MAIN_CMAKE_ARGS}}"
  mkdir -p "${whl_dir}"
  info "output ${whl_dir}"
  info "label  ${label}"
  info "backends: ${main_args:-project defaults}"
  run env TILELANG_BACKEND_LABEL="${label}" \
    CMAKE_BUILD_PARALLEL_LEVEL="${JOBS}" \
    CMAKE_ARGS="-DTSM_USE_MLIR=ON -DMLIR_DIR=${MLIR_DIR} -DLLVM_DIR=${LLVM_DIR} -Dpybind11_DIR=${PYBIND11_DIR} -DTX8_DEPS_ROOT=${TX8_DEPS_ROOT} -DLLVM_SYSPATH=${LLVM_SYSPATH} ${main_args}" \
    python3 -m pip wheel "${ROOT}" --no-build-isolation --no-deps -w "${whl_dir}"

  local whl
  whl="$(find "${whl_dir}" -maxdepth 1 -name 'tilelang-*.whl' -printf '%T@ %p\n' 2>/dev/null \
    | sort -nr | sed -n '1s/^[^ ]* //p')"
  [[ -n "${whl}" ]] || die "wheel not found under ${whl_dir}"

  local listing
  listing="$(python3 -m zipfile -l "${whl}")"
  grep -q 'tilelang/lib/tilelang_tsm_exchange' <<< "${listing}" || \
    die "wheel is missing tilelang/lib/tilelang_tsm_exchange"
  grep -q 'tilelang/lib/libtilelang.so' <<< "${listing}" || \
    die "wheel is missing tilelang/lib/libtilelang.so"
  if grep -q 'tilelang/src/tsingmicro/' <<< "${listing}"; then
    die "wheel still contains tilelang/src/tsingmicro"
  fi

  ok "MLIR sources excluded from wheel"
  ok "wheel   ${whl}"
  ok "size    $(ls -lh "${whl}" | awk '{print $5}')"
  ok "contains tilelang/lib/tilelang_tsm_exchange"
  WHEEL_PATH="${whl}"
}

verify_wheel() {
  step "Verify wheel"
  local whl="${WHEEL_PATH:-$(find "${WHL_DIR:-${ROOT}/dist}" -maxdepth 1 -name 'tilelang-*.whl' -printf '%T@ %p\n' 2>/dev/null | sort -nr | sed -n '1s/^[^ ]* //p')}"
  [[ -n "${whl}" ]] || die "no wheel to verify"
  local target="${WHL_TEST_DIR:-/tmp/tilelang_wheel_test}"
  rm -rf "${target}"
  run python3 -m pip install "${whl}" --no-deps --target "${target}"

  if env -u PYTHONPATH python3 - "${target}" <<'PY'
import sys

target = sys.argv[1]
# The checkout may be installed editable; remove its finder and paths so this
# process imports the wheel under target instead.
sys.meta_path = [
    finder for finder in sys.meta_path
    if type(finder).__name__ != "ScikitBuildRedirectingFinder"
]
sys.path = [path for path in sys.path if "tilelang-mlir-tsm" not in path]
sys.path.insert(0, target)

import tilelang
import tilelang_tsm_exchange
from tilelang.tsingmicro.emit import TileBuilder

assert target in tilelang.__file__, tilelang.__file__
assert target in tilelang_tsm_exchange.__file__, tilelang_tsm_exchange.__file__

builder = TileBuilder()
builder.sync()
assert "xta.sync" in builder.verify_and_print()
print("wheel import + verify OK")
PY
  then
    ok "installed wheel imports tilelang.tsingmicro.emit"
  else
    fail "installed wheel import failed"
    exit 1
  fi
}

install_main() {
  step "Install"
  local prefix="${INSTALL_PREFIX:-${ROOT}/install}"
  run cmake --install "${MAIN_BUILD_DIR}" --prefix "${prefix}"
  ok "prefix ${prefix}"
}

build_tsm_opt() {
  step "Build tsm-opt"
  run cmake -G Ninja -S "${ROOT}/tilelang/tsingmicro" -B "${TX81_BUILD_DIR}" \
    -DMLIR_DIR="${MLIR_DIR}" \
    -DLLVM_DIR="${LLVM_DIR}" \
    -DTX8_DEPS_ROOT="${TX8_DEPS_ROOT}" \
    -DLLVM_SYSPATH="${LLVM_SYSPATH}" \
    -DCMAKE_BUILD_TYPE=Release
  run cmake --build "${TX81_BUILD_DIR}" -j "${JOBS}" --target tsm-opt vr
  ok "tsm-opt ${TX81_BUILD_DIR}/bin/tsm-opt"
  ok "libvr.a ${TX81_BUILD_DIR}/crt/lib/libvr.a"
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

PYBIND11_DIR="$(resolve_pybind11_dir)"

clean_caches() {
  step "Clean build caches"
  local dir size removed=0
  local dirs=(
    "${MAIN_BUILD_DIR}"
    "${TX81_BUILD_DIR}"
    "${ROOT}/build-tsm-mlir"
    # Cache left behind by the removed on-demand CRT builder.
    "${XDG_CACHE_HOME:-${HOME}/.cache}/tilelang/tx81-crt"
  )
  for dir in "${dirs[@]}"; do
    if [[ -e "${dir}" ]]; then
      size="$(du -sh "${dir}" 2>/dev/null | awk '{print $1}')"
      info "removing ${dir} (${size:-unknown})"
      rm -rf "${dir}"
      removed=$((removed + 1))
    else
      info "not present ${dir}"
    fi
  done
  ok "removed ${removed} director$([[ "${removed}" == 1 ]] && echo y || echo ies)"

  # Python bytecode and pytest caches are stale after a rebuild that changes
  # the extension modules or the Python sources; clear them under the tree.
  local -a py_caches=()
  mapfile -d '' -t py_caches < <(
    find "${ROOT}" \( -name .git -o -name node_modules \) -prune -o \
      -type d \( -name __pycache__ -o -name .pytest_cache \) -prune -print0 2>/dev/null
  )
  local py_removed=0
  for dir in "${py_caches[@]}"; do
    rm -rf "${dir}"
    py_removed=$((py_removed + 1))
  done
  ok "removed ${py_removed} Python cache director$([[ "${py_removed}" == 1 ]] && echo y || echo ies)"
  if command -v ccache >/dev/null 2>&1; then
    info "ccache kept: $(ccache -s | awk '/Cache size/{print $4 " GB"}') (clear with ccache -C)"
  fi
}

banner
if [[ "$MODE" == "clean" ]]; then
  clean_caches
  printf '\n%s✔ Clean complete in %ds%s\n' "$C_GREEN" "$((SECONDS - BUILD_START))" "$C_RESET"
  exit 0
fi
if [[ "$DO_CHECK_ONLY" == 1 ]]; then
  check_toolchain
  printf '\n%s✔ Toolchain check complete%s\n' "$C_GREEN" "$C_RESET"
  exit 0
fi

case "$MODE" in
  whl)
    check_toolchain
    build_wheel
    if [[ "$DO_TEST" == 1 ]]; then verify_wheel; fi
    ;;
  full)
    check_toolchain
    configure_main
    build_main
    build_tsm_opt
    if [[ "$DO_EDITABLE" == 1 ]]; then editable_install; fi
    if [[ "$DO_INSTALL" == 1 ]]; then install_main; fi
    if [[ "$DO_TEST" == 1 ]]; then
      if [[ "$DO_EDITABLE" == 1 ]]; then test_installed; else test_main; fi
    fi
    ;;
  *)
    die "unknown mode: ${MODE}"
    ;;
esac

printf '\n%s✔ Build complete in %ds%s\n' "$C_GREEN" "$((SECONDS - BUILD_START))" "$C_RESET"
