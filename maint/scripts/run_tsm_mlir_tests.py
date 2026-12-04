#!/usr/bin/env python3
"""One-click TSM MLIR test runner with a per-suite summary.

The script discovers test files at run time, so new ``test_*.py`` files under a
suite root are included automatically. It runs pytest with JUnit XML output,
aggregates pass/fail/error/skip counts, prints a table, and exits non-zero when
a project failure is present.

When CUDA is unavailable, CUDA and CuTeDSL test cases are filtered out
automatically. ``--include-cuda`` runs them anyway. Failures caused only by
other missing hardware or runtime packages are reported as ``ENV`` and do not
fail the run.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTING = ROOT / "testing"

# Project-relevant roots. New test files under these roots are picked up
# automatically; add a new root here only when a new project area appears.
PROJECT_ROOTS = (
    TESTING / "tileops_tsm",
    TESTING / "python" / "tsingmicro",
    TESTING / "python" / "backend",
    TESTING / "python" / "target",
    TESTING / "tsingmicro",
)

TX81_SUITES = (
    TESTING / "tileops_tsm",
    TESTING / "python" / "tsingmicro",
    TESTING / "tsingmicro",
)


def is_tx81_suite(root: Path) -> bool:
    """Return true when *root* holds TX81 device tests that need TXDA selection."""

    return any(root == suite or suite in root.parents for suite in TX81_SUITES)


def tilelang_package_path() -> str:
    """Return the tilelang package the test subprocesses resolve, with its kind.

    The tests run with ``PYTHONPATH`` pointing at the checkout and ``cwd`` at the
    repository root, so this is normally the in-tree package. The probe only
    locates the package; it does not import it or load native libraries.
    """

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    probe = (
        "import importlib.util, pathlib;"
        "spec = importlib.util.find_spec('tilelang');"
        "print(pathlib.Path(spec.origin).parent if spec and spec.origin else '')"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    path = completed.stdout.strip()
    if not path:
        return "not found"
    package = Path(path)
    origin = "in-tree" if ROOT in package.parents or package == ROOT / "tilelang" else "installed"
    return f"{package} ({origin})"


HOST_MARKERS = "not gpu and not cuda and not rocm and not metal and not multi_gpu and not perf"

# CUDA and CuTeDSL cases are filtered by name when CUDA is unavailable. Add a
# new name fragment here when a CUDA-dependent case does not mention CUDA.
CUDA_FILTER = "not cuda and not cutedsl and not create_backend_context_binds_compile_state"

COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
STATUS_COLORS = {
    "PASS": "1;32",
    "FAIL": "1;31",
    "SKIP": "1;33",
    "ENV": "1;33",
}

ENV_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"CUDA target has no arch",
        r"no GPU is available",
        r"CUDA is not available",
        r"Target cutedsl is not supported",
        r"Cannot find libraries",
        r"\b(cuda|rocm|npu|ascend|gpu|txda)\b.*"
        r"(not available|unavailable|not found|no .*available|not supported)",
        r"no .*device .*available",
    )
]


def paint(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if COLOR else text


def probe_txda_device(device: int) -> bool:
    """Probe one physical TXDA device in a fresh process."""
    env = os.environ.copy()
    env["TXDA_VISIBLE_DEVICES"] = str(device)
    code = (
        "import torch, torch_txda; torch.txda.set_device(0); t = torch.zeros(1, device='txda'); torch.txda.synchronize(); print(t.item())"
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return False
    return completed.returncode == 0


def select_txda_device(candidates: list[int]) -> int | None:
    for candidate in candidates:
        if probe_txda_device(candidate):
            return candidate
    return None


def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def env_setup_exports() -> dict[str, str]:
    """Return the toolchain variables exported by ``tsm_env_setup.sh``."""

    script = ROOT / "tsm_env_setup.sh"
    if not script.is_file():
        return {}
    completed = subprocess.run(
        ["bash", "-c", f'source "{script}" && env -0'],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return {}
    exports = {}
    for entry in completed.stdout.split("\0"):
        key, separator, value = entry.partition("=")
        if separator and key in ("LLVM_SYSPATH", "TX8_DEPS_ROOT", "LLVM_BINARY_DIR", "PYTHONPATH"):
            exports[key] = value
    return exports


def tsm_opt_path() -> Path:
    explicit = os.environ.get("TSM_OPT")
    if explicit:
        return Path(explicit)
    for candidate in (
        ROOT / "build-tsm-opt" / "bin" / "tsm-opt",
        ROOT / "tilelang" / "tsingmicro" / "build" / "bin" / "tsm-opt",
    ):
        if candidate.is_file():
            return candidate
    return ROOT / "build-tsm-opt" / "bin" / "tsm-opt"


@dataclass
class SuiteResult:
    name: str
    tests: int = 0
    failures: int = 0
    errors: int = 0
    skipped: int = 0
    time: float = 0.0
    status: str = "PASS"
    failed_names: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    cases: list[tuple[str, str]] = field(default_factory=list)
    note: str = ""

    @property
    def passed(self) -> int:
        return max(self.tests - self.failures - self.errors - self.skipped, 0)


def has_tests(path: Path) -> bool:
    return any(path.rglob("test_*.py"))


def dedupe_roots(roots: list[Path]) -> list[Path]:
    """Drop a root when an ancestor root already covers it."""
    ordered = sorted(dict.fromkeys(roots), key=lambda path: len(path.parts))
    result: list[Path] = []
    for root in ordered:
        if any(root == parent or parent in root.parents for parent in result):
            continue
        result.append(root)
    return result


def discover_roots(scope: str) -> list[Path]:
    if scope == "project":
        return dedupe_roots([path for path in PROJECT_ROOTS if path.is_dir() and has_tests(path)])

    roots = [path for path in sorted(TESTING.iterdir()) if path.is_dir() and has_tests(path)]
    # Only add testing/ itself when it has direct test files; otherwise pytest
    # on testing/ would duplicate the sibling suites below.
    if any(TESTING.glob("test_*.py")):
        roots.insert(0, TESTING)
    return dedupe_roots(roots)


def suite_name(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_junit(
    path: Path,
) -> tuple[
    int,
    int,
    int,
    int,
    float,
    list[str],
    list[str],
    list[tuple[str, str]],
]:
    if not path.is_file():
        return 0, 0, 0, 0, 0.0, [], [], []

    tests = failures = errors = skipped = 0
    elapsed = 0.0
    failed: list[str] = []
    reasons: list[str] = []
    cases: list[tuple[str, str]] = []
    root = ET.parse(path).getroot()
    for suite in root.iter("testsuite"):
        tests += int(suite.get("tests", 0))
        failures += int(suite.get("failures", 0))
        errors += int(suite.get("errors", 0))
        skipped += int(suite.get("skipped", 0))
        elapsed += float(suite.get("time", 0.0))

    for case in root.iter("testcase"):
        classname = case.get("classname", "")
        name = case.get("name", "")
        display = f"{classname}::{name}" if classname else name
        failure = case.find("failure")
        error = case.find("error")
        skipped_node = case.find("skipped")
        if failure is not None or error is not None:
            status = "FAIL"
            node = failure if failure is not None else error
            failed.append(display)
            reasons.append(((node.get("message") or "") + "\n" + (node.text or "")).strip())
        elif skipped_node is not None:
            status = "SKIP"
        else:
            status = "PASS"
        cases.append((status, display))
    return tests, failures, errors, skipped, elapsed, failed, reasons, cases


def is_env_failure(reasons: list[str]) -> bool:
    if not reasons:
        return False
    return all(any(pattern.search(reason) for pattern in ENV_PATTERNS) for reason in reasons)


PROGRESS_PERCENT = re.compile(r"\[(\s*\d+)%\]")
PROGRESS_CASE = re.compile(r"^(\S+::\S+)\s+(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)")


def parse_case_lines(lines: list[str]) -> list[tuple[str, str]]:
    """Recover the completed cases from streamed ``-v`` output.

    pytest writes its JUnit XML only when the session ends, so a suite killed
    by ``--timeout`` has no XML. The streamed case lines still tell us what ran.
    """

    statuses = {"PASSED": "PASS", "FAILED": "FAIL", "ERROR": "FAIL", "SKIPPED": "SKIP", "XFAIL": "SKIP", "XPASS": "PASS"}
    cases: list[tuple[str, str]] = []
    for line in lines:
        match = PROGRESS_CASE.match(line.rstrip("\n"))
        if match:
            cases.append((statuses.get(match.group(2), "FAIL"), match.group(1)))
    return cases


def print_progress_line(line: str, suite: str, started: float, args: argparse.Namespace) -> None:
    """Print one pytest progress line for a long-running suite.

    pytest runs with ``-v``, so every completed case is one line ending in
    ``PASSED/FAILED/SKIPPED [ NN%]``. Print a compact line per case (and the
    raw line with ``--verbose``) so the suite is not a black box, and keep the
    lines that look like diagnostics.
    """

    if args.verbose:
        print(line, end="", flush=True)
        return
    stripped = line.rstrip("\n")
    percent = PROGRESS_PERCENT.search(stripped)
    marker = percent.group(1).strip() if percent else "?"
    elapsed = time.monotonic() - started
    case = PROGRESS_CASE.match(stripped)
    if case:
        status = case.group(2)
        name = case.group(1).split("::")[-1]
        print(f"  [{marker:>3}%] {elapsed:7.1f}s {paint(status.ljust(7), STATUS_COLORS.get(status, ''))} {name}", flush=True)
    elif percent:
        print(f"  [{marker:>3}%] {elapsed:7.1f}s", flush=True)
    elif re.match(r"^(E\s|FAILED |ERROR |Traceback)", stripped):
        print(f"  {stripped}", flush=True)


def run_suite(root: Path, args: argparse.Namespace, xml_dir: Path) -> SuiteResult:
    result = SuiteResult(name=suite_name(root))
    xml_path = xml_dir / (result.name.replace("/", "_") + ".xml")
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    if xml_path.exists():
        xml_path.unlink()

    cmd = [sys.executable, "-m", "pytest", str(root), "-v", "--junitxml", str(xml_path)]
    if args.device:
        markers = "" if args.perf else "not perf"
    else:
        markers = HOST_MARKERS if not args.perf else HOST_MARKERS.replace(" and not perf", "")
    if markers:
        cmd.extend(["-m", markers])
    if args.filter_cuda:
        cmd.extend(["-k", CUDA_FILTER])
    if args.pytest_args:
        cmd.extend(shlex.split(args.pytest_args))
    if args.jobs > 1 and XDIST_AVAILABLE:
        cmd.extend(["-n", str(args.jobs)])

    env = os.environ.copy()
    for key, value in env_setup_exports().items():
        env[key] = value
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    module = next(iter(sorted((ROOT / "build" / "lib").glob("tilelang_tsm_exchange*.so"))), None)
    if module is not None:
        env["TSM_MLIR_LIB"] = str(module)
    tsm_opt = tsm_opt_path()
    if tsm_opt.is_file():
        env.setdefault("TSM_OPT", str(tsm_opt))
    if is_tx81_suite(root) and args.txda_visible:
        env["TXDA_VISIBLE_DEVICES"] = str(args.txda_visible)
    if root == TESTING / "tileops_tsm":
        # The TileOPs-backed suite needs its checkout; tests skip without it.
        checkout = ROOT.parent / "TileOPs"
        if checkout.is_dir():
            env.setdefault("TILEOPS_ROOT", str(checkout))

    print(f"\n{paint('==> ' + result.name, '1;34')}", flush=True)
    started = time.monotonic()
    # Stream pytest's progress so a long suite is visible while it runs. A
    # captured pipe would show nothing until the suite ended, and a timeout
    # would hide the case that was running.
    lines: list[str] = []
    timed_out = False
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line)
            print_progress_line(line, result.name, started, args)
        proc.wait(timeout=max(1.0, args.timeout - (time.monotonic() - started)))
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        proc.wait()
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
    completed = subprocess.CompletedProcess(cmd, proc.returncode, "", "")
    if timed_out:
        result.status = "FAIL"
        result.note = f"timeout after {args.timeout}s"
        result.time = time.monotonic() - started
        # The junit file is incomplete, but anything already written is useful.
        (
            result.tests,
            result.failures,
            result.errors,
            result.skipped,
            _,
            result.failed_names,
            result.reasons,
            result.cases,
        ) = parse_junit(xml_path)
        print(f"  {paint('TIMEOUT', '1;31')} after {args.timeout}s ({len(result.cases)} cases recorded; raise --timeout for a slow suite)")
        if not result.cases:
            result.cases = parse_case_lines(lines)
            result.tests = len(result.cases)
            result.failures = sum(1 for status, _ in result.cases if status == "FAIL")
            if not result.cases:
                tail = "".join(lines).strip().splitlines()[-5:]
                for line in tail:
                    print(f"  | {line}")
        if args.show_cases:
            print_cases(result)
        return result

    result.time = time.monotonic() - started
    (
        result.tests,
        result.failures,
        result.errors,
        result.skipped,
        _,
        result.failed_names,
        result.reasons,
        result.cases,
    ) = parse_junit(xml_path)

    output = "".join(lines)
    env_only = is_env_failure(result.reasons)
    if not result.reasons and output:
        env_only = is_env_failure([output])

    if result.tests == 0 and completed.returncode == 5:
        result.status = "SKIP"
        result.note = "no tests collected"
    elif result.failures or result.errors or completed.returncode != 0:
        if env_only:
            result.status = "ENV"
            result.note = "missing hardware/runtime"
        else:
            result.status = "FAIL"
            if not result.tests:
                result.note = f"pytest exit {completed.returncode}"
    else:
        result.status = "PASS"

    if completed.returncode != 0 and not args.verbose and result.status == "FAIL":
        tail = "\n".join(output.strip().splitlines()[-15:])
        if tail:
            print(tail)
    if args.show_cases:
        print_cases(result)
    return result


def print_cases(result: SuiteResult) -> None:
    if not result.cases:
        return
    print(f"  cases ({len(result.cases)}):")
    for status, name in result.cases:
        shown = "ENV" if result.status == "ENV" and status == "FAIL" else status
        print(f"    {paint(shown.ljust(4), STATUS_COLORS.get(shown, ''))} {name}")


SLACK_SHAPES = (
    ("gemm_2048_tile_256x512x512", 2048, 2048, 2048, 256, 512, 512),
    ("gemm_1024_tile_256x256x512", 1024, 1024, 1024, 256, 256, 512),
    ("gemm_512_tile_128x128x128", 512, 512, 512, 128, 128, 128),
)


def run_spm_slack_gate() -> SuiteResult | None:
    """Check that the representative kernels have no placement slack.

    The read-only `--tx81-spm-slack` pass reports how much of the SPM high
    water is a hole inside the peak barrier-delimited region. A non-zero value
    means a lowering or allocator change started reserving SPM that no op can
    use (a dead allocation or an unreachable scratch range), which is exactly
    the regression the SPM lifetime work guards against.
    """

    tool = tsm_opt_path()
    if not tool.is_file():
        return None
    result = SuiteResult(name="spm-slack-gate")
    started = time.monotonic()
    cases: list[tuple[str, int]] = []
    try:
        sys.path.insert(0, str(ROOT))
        from spm_slack_kernels import build_kernel
        from tilelang.tsingmicro.emit.emitter import emit_prim_func

        failures = []
        for name, m, n, k, bm, bn, bk in SLACK_SHAPES:
            kernel = build_kernel(m, n, k, bm, bn, bk)
            source = ROOT / "build" / "test-results" / f"{name}.mlir"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text(emit_prim_func(kernel))
            completed = subprocess.run(
                [str(tool), str(source), "--xta-spm-allocate", "--xta-to-tx81", "--tx81-insert-barrier", "--tx81-spm-slack"],
                capture_output=True,
                text=True,
            )
            line = next((value for value in completed.stderr.splitlines() if "slack: upper=" in value), "")
            if completed.returncode != 0 or not line:
                failures.append((name, completed.stderr.strip().splitlines()[-1:] or ["no slack report"]))
                continue
            upper = int(line.split("upper=")[1].split()[0])
            cases.append((name, upper))
            if upper > 0:
                failures.append((name, [f"slack={upper} B"]))
        result.cases = [(("PASS" if upper == 0 else "FAIL"), f"{name} slack={upper}") for name, upper in cases]
        result.tests = len(result.cases)
        result.failures = sum(1 for status, _ in result.cases if status == "FAIL")
        result.failed_names = [name for name, _ in failures]
        result.status = "PASS" if result.failures == 0 else "FAIL"
        result.time = time.monotonic() - started
        for name, reason in failures:
            print(f"  {paint('FAIL', '1;31')} {name}: {'; '.join(reason)}")
        return result
    except Exception as err:  # the gate must not hide a broken emitter
        result.status = "FAIL"
        result.time = time.monotonic() - started
        result.note = f"slack gate error: {err}"
        print(f"  {paint('FAIL', '1;31')} slack gate error: {err}")
        return result


def run_cpp_smoke() -> SuiteResult | None:
    candidates = [
        ROOT / "build" / "tsingmicro" / "test" / "xta-dialect-test",
    ]
    binary = next((path for path in candidates if path.is_file()), None)
    if binary is None:
        return None

    result = SuiteResult(name="cpp-dialect")
    started = time.monotonic()
    completed = subprocess.run([str(binary)], capture_output=True, text=True)
    result.time = time.monotonic() - started
    result.tests = 1
    if completed.returncode == 0:
        result.status = "PASS"
        result.cases = [("PASS", "xta-dialect-test")]
    else:
        result.status = "FAIL"
        result.failures = 1
        result.failed_names = ["xta-dialect-test"]
        result.cases = [("FAIL", "xta-dialect-test")]
    return result


def print_table(results: list[SuiteResult], verbose: bool) -> None:
    headers = ("Suite", "Tests", "Pass", "Fail", "Err", "Skip", "Time", "Status")
    rows = []
    for item in results:
        rows.append(
            (
                item.name,
                str(item.tests),
                str(item.passed),
                str(item.failures),
                str(item.errors),
                str(item.skipped),
                f"{item.time:.1f}s",
                item.status,
            )
        )

    widths = [len(header) for header in headers]
    for row in rows:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))

    def line(char: str = "-") -> str:
        return "+".join(char * (width + 2) for width in widths)

    def format_row(row: tuple[str, ...], header: bool = False) -> str:
        cells = []
        for index, value in enumerate(row):
            padded = value.ljust(widths[index])
            if not header and index == len(row) - 1:
                padded = paint(padded, STATUS_COLORS.get(value, ""))
            cells.append(" " + padded + " ")
        return "|".join(cells)

    print("\n" + line("-"))
    print(format_row(headers, header=True))
    print(line("="))
    for row in rows:
        print(format_row(row))
    print(line("-"))

    total = SuiteResult(name="TOTAL")
    for item in results:
        total.tests += item.tests
        total.failures += item.failures
        total.errors += item.errors
        total.skipped += item.skipped
        total.time += item.time
    if any(item.status == "FAIL" for item in results):
        total.status = "FAIL"
    elif any(item.status == "ENV" for item in results):
        total.status = "ENV"
    else:
        total.status = "PASS"
    print(
        format_row(
            (
                "TOTAL",
                str(total.tests),
                str(total.passed),
                str(total.failures),
                str(total.errors),
                str(total.skipped),
                f"{total.time:.1f}s",
                total.status,
            )
        )
    )
    print(line("-") + "\n")

    env_suites = [item for item in results if item.status == "ENV"]
    if env_suites:
        print("Environment-limited suites (not counted as project failures):")
        for item in env_suites:
            print(f"  - {item.name}: {item.note}")
            for name in item.failed_names[:5]:
                print(f"      {name}")
            if len(item.failed_names) > 5:
                print(f"      ... and {len(item.failed_names) - 5} more")
        print()

    if not verbose:
        failures = [name for item in results if item.status == "FAIL" for name in item.failed_names]
        if failures:
            print("Failed tests:")
            for name in failures[:40]:
                print(f"  - {name}")
            if len(failures) > 40:
                print(f"  ... and {len(failures) - 40} more")
            print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Discover and run TSM MLIR tests, then print a summary.")
    parser.add_argument(
        "--scope",
        choices=("project", "all"),
        default="project",
        help="project roots (default) or every testing/ directory",
    )
    parser.add_argument("--device", action="store_true", help="Include device and GPU tests")
    parser.add_argument("--perf", action="store_true", help="Include perf-marked tests")
    parser.add_argument("--jobs", type=int, default=1, help="pytest-xdist workers when available")
    parser.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="Per-suite timeout in seconds (testing/python/tsingmicro needs ~2000s cold)",
    )
    parser.add_argument("--build", action="store_true", help="Build/install before testing")
    parser.add_argument(
        "--build-mode",
        choices=("full", "editable"),
        default="full",
        help="Build mode used with --build",
    )
    parser.add_argument(
        "--include-cuda",
        action="store_true",
        help="Run CUDA and CuTeDSL cases even when CUDA is unavailable",
    )
    parser.add_argument(
        "--suite",
        action="append",
        default=[],
        metavar="PATH",
        help="Run only suites whose path or name contains PATH; can repeat",
    )
    parser.add_argument(
        "--pytest-args",
        default="",
        help='Extra arguments appended to each pytest invocation, e.g. "-k test_name -v"',
    )
    parser.add_argument(
        "--txda-device",
        type=int,
        default=None,
        help="Pin the TX81 physical device; overrides TXDA_VISIBLE_DEVICES",
    )
    parser.add_argument(
        "--txda-devices",
        default="28,24,20,22,29",
        help="Comma-separated TX81 device candidates (default: 28,24,20,22,29)",
    )
    parser.add_argument("--verbose", action="store_true", help="Stream pytest output")
    parser.add_argument(
        "--cases",
        dest="cases",
        action="store_true",
        default=None,
        help="Print each test case name and status (default: on for --scope project)",
    )
    parser.add_argument(
        "--no-cases",
        dest="cases",
        action="store_false",
        help="Print only the per-suite summary",
    )
    parser.add_argument("--list", action="store_true", help="List discovered suites and exit")
    parser.add_argument(
        "--xml-dir",
        type=Path,
        default=ROOT / "build" / "test-results",
        help="JUnit XML output directory",
    )
    args = parser.parse_args()
    args.show_cases = args.scope == "project" if args.cases is None else args.cases
    args.filter_cuda = not args.include_cuda and not cuda_available()

    def header_line(label: str, value: str, hint: str | None = None) -> None:
        print(f"{paint(f'{label:<16}', '1;34')} : {value}")
        if hint:
            print(f"{' ' * 19}{hint}")

    header_line("tilelang package", tilelang_package_path())

    roots = discover_roots(args.scope)
    wants_tx81 = any(is_tx81_suite(root) for root in roots)
    args.txda_visible = None
    if wants_tx81:
        hint = None
        if args.txda_device is not None:
            args.txda_visible = str(args.txda_device)
            device_source = "pinned by --txda-device"
        elif os.environ.get("TXDA_VISIBLE_DEVICES"):
            args.txda_visible = os.environ["TXDA_VISIBLE_DEVICES"]
            device_source = "from TXDA_VISIBLE_DEVICES"
        else:
            candidates = [int(item) for item in args.txda_devices.split(",") if item.strip()]
            selected = select_txda_device(candidates)
            args.txda_visible = str(selected) if selected is not None else None
            tried = ",".join(str(candidate) for candidate in candidates)
            device_source = f"auto-selected from {tried}"
            hint = "you can switch to another device with: export TXDA_VISIBLE_DEVICES=xxx"
        if args.txda_visible is None:
            header_line("TX81 device", "none (no candidate responded; device tests will skip)")
        else:
            header_line("TX81 device", f"{args.txda_visible} ({device_source})", hint)

    if args.suite:
        selected = []
        for root in roots:
            relative = str(root.relative_to(ROOT))
            if any(selector == relative or selector == root.name or selector in relative for selector in args.suite):
                selected.append(root)
        roots = selected
    if not roots:
        print("No test files discovered or matched --suite.", file=sys.stderr)
        return 1

    if args.list:
        print("Discovered suites:")
        for root in roots:
            files = len(list(root.rglob("test_*.py")))
            print(f"  {suite_name(root)}  ({files} test files)")
        return 0

    if args.build:
        cmd = [str(ROOT / "build_tsm_mlir.sh"), "--jobs", str(args.jobs)]
        if args.build_mode == "editable":
            cmd.append("--editable")
        print("Building:", " ".join(cmd))
        completed = subprocess.run(cmd, cwd=ROOT)
        if completed.returncode != 0:
            print("Build failed; stopping before tests.", file=sys.stderr)
            return completed.returncode

    if wants_tx81 and not tsm_opt_path().is_file():
        print(
            "tsm-opt not found; run ./build_tsm_mlir.sh (full build) before the TX81 tests.",
            file=sys.stderr,
        )

    results: list[SuiteResult] = []
    slack = run_spm_slack_gate()
    if slack is not None:
        results.append(slack)
        if args.show_cases:
            print(f"\n{paint('==> ' + slack.name, '1;34')}")
            print_cases(slack)
    cpp = run_cpp_smoke()
    if cpp is not None:
        results.append(cpp)
        if args.show_cases:
            print(f"\n{paint('==> ' + cpp.name, '1;34')}")
            print_cases(cpp)
    for root in roots:
        results.append(run_suite(root, args, args.xml_dir))

    print_table(results, args.verbose)

    return 1 if any(item.status == "FAIL" for item in results) else 0


try:
    import xdist  # noqa: F401

    XDIST_AVAILABLE = True
except ImportError:
    XDIST_AVAILABLE = False


if __name__ == "__main__":
    raise SystemExit(main())
