"""Pytest plugin: register the ``tsm`` target before any op is constructed.

Load with ``pytest -p tileops_tsm.pytest_plugin``.  Importing the module registers the
target, which TileOPs' root ``conftest.py`` requires when ``--tileops-target tsm`` is
resolved in ``pytest_configure``.  A refusal raised by a builder is reported as an
"unvalidated" skip by default, so a broad suite can run without counting unsupported
combinations as failures; ``--tsm-strict-refusals`` turns them into failures.
"""

from __future__ import annotations

import contextlib
import os

import pytest

from ._compat import ensure_tileops

ensure_tileops()

from .errors import TsmUnsupported  # noqa: E402
from .registry import ensure_registered  # noqa: E402

ensure_registered()

_OPTION = "--tsm-strict-refusals"


def pytest_addoption(parser: pytest.Parser) -> None:
    with contextlib.suppress(ValueError):  # another plugin already added the option
        parser.addoption(
            _OPTION,
            action="store_true",
            default=False,
            help="Report a TX81 builder refusal as a failure instead of an unvalidated skip.",
        )


def pytest_configure(config: pytest.Config) -> None:
    # TileOPs' own conftest decides the default target; this only makes sure the target
    # exists when that decision is made.
    ensure_registered()


def _strict(config: pytest.Config) -> bool:
    if os.environ.get("TSM_STRICT_REFUSALS") == "1":
        return True
    return bool(config.getoption(_OPTION, False))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    outcome = yield
    report = outcome.get_result()
    if call.excinfo is None or not isinstance(call.excinfo.value, TsmUnsupported):
        return
    if _strict(item.config):
        return
    report.outcome = "skipped"
    report.wasxfail = None
    report.longrepr = f"tsm refused: {call.excinfo.value}"


@pytest.fixture
def tsm_device() -> int:
    """The current TX81 device index, skipping when no device is usable."""
    from .device import import_device

    txda = import_device()
    if not txda.is_available() or txda.device_count() == 0:
        pytest.skip("no TX81 device; set TXDA_VISIBLE_DEVICES to an allocated device")
    return int(txda.current_device())
