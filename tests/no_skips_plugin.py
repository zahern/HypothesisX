"""pytest plugin that turns every skip into a failure.

Used by the pinned Larch CI job. That job installs a working Larch, so a
skip there means the tests checked nothing (for example, sharrow cannot
fit and ``_larch_works`` returns False). A green job must run every test,
so this plugin fails the run and lists what was skipped.
"""
from __future__ import annotations

import pytest

_skipped: list[str] = []


def pytest_collectreport(report):
    """Catch module-level skips such as ``importorskip``."""
    if report.skipped:
        _skipped.append(report.nodeid)


def pytest_runtest_logreport(report):
    """Catch per-test skips."""
    if report.skipped:
        _skipped.append(report.nodeid)


def pytest_sessionfinish(session, exitstatus):
    if not _skipped:
        return
    lines = ["this job does not allow skipped tests:"] + [
        f"  skipped: {nodeid}" for nodeid in _skipped
    ]
    message = "\n".join(lines)
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(message, red=True)
    else:
        print(message)
    session.exitstatus = pytest.ExitCode.TESTS_FAILED
