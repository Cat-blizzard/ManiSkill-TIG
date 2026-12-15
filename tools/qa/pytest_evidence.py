"""Retain per-node outcomes, including skips and errors during pytest collection."""

import json
import os
import sys
from pathlib import Path
from warnings import WarningMessage

import pytest

from tools.qa.packages import package_evidence

results: dict[str, dict[str, str]] = {}
warnings: list[dict[str, str]] = []
deselected: list[str] = []
selected: list[str] = []


def pytest_unconfigure() -> None:
    """Do not leak nodes into a subsequent pytest.main call in the same process."""
    selected.clear()
    deselected.clear()
    results.clear()
    warnings.clear()


def pytest_collection_finish(session: pytest.Session) -> None:
    """Save exact selected IDs to detect missing tests between runs."""
    selected.extend(item.nodeid for item in session.items)


def pytest_deselected(items: list[pytest.Item]) -> None:
    """Include marker and Menagerie exclusions."""
    deselected.extend(item.nodeid for item in items)


def pytest_collectreport(report: pytest.CollectReport) -> None:
    """A skipped module may never produce a test case."""
    if not report.passed:
        results[report.nodeid] = {
            "status": "skip" if report.skipped else "error",
            "phase": "collection",
            "reason": str(report.longrepr),
        }


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Keep setup and teardown failures, strict XPASS and expected failures separate."""
    expected = getattr(report, "wasxfail", None)
    if report.passed and report.when != "call":
        return
    if report.failed and str(report.longrepr).startswith("[XPASS(strict)]"):
        status = "xpass"
    elif report.failed:
        status = "fail" if report.when == "call" else "error"
    elif expected is not None:
        status = "xfail" if report.skipped else "xpass"
    else:
        status = "skip" if report.skipped else "pass"
    results[report.nodeid] = {
        "status": status,
        "phase": report.when,
        "reason": expected or (str(report.longrepr) if not report.passed else ""),
    }


def pytest_warning_recorded(
    warning_message: WarningMessage, when: str, nodeid: str
) -> None:
    """Preserve warnings even when pytest groups multiple occurrences."""
    warnings.append(
        {
            "node": nodeid,
            "phase": when,
            "category": (warning_message.category or Warning).__name__,
            "message": str(warning_message.message),
        }
    )


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(exitstatus: int | pytest.ExitCode) -> None:
    """Write a receipt even on collection failure or zero selection."""
    data = {
        "python": sys.version,
        **package_evidence(),
        "exit": int(exitstatus),
        "selected": selected,
        "deselected": deselected,
        "nodes": results,
        "warnings": warnings,
    }
    Path(os.environ["MS4_QA_RECEIPT"]).write_text(json.dumps(data, indent=2) + "\n")
