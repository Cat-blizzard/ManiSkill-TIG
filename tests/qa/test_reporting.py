"""Exercise real pytest collection faults and regression report classifications."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools.qa.exports import ROOT
from tools.qa.reporting import Comparable, PytestReceipt, compare, receipt


def test_receipt_includes_module_skips_and_teardown_errors(tmp_path: Path) -> None:
    """Make an installed but incomplete suite visible even with a passing test."""
    (tmp_path / "test_skip.py").write_text(
        "import pytest\npytest.skip('optional package',allow_module_level=True)\n"
    )
    (tmp_path / "test_cases.py").write_text(
        "import pytest, warnings\n"
        "def test_ok(): warnings.warn('visible')\n"
        "@pytest.mark.xfail(strict=True,raises=ValueError)\n"
        "def test_known(): raise ValueError\n"
        "@pytest.fixture\ndef broken():\n    yield\n    raise RuntimeError\n"
        "def test_error(broken): pass\n"
        "@pytest.mark.xfail\ndef test_surprise(): pass\n"
    )
    path = tmp_path / "receipt.json"
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        MS4_QA_RECEIPT=str(path),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_ADDOPTS="",
    )
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "tools.qa.pytest_evidence"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 1, run.stderr
    result = receipt(json.loads(path.read_text()))
    assert not result["passed"]
    assert result["warnings"] == 1
    assert result["counts"] == {
        "pass": 1,
        "xfail": 1,
        "skip": 1,
        "error": 1,
        "xpass": 1,
    }


@pytest.mark.parametrize(
    "nodes",
    [{}, {"a": "pass", "b": "skip"}, {"a": "pass"}, {"a": "xfail", "b": "xfail"}],
)
def test_incomplete_receipt(nodes: dict[str, str]) -> None:
    """Zero exit status must not erase skips or missing cases."""
    result = receipt(
        PytestReceipt(
            selected=["a", "b"],
            nodes={k: {"status": v} for k, v in nodes.items()},
            warnings=[],
            deselected=[],
            exit=0,
        )
    )
    assert not result["passed"]


def test_missing_is_not_fixed() -> None:
    """Compare matched workloads and distinguish disappeared checks from repairs."""

    def evidence(
        nodes: dict[str, str], rate: float, shared: bool = False
    ) -> Comparable:
        """Supply a compact synthetic run with a failed stage."""
        return {
            "schema": 1,
            "profile": "fast",
            "status": "attention",
            "stages": {
                "x": {
                    "status": "fail",
                    "severity": "high",
                    "seconds": 1,
                    "command": "pytest",
                    "log": "x.log",
                    "nodes": nodes,
                }
            },
            "samples": {
                "cuda": {"metrics": {"rate": rate}, "workload": {"shared_gpu": shared}}
            },
        }

    old = evidence({"a": "fail", "b": "fail", "c": "fail", "d": "pass"}, 10)
    new = evidence({"a": "pass", "c": "fail", "d": "fail"}, 8)
    result = compare(old, new)
    assert result == {
        "fixed": ["x/a"],
        "missing": ["x/b"],
        "new": ["x/d"],
        "persistent": ["x", "x/c"],
        "performance": {"cuda": {"rate": -2}},
        "warning_delta": {},
    }
    assert isinstance(compare(old, evidence({}, 8, True))["performance"]["cuda"], str)
    with pytest.raises(ValueError):
        compare(old, {**new, "profile": "full"})


def test_only_reviewed_xfail_is_allowed() -> None:
    """An arbitrary expected failure cannot make a new defect look green."""
    from tools.qa.reporting import EXPECTED_XFAIL

    for node in (EXPECTED_XFAIL, "new-failure"):
        result = receipt(
            PytestReceipt(
                selected=["ok", node],
                nodes={"ok": {"status": "pass"}, node: {"status": "xfail"}},
                deselected=[],
                exit=0,
                warnings=[],
            )
        )
        assert result["passed"] == (node == EXPECTED_XFAIL)
