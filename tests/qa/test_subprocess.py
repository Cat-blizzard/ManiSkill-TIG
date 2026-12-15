"""Verify the real pytest subprocess and stage classification on Linux."""

import json
import signal
import sys
from argparse import Namespace
from pathlib import Path

import pytest

from tools.qa.exports import ROOT
from tools.qa.reporting import PytestReceipt, receipt
from tools.qa.run import FAST, Suite


def _suite(tmp_path: Path) -> Suite:
    return Suite(Namespace(profile="fast", out=tmp_path / "out", locked_deps=False))


def test_aborted_pytest_is_a_failure_even_without_a_receipt(tmp_path: Path) -> None:
    """Only the disposable child aborts. No core dump is needed for this test."""
    test = tmp_path / "test_abort.py"
    test.write_text(
        "import os,resource\n"
        "def test_abort():\n"
        "    resource.setrlimit(resource.RLIMIT_CORE, (0,0))\n"
        "    os.abort()\n"
    )
    suite = _suite(tmp_path)
    suite.pytest("aborted", [str(test)])
    stage = json.loads((suite.out / "report.json").read_text())["stages"]["aborted"]
    assert stage.get("exit") == -signal.SIGABRT
    assert stage["status"] == "fail" and stage["signal"] == signal.SIGABRT
    assert "SIGABRT" in stage.get("reason", "") and "receipt" in stage.get("reason", "")
    assert "receipt" not in stage
    assert (suite.out / "aborted.log").is_file()
    assert "SIGABRT" in (suite.out / "report.md").read_text()


@pytest.mark.parametrize("code", [0, 2, 137])
def test_missing_receipt_cannot_pass_or_block(tmp_path: Path, code: int) -> None:
    suite = _suite(tmp_path)
    assert not suite.run(
        "lost", [sys.executable, "-c", f"raise SystemExit({code})"], tests=True
    )
    stage = suite.report["stages"]["lost"]
    assert stage["status"] == "fail" and stage.get("exit") == code
    assert "receipt" in stage.get("reason", "") and "signal" not in stage


@pytest.mark.parametrize(
    "raw", ["{", "[]", "{}", '{"nodes":[]}', '{"exit":0,"exit":1}']
)
def test_malformed_receipt_is_a_stage_failure(tmp_path: Path, raw: str) -> None:
    suite = _suite(tmp_path)
    code = (
        "import pathlib, os;pathlib.Path(os.environ['MS4_QA_RECEIPT']).write_text("
        + repr(raw)
        + ")"
    )
    assert not suite.run("malformed", [sys.executable, "-c", code], tests=True)
    stage = suite.report["stages"]["malformed"]
    assert stage["status"] == "fail" and "receipt" in stage.get("reason", "")
    assert "receipt" in stage and stage["receipt"] == "malformed.pytest.json"
    assert (suite.out / stage["receipt"]).read_text() == raw


def test_missing_interpreter_remains_blocked(tmp_path: Path) -> None:
    suite = _suite(tmp_path)
    assert not suite.run("missing", [tmp_path / "missing"], tests=True)
    assert suite.report["stages"]["missing"]["status"] == "blocked"


@pytest.mark.parametrize(
    "fault", ["unexpected", "overlap", "duplicate", "excluded", "false_exit"]
)
def test_receipt_rejects_mismatched_sets_and_types(fault: str) -> None:
    data = PytestReceipt(
        selected=["a"],
        deselected=["b"],
        nodes={"a": {"status": "pass"}},
        exit=0,
        warnings=[],
    )
    if fault == "unexpected":
        data["nodes"]["other"] = {"status": "pass"}
    elif fault == "overlap":
        data["deselected"].append("a")
    elif fault == "duplicate":
        data["selected"].append("a")
    elif fault == "excluded":
        data["deselected"].append("b")
    else:
        data["exit"] = False
    assert not receipt(data)["passed"]


def test_strict_xpass_is_labeled_as_such(tmp_path: Path) -> None:
    case = tmp_path / "test_fixed.py"
    case.write_text(
        "import pytest\n@pytest.mark.xfail(strict=True)\ndef test_fixed(): pass\n"
    )
    suite = _suite(tmp_path)
    suite.pytest("xpass", [str(case)])
    stage = suite.report["stages"]["xpass"]
    assert stage["status"] == "fail" and stage.get("counts") == {"xpass": 1}


@pytest.mark.parametrize("export", [False, True])
def test_software_rendering_is_enabled_for_every_cpu_test_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, export: bool
) -> None:
    monkeypatch.setenv("PYOPENGL_PLATFORM", "egl")
    case = tmp_path / "test_renderer.py"
    case.write_text(
        "import os\ndef test_headless():\n"
        "    assert os.environ['PYOPENGL_PLATFORM']=='osmesa'\n"
        "    assert os.environ['LIBGL_ALWAYS_SOFTWARE']=='1'\n"
        "    assert os.environ['GALLIUM_DRIVER']=='llvmpipe'\n"
        "    assert os.environ['CUDA_VISIBLE_DEVICES']==''\n"
    )
    suite = _suite(tmp_path)
    suite.pytest("render", [str(case)], root=tmp_path if export else ROOT)
    stage = suite.report["stages"]["render"]
    assert stage["status"] == "pass", (suite.out / stage["log"]).read_text()


def test_fast_has_concrete_cross_module_smoke_nodes() -> None:
    assert (
        "tests/integration/test_pickcube_recording.py::test_pickcube_recording" in FAST
    )
    assert "tests/vision/test_calibration.py::test_cpu_calibration" in FAST
    assert (
        "tests/asset_manager/test_linux_reads.py::test_actual_reads_exclude_scanner"
        in FAST
    )
    assert "tests/parity/test_metric_gate.py" in FAST


def test_cpu_workflow_installs_and_exercises_optional_system_libraries() -> None:
    workflow = (ROOT / ".github/workflows/ms4-qa.yml").read_text()
    assert "libosmesa6" in workflow and "strace -qq" in workflow
    assert "PYOPENGL_PLATFORM: osmesa" in workflow
    assert "workflow_dispatch:" in workflow and "contents: read" in workflow
    assert "contents: write" not in workflow and "pypi" not in workflow.lower()


def test_reusing_python_for_collection_does_not_mix_receipts(tmp_path: Path) -> None:
    test = tmp_path / "test_runs.py"
    test.write_text("def test_first(): pass\ndef test_second(): pass\n")
    command = """
import os, pytest
for name in ('first','second'):
    os.environ['MS4_QA_RECEIPT']=name+'.json'
    assert pytest.main(['-q','-p','no:cacheprovider','-p','tools.qa.pytest_evidence',
                        f'test_runs.py::test_{name}'])==0
"""
    suite = _suite(tmp_path)
    assert suite.run(
        "pytest-twice",
        [sys.executable, "-c", f"import os;os.chdir({str(tmp_path)!r})\n" + command],
    )
    for name in ("first", "second"):
        data = json.loads((tmp_path / f"{name}.json").read_text())
        assert data["selected"] == [f"test_runs.py::test_{name}"]
        assert set(data["nodes"]) == set(data["selected"])


def test_failure_classification_does_not_trust_a_success_receipt_after_signal(
    tmp_path: Path,
) -> None:
    suite = _suite(tmp_path)
    code = """
import pathlib,os,signal,json
pathlib.Path(os.environ['MS4_QA_RECEIPT']).write_text(json.dumps({
    'selected':['a'],'nodes':{'a':{'status':'pass'}},'deselected':[], 'warnings':[],'exit':0}))
os.kill(os.getpid(),signal.SIGTERM)
"""
    assert not suite.run("signal", [sys.executable, "-c", code], tests=True)
    stage = suite.report["stages"]["signal"]
    assert stage["status"] == "fail" and stage.get("exit") == -signal.SIGTERM
    assert "SIGTERM" in stage.get("reason", "") and "exit" in stage.get("reason", "")
    assert stage.get("passed") is False


def test_timed_out_pytest_is_a_failed_execution(tmp_path: Path) -> None:
    suite = _suite(tmp_path)
    suite.args.pytest_timeout = 0.5
    assert not suite.run(
        "timeout", [sys.executable, "-c", "import time;time.sleep(1)"], tests=True
    )
    stage = suite.report["stages"]["timeout"]
    assert stage["status"] == "fail" and "timed out" in stage.get("reason", "")


@pytest.mark.parametrize("bypass", ["", "existing.invalid", "*"])
def test_local_http_fixtures_stay_on_loopback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bypass: str
) -> None:
    """A proxy can reject malformed headers before the code under test sees them."""
    monkeypatch.setenv("http_proxy", "http://proxy.invalid")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("NO_PROXY", bypass)
    test = tmp_path / "test_loopback.py"
    test.write_text(
        "import urllib.request as http\n"
        "def test_loopback():\n"
        "    assert http.proxy_bypass('127.0.0.1:12345')\n"
        "    assert http.proxy_bypass('localhost')\n"
        "    assert http.proxy_bypass('[::1]:12345')\n"
        "    assert http.getproxies()['http']=='http://proxy.invalid'\n"
        f"    assert bool(http.proxy_bypass('existing.invalid')) is {bool(bypass)}\n"
        f"    assert bool(http.proxy_bypass('other.invalid')) is {bypass == '*'}\n"
    )
    suite = _suite(tmp_path)
    suite.pytest("loopback", [str(test)])
    stage = suite.report["stages"]["loopback"]
    assert stage["status"] == "pass", (suite.out / stage["log"]).read_text()
