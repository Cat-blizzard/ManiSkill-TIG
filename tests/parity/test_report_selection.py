"""Check section selection before running costly simulations."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import report
from benchmarks.report import main


@pytest.mark.parametrize(
    "selection", [[], ["usd-import"], ["usd_import", "wrong"], ["contact_frequency"]]
)
def test_only_requires_valid_sections_for_the_selected_suite(
    selection: list[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        main(["--suite", "quick", "--only", *selection])
    assert error.value.code == 2


def test_report_checks_capacity_in_workers_and_fails_on_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def run(context: report.Context) -> report.Section:
        assert os.environ["MANISKILL_NEWTON_CHECK_CAPACITY"] == "1"
        return report.Section("basic", [report.Check("Newton capacity", "error")])

    monkeypatch.delenv("MANISKILL_NEWTON_CHECK_CAPACITY", raising=False)
    monkeypatch.setattr(
        report, "git_info", lambda: {"commit": "test", "branch": "test", "dirty": False}
    )
    monkeypatch.setattr(report, "gpu_info", lambda gpu: {})
    monkeypatch.setattr(
        report.importlib, "import_module", lambda name: SimpleNamespace(run=run)
    )
    out = tmp_path / "report.md"
    assert main(["--only", "basic", "--out", str(out)]) == 1
    assert "Newton overflow checks: on" in out.read_text(encoding="utf-8")
    assert "MANISKILL_NEWTON_CHECK_CAPACITY" not in os.environ
