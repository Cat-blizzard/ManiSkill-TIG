"""Check section selection before running costly simulations."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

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
    monkeypatch.setattr(report, "gpu_info", Mock(return_value={}))
    monkeypatch.setattr(
        report.importlib, "import_module", Mock(return_value=SimpleNamespace(run=run))
    )
    out = tmp_path / "report.md"
    assert main(["--only", "basic", "--out", str(out)]) == 1
    assert "Newton overflow checks: on" in out.read_text(encoding="utf-8")
    assert "MANISKILL_NEWTON_CHECK_CAPACITY" not in os.environ


@pytest.mark.parametrize("fault", ["empty", "nonfinite", "none"])
def test_selected_sections_preserve_scope_and_sanitize_invalid_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str
) -> None:
    """An invalid section must be identified without poisoning the JSON file."""
    section = report.Section(
        "Test basic",
        checks=[] if fault == "empty" else [report.Check("check", "pass")],
        measurements={"distance": float("nan") if fault == "nonfinite" else 0.1},
    )
    layer = SimpleNamespace(run=Mock(return_value=section))
    monkeypatch.setattr(report, "gpu_info", Mock(return_value={}))
    monkeypatch.setattr(report, "package_versions", Mock(return_value={}))
    monkeypatch.setattr(report.importlib, "import_module", Mock(return_value=layer))
    out = tmp_path / "subset.md"
    assert main(["--only", "basic", "--out", str(out)]) == int(fault != "none")
    assert "(quick, partial)" in out.read_text(encoding="utf-8")
    data = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    json.dumps(data, allow_nan=False)
    assert data["selection"] == {"basic": data["checks"][0]["section"]}
    if fault != "none":
        assert data["checks"][0]["status"] == "error"
        assert data["measurements"] == {}
    else:
        assert data["measurements"] == {"Test basic": {"distance": 0.1}}


def test_keep_private_workspace_after_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail(context: report.Context) -> report.Section:
        (context.work_dir / "before").write_bytes(b"raw evidence")
        raise ValueError("simulated failed worker")

    layer = SimpleNamespace(run=fail)
    monkeypatch.setattr(report, "gpu_info", Mock(return_value={}))
    monkeypatch.setattr(report, "package_versions", Mock(return_value={}))
    monkeypatch.setattr(report.importlib, "import_module", Mock(return_value=layer))
    target = tmp_path / "raw"
    args = [
        "--only",
        "basic",
        "--out",
        str(tmp_path / "run.md"),
        "--save-work",
        str(target),
    ]
    assert main(args) == 1
    assert (target / "before").read_bytes() == b"raw evidence"
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    assert (target / "before").read_bytes() == b"raw evidence"


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_determinism_worker_obeys_report_workspace_lifetime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, keep: bool, fail: bool
) -> None:
    from benchmarks.layers import determinism

    outputs: list[Path] = []

    def worker(
        context: report.Context, scene: str, process: determinism.Process, out: Path
    ) -> Path:
        folder = out / f"ms4_{scene}_{process.name}"
        folder.mkdir()
        trace = folder / "meta.json"
        trace.write_bytes(b"{}")
        outputs.append(trace)
        if fail:
            raise RuntimeError("interrupted after saving a trace")
        return folder

    monkeypatch.setattr(report, "gpu_info", Mock(return_value={}))
    monkeypatch.setattr(report, "package_versions", Mock(return_value={}))
    monkeypatch.setattr(determinism, "run_ms4_process", worker)
    monkeypatch.setattr(determinism, "ms3_rows", Mock(return_value=({}, "missing")))
    args = ["--only", "determinism", "--out", str(tmp_path / "report.md")]
    target = tmp_path / "private"
    if keep:
        args.extend(["--save-work", str(target)])
    assert main(args) == int(fail)
    (trace,) = outputs
    if keep:
        assert trace.is_relative_to(target.resolve())
        assert trace.read_bytes() == b"{}"
    else:
        assert not trace.exists()


def test_contact_frequency_keeps_its_own_timing_inputs_and_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from benchmarks.layers import contact_frequency, throughput

    ctx = report.Context("full", tmp_path, tmp_path, None, False, None)
    monkeypatch.setattr(contact_frequency, "BASIC_CASES", ())
    monkeypatch.setattr(contact_frequency, "_grasp", Mock(return_value=([], [])))
    monkeypatch.setattr(contact_frequency, "SPEED_RUNS", (("T1", 1024),))

    def launch(command: list[str], **kwargs: object) -> SimpleNamespace:
        config = json.loads(Path(command[-1]).read_text())
        timing = {
            "contacts_per_world": 1.0,
            "graph": {"ms_per_step": 2.0 if config["breakdown"] else 1.0},
        }
        Path(config["out"]).write_text(json.dumps(timing))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(throughput, "subprocess", SimpleNamespace(run=launch))
    contact_frequency.run(ctx)
    throughput.run_ms4(ctx, "T1", 1024)
    assert ctx.work_dir == tmp_path
    cases = [(tmp_path / "contact_frequency", False), (tmp_path, True)]
    for directory, breakdown in cases:
        config = json.loads((directory / "speed_ms4_T1_1024.config.json").read_text())
        assert config["breakdown"] == breakdown
        elapsed = json.loads((directory / "speed_ms4_T1_1024.json").read_text())
        assert elapsed["graph"]["ms_per_step"] == (2.0 if breakdown else 1.0)
