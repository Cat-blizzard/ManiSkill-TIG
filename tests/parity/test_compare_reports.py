"""A successful report process can still add unexplained numerical failures."""

import json
from pathlib import Path

import pytest

from benchmarks import report
from benchmarks.compare_reports import main


@pytest.fixture(autouse=True)
def _mini_suite(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the two-section fixture a real selection boundary."""
    monkeypatch.setattr(
        report, "SECTIONS", [("compile", ("quick",)), ("speed", ("quick",))]
    )


def _report(
    file: Path, status: str = "pass", explanation: str = "", **header: object
) -> str:
    cfg: dict[str, object] = dict(
        versions={"newton": "1.8.0"},
        gpu={"uuid": "a"},
        ms3="stored reference data",
        ms3_plans="stored",
        manifest_sha256="4002ebbf15224db0",
        newton_capacity_check="on",
        git={"commit": "abc", "dirty": False},
    )
    cfg.update(header)
    file.write_text(
        json.dumps(
            dict(
                header=cfg,
                suite="quick",
                checks=[
                    dict(
                        section="model",
                        name="one",
                        status=status,
                        detail="before",
                        explained_by=explanation,
                    ),
                    dict(
                        section="speed",
                        name="throughput",
                        status="recorded",
                        detail="1",
                        explained_by="",
                    ),
                ],
            )
        )
    )
    return str(file)


@pytest.mark.parametrize(
    ("old", "new", "exit_code"),
    [
        ("pass", "pass", 0),
        ("pass", "exceeds", 1),
        ("exceeds", "exceeds", 0),
        ("recorded", "exceeds", 1),
        ("exceeds", "pass", 0),
        ("exceeds", "recorded", 1),
        ("pass", "recorded", 1),
        ("pass", "error", 1),
    ],
)
def test_gate_retains_detail_even_if_status_does_not_change(
    tmp_path: Path, old: str, new: str, exit_code: int
) -> None:
    base = _report(tmp_path / "old.json", old)
    candidate = _report(
        tmp_path / "current.json", new, git={"commit": "def", "dirty": False}
    )
    out = tmp_path / "diff.json"
    data = json.loads(Path(candidate).read_text())
    data["checks"][0]["detail"] = "after"
    Path(candidate).write_text(json.dumps(data))
    assert main([base, candidate, "--out", str(out)]) == exit_code
    diff = json.loads(out.read_text())
    assert diff["changes"][0]["before"]["detail"] == "before"
    assert diff["changes"][0]["after"]["detail"] == "after"
    assert len(diff["persistent_violations"]) == int(old == new == "exceeds")
    assert diff["baseline"]["sha256"] != diff["candidate"]["sha256"]


@pytest.mark.parametrize(
    "case",
    ["new", "missing", "unexplained", "duplicate", "bad", "empty", "suite", "no_suite"],
)
def test_gate_checks_identifiers_and_provenance(tmp_path: Path, case: str) -> None:
    base = _report(tmp_path / "old.json", "exceeds", "known")
    path = tmp_path / "new.json"
    candidate = _report(path, "exceeds", "known")
    data = json.loads(path.read_text())
    rows = data["checks"]
    if case == "new":
        rows.append(dict(rows[0], name="new"))
    elif case == "missing":
        rows.pop()
    elif case == "unexplained":
        rows[0]["explained_by"] = " "
    elif case == "duplicate":
        rows.append(rows[0])
    elif case == "bad":
        rows[1]["status"] = "ok"
    elif case == "empty":
        rows.clear()
    elif case == "suite":
        data["suite"] = "full"
    else:
        del data["suite"]
    path.write_text(json.dumps(data))
    if case in ("new", "missing", "unexplained"):
        assert main([base, candidate]) == 1
    else:
        with pytest.raises(SystemExit) as exc:
            main([base, candidate])
        assert exc.value.code == 2


@pytest.mark.parametrize(
    "key",
    ["gpu", "ms3", "ms3_plans", "manifest_sha256", "newton_capacity_check", "versions"],
)
def test_gate_rejects_incomparable_reports(key: str, tmp_path: Path) -> None:
    a = _report(tmp_path / "a.json")
    b = _report(tmp_path / "b.json", **{key: "other"})
    with pytest.raises(SystemExit) as exc:
        main([a, b])
    assert exc.value.code == 2


def test_no_incomplete_baseline_or_overwrite(tmp_path: Path) -> None:
    a = _report(tmp_path / "a.json", "error")
    b = _report(tmp_path / "b.json")
    for args in ([a, b], [b, a, "--out", b]):
        with pytest.raises(SystemExit) as exc:
            main(args)
        assert exc.value.code == 2
    assert json.loads(Path(b).read_text())["checks"][0]["status"] == "pass"


@pytest.mark.parametrize("manifest", [False, True])
def test_matching_partial_reports_cannot_certify_a_suite(
    tmp_path: Path, manifest: bool
) -> None:
    """A selected subset cannot be its own evidence of full coverage."""
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    data = json.loads(Path(_report(old)).read_text())
    data["checks"].pop()
    if manifest:
        data["selection"] = {"compile": "model"}
    old.write_text(json.dumps(data))
    new.write_text(json.dumps(data))
    with pytest.raises(SystemExit) as error:
        main([str(old), str(new)])
    assert error.value.code == 2


@pytest.mark.parametrize(
    "fault", ["missing", "invalid", "swapped", "nan", "lost run", "lost scope"]
)
def test_manifest_and_measurement_integrity(tmp_path: Path, fault: str) -> None:
    """Malformed or missing evidence must fail even if the verdicts still match."""
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    data = json.loads(Path(_report(old)).read_text())
    data["selection"] = {"compile": "model", "speed": "speed"}
    data["measurements"] = {"model": {"trial": [1.0]}}
    old.write_text(json.dumps(data))
    if fault == "missing":
        data["checks"].pop()
    elif fault == "invalid":
        data["selection"]["speed"] = "model"
    elif fault == "swapped":
        data["selection"] = {"compile": "speed", "speed": "model"}
    elif fault == "nan":
        data["measurements"]["model"]["trial"] = [float("nan")]
    elif fault == "lost run":
        data["measurements"]["model"].clear()
    else:
        del data["selection"]
    new.write_text(json.dumps(data))
    with pytest.raises(SystemExit) as error:
        main([str(old), str(new)])
    assert error.value.code == 2


def test_review_changes_with_constant_score(tmp_path: Path) -> None:
    """Surface changed seed outcomes and new evidence on an older full baseline."""
    old, new, out = (tmp_path / name for name in ("old.json", "new.json", "diff.json"))
    data = json.loads(Path(_report(old)).read_text())
    data["measurements"] = {"model": {"outcomes": [True, False]}}
    old.write_text(json.dumps(data))
    data["selection"] = {"compile": "model", "speed": "speed"}
    data["measurements"]["model"] = {"outcomes": [False, True], "position": 0.1}
    new.write_text(json.dumps(data))
    assert main([str(old), str(new), "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["changes"] == []
    assert result["raw_measurement_changes"] == [
        {"section": "model", "name": "outcomes", "kind": "changed"},
        {"section": "model", "name": "position", "kind": "added"},
    ]
