"""Exercise the quick checkpoint guard with synthetic evidence and injected faults."""

import hashlib
import json
from pathlib import Path

import pytest

from benchmarks import report
from tools.qa import physics


def test_historical_inventory_is_not_a_fresh_result(tmp_path: Path) -> None:
    """Retain the open five even when the frozen inputs match."""
    output = tmp_path / "history.json"
    assert physics.main(["--out", str(output)]) == 0
    result = json.loads(output.read_text())
    assert result["status"] == "history_only" and "diff" not in result
    assert result["history"]["counts"] == {
        "pass": 27,
        "exceeds": 22,
        "recorded": 19,
        "error": 0,
    }
    assert len(result["history"]["unexplained"]) == 5


def test_change_to_pinned_input_requires_review(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject modified tolerances before comparing status rows."""
    monkeypatch.setitem(physics.PINS, "benchmarks/tolerances.py", "changed")
    with pytest.raises(ValueError, match="tolerances.py"):
        physics.history()


def _limit_rows() -> dict[str, physics.Record]:
    """Supply one-world traces matching the integrated quick report layout."""
    return {
        f"1 kg, 0.5 m/s / {label}": {
            "validated_worlds": 1,
            "samples_per_world": 481,
            "max_position_spread_m": 0.0 if label.startswith("MS4") else None,
            "overshoot_m": 0.004,
            "settled": False,
            "settle_s": None,
            "rebound": 0.12,
            "retreat_m": 0.01,
        }
        for label in (
            "MS4 CPU, native solref (0.02 s, 1)",
            "MS4 CPU, ke 1e5, critical",
            "PhysX CPU",
            "PhysX GPU",
        )
    }


@pytest.mark.parametrize(
    ("mutation", "expected", "code"),
    [
        ("truncated pair", "invalid", 2),
        ("same report", "invalid", 2),
        ("missing section", "invalid", 2),
        ("nonfinite", "invalid", 2),
        ("limit rows", "no_new_regressions", 0),
        ("limit omitted", "invalid", 2),
        ("limit truncated", "invalid", 2),
        ("limit nonfinite", "invalid", 2),
        ("limit inconsistent", "invalid", 2),
        ("drop row", "regression", 1),
        ("execution error", "regression", 1),
        ("worse", "review", 1),
        ("swapped seeds", "review", 1),
        ("fixed", "no_new_regressions", 0),
        ("same evidence", "no_new_regressions", 0),
    ],
)
def test_quick_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
    expected: str,
    code: int,
) -> None:
    """Pin a synthetic report and vary evidence independently of its verdicts."""
    monkeypatch.setattr(
        report, "SECTIONS", [("limit", ("quick",)), ("task", ("quick",))]
    )
    git: dict[str, str | bool] = {"commit": "old", "dirty": False}
    outcomes: list[float] = [0, 1]
    measurements: physics.Measurements = {"task": {"push": {"outcomes": outcomes}}}
    checks: list[dict[str, str]] = [
        dict(
            section=physics.LIMIT,
            name="overshoot",
            status="exceeds",
            detail="3.820 mm",
            explained_by="",
        ),
        dict(
            section="task",
            name="success",
            status="recorded",
            detail="1/2",
            explained_by="",
        ),
        dict(
            section="task",
            name="input",
            status="pass",
            detail="verified",
            explained_by="",
        ),
    ]
    data: physics.Record = {
        "suite": "quick",
        "header": {
            "git": git,
            "gpu": {"uuid": "gpu"},
            "versions": {"python": "3.13"},
            "ms3": "live",
            "ms3_plans": "stored",
            "manifest_sha256": "4002ebbf15224db0",
            "newton_capacity_check": "on",
        },
        "checks": checks,
        "measurements": measurements,
    }
    old, new, out = (tmp_path / name for name in ("old.json", "new.json", "out.json"))
    old.write_text(json.dumps(data))
    monkeypatch.setattr(
        physics, "QUICK_SHA256", hashlib.sha256(old.read_bytes()).hexdigest()
    )
    if mutation != "same report":
        git["commit"] = "new"
    if mutation == "truncated pair":
        checks.pop()
        old.write_text(json.dumps(data))
    elif mutation == "missing section":
        measurements.clear()
    elif mutation.startswith("limit "):
        data["selection"] = {"limit": physics.LIMIT, "task": "task"}
        rows = _limit_rows()
        if mutation != "limit omitted":
            measurements[physics.LIMIT] = rows
        first = next(iter(rows.values()))
        if mutation == "limit truncated":
            rows.popitem()
        elif mutation == "limit nonfinite":
            first["rebound"] = float("nan")
        elif mutation == "limit inconsistent":
            first["settled"] = True
    elif mutation == "nonfinite":
        outcomes[0] = float("nan")
    elif mutation == "drop row":
        checks.pop()
    elif mutation == "execution error":
        checks[1]["status"] = "error"
        measurements.clear()
    elif mutation == "worse":
        checks[0]["detail"] = "8 mm"
    elif mutation == "swapped seeds":
        outcomes.reverse()
    elif mutation == "fixed":
        checks[0].update(status="pass", detail="1 mm")
    new.write_text(json.dumps(data))
    args = ["--baseline", str(old), "--candidate", str(new), "--out", str(out)]
    assert physics.main(args) == code
    result = json.loads(out.read_text())
    assert result["status"] == expected
    if mutation == "swapped seeds":
        assert not result["diff"]["changes"]
        assert result["diff"]["measurement_changes"][0]["after"]["outcomes"] == [1, 0]
    if mutation == "limit rows":
        added = result["diff"]["added_measurements"]
        assert {row["name"]: row["after"] for row in added} == _limit_rows()
    if mutation == "fixed":
        assert result["diff"]["fixed"] == [[physics.LIMIT, "overshoot"]]
        assert not result["diff"]["unexplained"]
    if mutation == "truncated pair":
        assert "quickClose" in result["error"]


def test_matching_source_identity_is_the_only_provenance_exception() -> None:
    """Preserve dirty or foreign IDs, physical readback and individual outcomes."""

    def task(letter: str, dirty: bool = False, seed: bool = True) -> physics.Record:
        """Generate a minimal replay with an embedded Git readback."""
        source = dict(commit=letter * 40, package_dirty=dirty)
        return dict(
            runtime_groups=[dict(runtime=dict(source=source, clock=240))],
            outcomes=[seed],
        )

    old = task("a")
    base = physics._task_payload(old, "a" * 12)
    assert old["runtime_groups"][0]["runtime"]["source"]["commit"] == "a" * 40
    assert physics._task_payload(task("b"), "b" * 12) == base
    assert physics._task_payload(task("b"), "c" * 12) != base
    assert physics._task_payload(task("b", True), "b" * 12) != base
    assert physics._task_payload(task("b", seed=False), "b" * 12) != base
    changed = task("b")
    changed["runtime_groups"][0]["runtime"]["clock"] = 100
    assert physics._task_payload(changed, "b" * 12) != base


def test_legacy_addition_is_evidence_not_changed_physics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pre-R2 checkpoint has no limit measurements to compare against."""
    monkeypatch.setattr(
        report, "SECTIONS", [("limit", ("quick",)), ("task", ("quick",))]
    )
    name = "MS4 limit, native solref (0.02 s, 1)"
    old, new = tmp_path / "before.json", tmp_path / "after.json"
    doc: physics.Record = {
        "header": dict(
            git=dict(commit="abc", dirty=False),
            gpu={},
            versions={},
            ms3="stored",
            ms3_plans="stored",
            manifest_sha256="a",
            newton_capacity_check="on",
        ),
        "suite": "quick",
        "measurements": {"task": {"push": {"outcomes": [0, 1]}}},
        "checks": [
            dict(
                section=physics.LIMIT,
                name=name,
                status="exceeds",
                detail="same",
                explained_by="",
            ),
            dict(
                section="task",
                name="push",
                status="recorded",
                detail="stable",
                explained_by="",
            ),
        ],
    }
    old.write_text(json.dumps(doc))
    monkeypatch.setattr(
        physics, "QUICK_SHA256", hashlib.sha256(old.read_bytes()).hexdigest()
    )
    doc["header"]["git"]["commit"] = "xyz"
    doc["selection"] = {"limit": physics.LIMIT, "task": "task"}
    doc["measurements"][physics.LIMIT] = _limit_rows()
    new.write_text(json.dumps(doc))
    diff = physics.compare_quick(old, new)
    assert diff["unassessed"][0]["candidate_metrics"] == 3
    assert not diff["review"] and not diff["measurement_changes"]
    assert len(diff["added_measurements"]) == 4
    doc["checks"][0]["detail"] = "changed"
    new.write_text(json.dumps(doc))
    assert physics.compare_quick(old, new)["review"] == [(physics.LIMIT, name)]
