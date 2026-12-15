"""Regressions hidden by unchanged report statuses or aggregate explanations."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from benchmarks import report
from benchmarks.compare_reports import main
from benchmarks.scenes import limit


def _measurement(
    case: str, value: float | None, *, explanation: str = ""
) -> dict[str, Any]:
    return dict(
        case=case,
        metric="settle",
        unit="s",
        threshold=0.2,
        direction="max",
        value=value,
        unsettled=value is None,
        explained_by=explanation,
    )


def _doc(metrics: list[dict[str, Any]] | None) -> dict[str, Any]:
    row: dict[str, Any] = dict(
        section="model",
        name="test",
        status="exceeds",
        detail="unchanged, intentionally unparseable",
        explained_by="",
    )
    if metrics is not None:
        row["metrics"] = metrics
    return dict(
        suite="quick",
        selection={"compile": "model"},
        header=dict(
            versions={"python": "test"},
            gpu={"uuid": "test"},
            ms3="stored",
            ms3_plans="stored",
            manifest_sha256="a",
            newton_capacity_check="on",
            git={"commit": "test"},
        ),
        checks=[row],
    )


@pytest.fixture(autouse=True)
def mini_metric_suite(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(report, "SECTIONS", [("compile", ("quick",))])


def _run(
    tmp_path: Path, before: dict[str, Any], after: dict[str, Any], expected: int
) -> dict[str, Any]:
    paths = [tmp_path / name for name in ("before.json", "after.json", "out.json")]
    paths[0].write_text(json.dumps(before))
    paths[1].write_text(json.dumps(after))
    assert main([str(paths[0]), str(paths[1]), "--out", str(paths[2])]) == expected
    return json.loads(paths[2].read_text())


def test_two_to_nine_fails_despite_unchanged_status_and_peak(tmp_path: Path) -> None:
    before = [_measurement(str(i), 0.3 if i < 2 else 0.1) for i in range(9)]
    after = [dict(m, value=0.3) for m in reversed(before)]
    diff = _run(tmp_path, _doc(before), _doc(after), 1)
    assert len(diff["persistent_violations"]) == 1
    assert {f["case"] for f in diff["failures"]} == set("2345678")
    stats = diff["metric_summary"][0]
    assert stats["before"]["violations"] == 2
    assert stats["after"]["violations"] == 9
    assert stats["before"]["max_excess"] == stats["after"]["max_excess"]


def test_worse_subcase_cannot_hide_under_an_improved_maximum(tmp_path: Path) -> None:
    a, b = _measurement("a", 1.0), _measurement("b", 0.4)
    diff = _run(
        tmp_path, _doc([a, b]), _doc([dict(a, value=0.6), dict(b, value=0.5)]), 1
    )
    (failure,) = diff["failures"]
    assert (failure["reason"], failure["case"]) == ("worsened violation", "b")


def test_replacement_cannot_inherit_an_explanation(tmp_path: Path) -> None:
    a = _measurement("a", 0.3, explanation="known")
    b = _measurement("b", 0.1)
    before = _doc([a, b])
    after = _doc(
        [dict(b, value=0.3, explained_by="known"), dict(a, value=0.1, explained_by="")]
    )
    before["checks"][0]["explained_by"] = after["checks"][0]["explained_by"] = "known"
    diff = _run(tmp_path, before, after, 1)
    (failure,) = diff["failures"]
    assert failure["case"] == "b" and failure["reason"] == "new metric violation"
    assert not failure["explanation_applies"]
    assert [m["case"] for m in diff["resolved_metrics"]] == ["a"]


def test_scoped_explanation_cannot_disappear(tmp_path: Path) -> None:
    row = _measurement("a", 0.3, explanation="known")
    diff = _run(tmp_path, _doc([row]), _doc([dict(row, explained_by="")]), 1)
    assert diff["failures"][0]["reason"] == "lost metric explanation"


@pytest.mark.parametrize(
    ("x", "y", "code"),
    [(None, None, 0), (None, 0.4, 0), (0.4, None, 1), (0.4, 0.400000000001, 1)],
)
def test_unsettled_is_not_a_finite_excess(
    tmp_path: Path, x: float | None, y: float | None, code: int
) -> None:
    diff = _run(
        tmp_path, _doc([_measurement("a", x)]), _doc([_measurement("a", y)]), code
    )
    before = diff["metric_summary"][0]["before"]
    assert before["unsettled"] == int(x is None)
    assert before["max_excess"] == (None if x is None else x - 0.2)


def test_units_do_not_mix_and_lower_bound_has_opposite_direction(
    tmp_path: Path,
) -> None:
    a = _measurement("a", 0.4)
    b = dict(
        a, metric="clearance", value=0.01, threshold=0.02, direction="min", unit="m"
    )
    diff = _run(tmp_path, _doc([a, b]), _doc([dict(b, value=0.0), a]), 1)
    assert {v["unit"] for v in diff["metric_summary"]} == {"s", "m"}
    assert diff["failures"][0]["metric"] == "clearance"


def test_legacy_rows_never_fabricate_measurements(tmp_path: Path) -> None:
    before = _doc(None)
    after = _doc([_measurement("a", 0.4)])
    diff = _run(tmp_path, before, after, 0)
    assert not diff["metric_summary"]
    assert diff["unassessed"][0]["name"] == "test"
    diff = _run(tmp_path, after, before, 1)
    assert diff["failures"][0]["reason"] == "missing metric"


@pytest.mark.parametrize(
    "fault",
    [
        "unit",
        "threshold",
        "direction",
        "duplicate",
        "null",
        "nonfinite",
        "boolean",
        "unknown",
        "empty",
        "status",
        "missing value",
        "unsettled",
    ],
)
def test_malformed_and_incomparable_metrics_are_invalid(
    tmp_path: Path, fault: str
) -> None:
    row = _measurement("a", 0.3)
    before = _doc([row])
    other = row.copy()
    after = _doc([other])
    if fault == "unit":
        other["unit"] = "ms"
    elif fault == "threshold":
        other["threshold"] = 0.21
    elif fault == "direction":
        other.update(direction="min", value=0.1)
    elif fault == "duplicate":
        after["checks"][0]["metrics"].append(other)
    elif fault == "null":
        other["value"] = None
    elif fault == "nonfinite":
        other["value"] = float("inf")
    elif fault == "boolean":
        other["value"] = True
    elif fault == "unknown":
        other["direction"] = "absolute"
    elif fault == "empty":
        other["case"] = " "
    elif fault == "status":
        after["checks"][0]["status"] = "pass"
    elif fault == "unsettled":
        other.update(metric="overshoot", value=None, unsettled=True)
    else:
        del other["value"]
    with pytest.raises(SystemExit) as exc:
        _run(tmp_path, before, after, 0)
    assert exc.value.code == 2


def _limit_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mass: float = 1.0,
    speed: float = 0.5,
) -> dict[str, Any]:
    monkeypatch.setattr(report, "SECTIONS", [("limit", ("quick",))])
    monkeypatch.setattr(report, "gpu_info", Mock(return_value={}))
    monkeypatch.setattr(
        report, "package_versions", Mock(return_value={"newton": "1.8.0"})
    )
    monkeypatch.setattr(limit, "QUICK_CASE", limit.LimitCase(mass, speed))
    q = np.full(limit.STEPS + 1, limit.UPPER + 0.003)
    v = np.zeros_like(q)
    monkeypatch.setattr(limit, "run_ms4", Mock(return_value=(q, v, 0.0)))
    out = tmp_path / "limit.md"
    assert report.main(["--out", str(out)]) == 0
    return json.loads(out.with_suffix(".json").read_text())


def test_new_stiff_failure_has_no_automatic_explanation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # This 0.1 kg, 0.1 m/s overshoot passed in the archived full run.
    data = _limit_report(tmp_path, monkeypatch, mass=0.1, speed=0.1)
    stiff = data["checks"][1]
    assert stiff["status"] == "exceeds"
    assert not stiff["explained_by"]
    metrics = {m["metric"]: m for m in stiff["metrics"]}
    assert not metrics["overshoot"]["explained_by"]
    assert metrics["settle"]["explained_by"]


@pytest.mark.parametrize("both_legacy", [True, False])
def test_r2_limit_measurements_are_comparable_without_parsing_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, both_legacy: bool
) -> None:
    new = _limit_report(tmp_path, monkeypatch)
    old = json.loads(json.dumps(new))
    for check in old["checks"]:
        check.pop("metrics", None)
    stiff = new["checks"][1]
    measurements = new["measurements"][stiff["section"]]
    row = next(v for k, v in measurements.items() if "ke 1e5" in k)
    row["overshoot_m"] = 0.004
    if both_legacy:
        for check in new["checks"]:
            check.pop("metrics", None)
    else:
        for observation in stiff["metrics"]:
            if observation["metric"] == "overshoot":
                observation["value"] = 0.004
    diff = _run(tmp_path, old, new, 1)
    (failure,) = diff["failures"]
    assert failure["reason"] == "worsened violation"
    assert failure["metric"] == "overshoot"
    assert failure["unit"] == "m"


@pytest.mark.parametrize(
    "fault", ["raw mismatch", "threshold", "missing raw", "missing metric"]
)
def test_structured_limit_must_agree_with_trace_and_frozen_thresholds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    before = _limit_report(tmp_path, monkeypatch)
    new = json.loads(json.dumps(before))
    row = new["checks"][0]
    if fault == "missing raw":
        new["measurements"][row["section"]].popitem()
    elif fault == "missing metric":
        row["metrics"].pop()
    else:
        m = next(v for v in row["metrics"] if v["metric"] == "overshoot")
        m["threshold" if fault == "threshold" else "value"] = (
            0.0019 if fault == "threshold" else 0.0031
        )
    with pytest.raises(SystemExit) as exc:
        _run(tmp_path, before, new, 0)
    assert exc.value.code == 2


def test_scope_narrows_when_a_previously_passing_case_fails(tmp_path: Path) -> None:
    left = _measurement("a", 0.3, explanation="known")
    right = _measurement("b", 0.1)
    old = _doc([left, right])
    old["checks"][0]["explained_by"] = "known"
    diff = _run(tmp_path, old, _doc([left, dict(right, value=0.4)]), 1)
    # No loss of the original explanation. It still applies to a alone.
    assert [m["reason"] for m in diff["failures"]] == ["new metric violation"]


def test_missing_scored_subcase_is_never_a_recovery(tmp_path: Path) -> None:
    left, right = _measurement("a", 0.3), _measurement("b", 0.5)
    diff = _run(tmp_path, _doc([left, right]), _doc([left]), 1)
    assert not diff["resolved_metrics"]
    assert diff["failures"][0]["case"] == "b"


def test_metric_order_is_not_evidence_of_change(tmp_path: Path) -> None:
    left, right = _measurement("a", 0.3), _measurement("b", 0.1)
    diff = _run(tmp_path, _doc([left, right]), _doc([right, left]), 0)
    assert not diff["changes"] and not diff["unassessed"]


def test_duplicate_json_key_must_not_erase_a_failure(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    raw = json.dumps(_doc([_measurement("a", 0.3)]))
    path.write_text(raw.replace('"value": 0.3', '"value": 0.4, "value": 0.3'))
    with pytest.raises(SystemExit) as error:
        main([str(path), str(path)])
    assert error.value.code == 2
