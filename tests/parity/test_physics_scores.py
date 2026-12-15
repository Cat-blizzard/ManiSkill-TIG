"""The physical gate must see changes hidden by an unchanged R2 verdict."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from benchmarks import report
from benchmarks.common import physics_scores as scores
from benchmarks.compare_reports import Report, compare


def _paired() -> dict[str, Any]:
    return {
        f"{task.split('-')[0].lower()}_{sim}hz/{side}": {
            "seed_order": list(scores.SEEDS),
            "reference_sha256": "a" * 64,
            "outcomes": {
                "plain__success": [
                    i < (45 if side == "MS4 GPU" else 50) for i in scores.SEEDS
                ]
            },
        }
        for task in scores.TASKS
        for sim, _ in scores.FREQUENCIES
        for side in ("PhysX CPU", "PhysX GPU", "MS4 GPU", "MS4 CPU")
    }


def _read(path: Path, runs: dict[str, Any], with_score: bool = False) -> Report:
    name = "Success rate: PickCube-v1 240/60 Hz, MS4 GPU"
    row: dict[str, Any] = dict(
        section=scores.TASK_TITLE,
        name=name,
        status="exceeds",
        detail="same",
        explained_by="",
    )
    if with_score:
        row["metrics"] = [asdict(scores.success_score(45, 50, 50))]
    data = dict(
        suite="full",
        selection={"tasks": scores.TASK_TITLE},
        header=dict(
            git={"commit": "test"},
            versions={"newton": "1.8.0"},
            gpu={"uuid": "test"},
            ms3="stored",
            ms3_plans="stored",
            manifest_sha256="abc",
            newton_capacity_check="on",
        ),
        checks=[row],
        measurements={scores.TASK_TITLE: runs},
    )
    path.write_text(json.dumps(data), encoding="utf-8")
    return Report.read(path)


def test_task_pairing_and_stale_score(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(report, "SECTIONS", [("tasks", ("full",))])
    runs = _paired()
    path = tmp_path / "scores.json"
    old = _read(path, runs)
    assert not compare(old, _read(path, runs, True))["failures"]
    runs["pickcube_240hz/MS4 GPU"]["outcomes"]["plain__success"][3] = False
    (change,) = compare(old, _read(path, runs))["failures"]
    assert change["reason"] == "worsened violation"
    assert change["after"]["value"] == pytest.approx(0.12)
    with pytest.raises(ValueError, match="inconsistent physical evidence"):
        _read(path, runs, True)
    for run in runs.values():
        run["reference_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="different replay reference"):
        compare(old, _read(path, runs))


@pytest.mark.parametrize("fault", ["bool", "order", "digest", "truncated"])
def test_no_silent_repair_of_invalid_pairs(fault: str):
    runs = _paired()
    raw = runs["pushcube_100hz/MS4 CPU"]
    match fault:
        case "order":
            raw["seed_order"].reverse()
        case "digest":
            raw["reference_sha256"] = "b" * 64
        case "bool":
            raw["outcomes"]["plain__success"][0] = 1
        case "truncated":
            raw["outcomes"]["plain__success"].pop()
        case _:
            raise AssertionError(fault)
    with pytest.raises(ValueError):
        scores.task_scores(runs)


def test_load_distinguishes_earlier_events_and_ignores_falls_after_exit():
    trace: dict[str, Any] = {
        "hz": 240,
        "columns": [
            "load_n",
            "gap_mm",
            *[""] * 5,
            "center_z_mm",
            "center_x_mm",
            "center_y_mm",
        ],
        "summary": [
            {},
            {
                "load_n": 50,
                "first_over_10mm_tick": 179,
                "first_center_below_surface_tick": None,
                "first_outside_footprint_tick": 180,
            },
        ],
        "ticks": [[[], [50, -10, 0, 0, 0, 0, 0, 10, 0, 0]] for _ in range(180)],
    }
    trace["ticks"][-2][1][1] = -12
    trace["ticks"][-1][1][1:] = [-1500, 0, 0, 0, 0, 0, -1490, 2000, 0]
    measured = scores.load_scores(trace, 1)
    assert [m.value for m in measured] == [12, 0, 2, 0, 1]
    trace["ticks"][0][1][1] = -11
    with pytest.raises(ValueError, match="inconsistent first"):
        scores.load_scores(trace, 1)
    trace["summary"][1]["first_over_10mm_tick"] = 1
    assert scores.load_scores(trace, 1)[2].value == 180


def test_missing_support_is_independent_of_readback():
    dt = 1 / 240
    trace: dict[str, Any] = {
        "runtime": {"physics_dt_seconds": dt},
        "direct": [
            {"gap_m": scores.free_gap(i, dt), "vz_m_s": 0, "support_impulse_ns": 0}
            for i in range(1, 5)
        ],
        "gap_m": scores.free_gap(4, dt),
        "vz_m_s": 0,
        "force_z_n": 0,
    }
    assert [m.metric for m in scores.impact_scores(trace) if m.failed] == ["no support"]
    trace["direct"][-1]["support_impulse_ns"] = 0.02
    assert [m.metric for m in scores.impact_scores(trace) if m.failed] == [
        "impulse error"
    ]
