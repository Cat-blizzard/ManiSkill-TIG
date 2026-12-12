"""Exercise the quick checkpoint guard with synthetic evidence and injected faults."""

import hashlib
import json
from pathlib import Path

import pytest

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


@pytest.mark.parametrize(
    ("mutation", "expected", "code"),
    [
        ("truncated pair", "invalid", 2),
        ("same report", "invalid", 2),
        ("missing section", "invalid", 2),
        ("nonfinite", "invalid", 2),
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
    data = {
        "suite": "quick",
        "header": {
            "git": {"commit": "old", "dirty": False},
            "gpu": {"uuid": "gpu"},
            "versions": {"python": "3.13"},
            "ms3": "live",
            "ms3_plans": "stored",
            "manifest_sha256": "4002ebbf15224db0",
            "newton_capacity_check": "on",
        },
        "checks": [
            dict(
                section="drawer",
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
        ],
        "measurements": {"task": {"push": {"outcomes": [0, 1]}}},
    }
    old, new, out = (tmp_path / name for name in ("old.json", "new.json", "out.json"))
    old.write_text(json.dumps(data))
    monkeypatch.setattr(
        physics, "QUICK_SHA256", hashlib.sha256(old.read_bytes()).hexdigest()
    )
    if mutation != "same report":
        data["header"]["git"]["commit"] = "new"
    if mutation == "truncated pair":
        data["checks"].pop()
        old.write_text(json.dumps(data))
    elif mutation == "missing section":
        data["measurements"].clear()
    elif mutation == "nonfinite":
        data["measurements"]["task"]["push"]["outcomes"][0] = float("nan")
    elif mutation == "drop row":
        data["checks"].pop()
    elif mutation == "execution error":
        data["checks"][1]["status"] = "error"
        data["measurements"].clear()
    elif mutation == "worse":
        data["checks"][0]["detail"] = "8 mm"
    elif mutation == "swapped seeds":
        data["measurements"]["task"]["push"]["outcomes"].reverse()
    elif mutation == "fixed":
        data["checks"][0].update(status="pass", detail="1 mm")
    new.write_text(json.dumps(data))
    args = ["--baseline", str(old), "--candidate", str(new), "--out", str(out)]
    assert physics.main(args) == code
    result = json.loads(out.read_text())
    assert result["status"] == expected
    if mutation == "swapped seeds":
        assert not result["diff"]["changes"]
        assert result["diff"]["measurement_changes"][0]["after"]["outcomes"] == [1, 0]
    if mutation == "fixed":
        assert result["diff"]["fixed"] == [["drawer", "overshoot"]]
        assert not result["diff"]["unexplained"]
    if mutation == "truncated pair":
        assert "quickClose" in result["error"]


def test_matching_source_identity_is_the_only_provenance_exception() -> None:
    """Preserve dirty or foreign IDs, physical readback and individual outcomes."""

    def task(letter: str, dirty: bool = False, seed: bool = True) -> dict:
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
