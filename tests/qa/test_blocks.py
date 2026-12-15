"""Validate QA-08 order, strict contracts and range analysis without a GPU."""

import json
import signal
from argparse import Namespace
from collections import Counter
from itertools import permutations
from pathlib import Path
from subprocess import CompletedProcess
from typing import Any

import numpy as np
import pytest

from tools.qa import blocks
from tools.qa.pickcube import CASES, PAIRS, Arrays


def test_order_balances_positions_and_carryover() -> None:
    orders = blocks.ORDERS
    assert orders == ("ABDC", "BCAD", "CDBA", "DACB")
    assert all(set(column) == set(CASES) for column in zip(*orders, strict=True))
    assert Counter(
        (a, b) for row in orders for a, b in zip(row[:-1], row[1:], strict=True)
    ) == Counter(permutations(CASES, 2))


def test_replay_outlier_never_widens_ordinary_controls() -> None:
    samples: Arrays = {k: np.zeros((4, 4, 2)) for k in CASES}
    for a in samples.values():
        a[:, 1, 0] = 1
        a[:, 2, 0] = 4000
    samples["D"][:, :, 1] = 0.125
    result = blocks.describe("reward", samples, "cuda")
    assert result["status"] == "review"
    assert result["observations_per_case"] == 8
    assert result["controls"]["A"] == {
        "span_max": 1.0,
        "outside": {"restored": 4, "rebuilt": 0},
    }
    assert set(result["pairs"]) == set(PAIRS)
    ad = result["pairs"]["AD"]
    assert ad["disjoint_count"] == 1 and ad["gap_max"] == 0.125
    assert ad["paired_max"] == [0.125] * 4
    assert ad["max_abs_mean_delta"] == 0.125


def test_between_block_variation_and_discrete_changes_remain_visible() -> None:
    samples: Arrays = {k: np.zeros((4, 4, 3, 2)) for k in CASES}
    for data in samples.values():
        data[1, :, 2, 0] = 1
    assert blocks.describe("terminated", samples, "cuda")["status"] == "fail"
    assert blocks.describe("reward", samples, "cuda")["status"] == "review"
    cpu = {k: a[:, :3] for k, a in samples.items()}
    assert blocks.describe("reward", cpu, "cpu")["status"] == "fail"
    for data in cpu.values():
        data[:] = 0
    assert blocks.describe("reward", cpu, "cpu")["status"] == "pass"


@pytest.mark.parametrize(
    "fault",
    [
        "missing_case",
        "missing_block",
        "missing_mode",
        "nonfinite",
        "broadcast",
        "dtype",
    ],
)
def test_partial_evidence_has_no_pooled_verdict(fault: str) -> None:
    samples: Arrays = {k: np.zeros((4, 4, 2, 3)) for k in CASES}
    if fault == "missing_case":
        del samples["C"]
    elif fault == "missing_block":
        samples["D"] = samples["D"][:3]
    elif fault == "missing_mode":
        samples["B"] = samples["B"][:, :3]
    elif fault == "nonfinite":
        samples["C"][1, 2, 0, 1] = np.nan
    elif fault == "broadcast":
        samples["A"] = samples["A"][:, :, :1]
    else:
        samples["C"] = samples["C"].astype(np.float32)
    with pytest.raises(ValueError):
        blocks.describe("reward", samples, "cuda")


def test_device_and_plan_pins_cannot_change_on_resume(tmp_path: Path) -> None:
    pin = tmp_path / "card.json"
    card = blocks.pin_device(pin, "GPU-original, Card, driver, 300, 1")
    assert card == "GPU-original"
    assert blocks.pin_device(pin, "GPU-original, Card, driver, 203, 5") == card
    for changed in (
        "GPU-other, Card, driver, 300, 1",
        "GPU-original, Card, changed, 300, 1",
        "unknown",
    ):
        with pytest.raises(ValueError):
            blocks.pin_device(pin, changed)
    assert json.loads(pin.read_text())["uuid"] == card
    plan = tmp_path / "plan.json"
    blocks.pin(plan, {"target": "one", "order": ["A", "B"]})
    with pytest.raises(ValueError):
        blocks.pin(plan, {"target": "two", "order": ["A", "B"]})
    assert json.loads(plan.read_text())["target"] == "one"


def test_busy_card_leaves_unstarted_suffix_without_retrying_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = Namespace(device="cuda", gpu=2, lock_dir=tmp_path, out=tmp_path)
    reading = "GPU-only, Card, driver, 1200, 0"

    def telemetry(*args: object, **kwargs: object) -> str:
        return reading

    def child(command: list[str], **kwargs: Any) -> CompletedProcess[str]:
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-only"
        with pytest.raises(BlockingIOError), blocks.reserved(2, tmp_path, {}):
            pytest.fail("released shared lock before exit")
        return CompletedProcess(command, -signal.SIGABRT)

    monkeypatch.setattr(blocks.subprocess, "check_output", telemetry)
    monkeypatch.setattr(blocks.subprocess, "run", child)
    positions = blocks._positions(tmp_path)
    assert not blocks._launch(args, tmp_path, 0, positions[0])
    assert not positions[0].exists()
    reading = "GPU-only, Card, driver, 0, 1"
    assert blocks._launch(args, tmp_path, 0, positions[0])
    reading = "GPU-other, Card, driver, 0, 1"
    assert not blocks._launch(args, tmp_path, 1, positions[1])
    assert not positions[1].exists()
    history = blocks._finished(tmp_path, "cuda")
    assert len(history) == 1 and history[0]["exit"] == -signal.SIGABRT
    assert len(list(tmp_path.glob("blocked-*.json"))) == 2
    with pytest.raises(ValueError, match="incomplete block"):
        blocks._summarize(tmp_path, "cuda")
    positions[2].mkdir()
    with pytest.raises(ValueError, match="interrupted or out-of-order"):
        blocks._finished(tmp_path, "cuda")


def test_modified_runtime_is_not_reused_on_resume(tmp_path: Path) -> None:
    folder = blocks._positions(tmp_path)[0]
    folder.mkdir(parents=True)
    runtime = folder / "runtime.json"
    runtime.write_text("{}")
    (folder / "trial.json").write_text(
        json.dumps(
            dict(
                index=0,
                case="A",
                device="cpu",
                exit=0,
                runtime_sha256=blocks.file_sha256(runtime),
            )
        )
    )
    runtime.write_text('{"sha256": {}}')
    with pytest.raises(ValueError, match="evidence changed"):
        blocks._finished(tmp_path, "cpu")
