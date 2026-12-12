"""Check evidence provenance, device exclusion and cross-device verdicts without a GPU."""

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from tools.qa import devices, run


def test_missing_probe_blocks_only_dependent_comparisons(tmp_path: Path) -> None:
    """A busy card cannot masquerade as a failed numerical comparison."""
    suite = run.Suite(
        Namespace(profile="integration", out=tmp_path / "run", locked_deps=False)
    )
    for case in "ABCD":
        folder = suite.out / "cpu" / case
        folder.mkdir(parents=True)
        (folder / "runtime.json").write_text("{}")
    assert not suite.missing_probes("cpu-compare", ["cpu"])
    assert suite.missing_probes("devices", ["cpu", "cuda"])
    assert suite.report["stages"]["devices"]["status"] == "blocked"
    assert "cuda/D/runtime.json" in (suite.out / "devices.log").read_text()


def test_shared_lock_and_occupancy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject a second process, a busy device and invalid telemetry."""
    row = "uuid, card, driver, 600, 0"
    monkeypatch.setattr(run.subprocess, "check_output", lambda *a, **kw: row)
    with run.reserved(0, tmp_path, {}), pytest.raises(BlockingIOError):
        with run.reserved(0, tmp_path, {}):
            pytest.fail("double reservation")
    for values in ("1100, 0", "600, 20", "N/A, 0"):
        row = f"uuid, card, driver, {values}"
        with pytest.raises((ValueError, RuntimeError)), run.reserved(0, tmp_path, {}):
            pytest.fail("unsafe reservation")


@pytest.mark.parametrize("changed", ["diff", "status"])
def test_matching_sources(changed: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """An untracked production module and a modified tracked file both invalidate reuse."""
    monkeypatch.setattr(
        run, "git", lambda cmd, *args: "changed" if cmd == changed else ""
    )
    with pytest.raises(ValueError, match="production"):
        run.matching_source("HEAD")


def test_cross_device_events(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve numerical evidence and block an isolated GPU success change."""
    monkeypatch.setattr(devices, "CASES", "A")
    monkeypatch.setattr(devices, "_files", lambda case, folder: {})
    for device in ("cpu", "cuda"):
        path = tmp_path / device / "A"
        path.mkdir(parents=True)
        (path / "runtime.json").write_text(
            json.dumps(dict(device=device, case="A", seeds=devices.SEEDS, sha256={}))
        )
        np.save(path / "actions.npy", np.zeros((3, 2, 8)))
        arrays = {
            key: np.zeros((3, 3, 2))
            for key in (
                *devices.CONTINUOUS,
                "clock",
                "elapsed",
                "terminated",
                "truncated",
                "success",
            )
        }
        if device == "cuda":
            arrays["state"][0, 1, 1] = 0.25
            arrays["success"][0, 2, 0] = 1
        np.savez(path / "trajectory.npz", **arrays)
    report = devices.compare_devices(tmp_path / "cpu", tmp_path / "cuda")
    assert report["discrete_and_clock"] == "fail"
    assert report["cases"]["A"]["state"]["max_abs"] == 0.25
    assert report["cases"]["A"]["success"]["status"] == "fail"
