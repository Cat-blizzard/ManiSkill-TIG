"""Check evidence provenance, device exclusion and cross-device verdicts without a GPU."""

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from tools.qa import devices, pickcube, run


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

    def telemetry(*args: object, **kwargs: object) -> str:
        """Return the current simulated device reading."""
        return row

    monkeypatch.setattr(run.subprocess, "check_output", telemetry)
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

    def simulate_git(cmd: str, *args: str) -> str:
        """Report a change in precisely one source check."""
        return "changed" if cmd == changed else ""

    monkeypatch.setattr(run, "git", simulate_git)
    with pytest.raises(ValueError, match="production"):
        run.matching_source("HEAD")


def test_cross_device_events(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve numerical evidence and block an isolated GPU success change."""
    monkeypatch.setattr(devices, "CASES", "A")

    for device in ("cpu", "cuda"):
        path = tmp_path / device / "A"
        path.mkdir(parents=True)
        np.save(path / "actions.npy", np.zeros((3, 2, 8)))
        count = len(pickcube.MODES[device])
        arrays: pickcube.Arrays = {
            key: np.zeros((count, 3, 2))
            for key in (
                *devices.CONTINUOUS,
                "clock",
                "elapsed",
                "terminated",
                "truncated",
                "success",
            )
        }
        arrays["state"] = np.zeros((count, 5, 2, 42), np.float32)
        if device == "cuda":
            arrays["state"][0, 1, 1, 0] = 0.25
            arrays["state"][-1, 4, 1, 18] = 1
            arrays["truncated"][2, 2, 0] = 1
            arrays["success"][0, 2, 0] = 1
        np.savez(path / "trajectory.npz", allow_pickle=False, **arrays)
        hashes = devices.evidence_files("A", path)
        (path / "runtime.json").write_text(
            json.dumps(
                dict(
                    device=device,
                    case="A",
                    seeds=devices.SEEDS,
                    sha256=hashes,
                    modes=pickcube.MODES[device],
                )
            )
        )
    report = devices.compare_devices(tmp_path / "cpu", tmp_path / "cuda")
    assert report["discrete_and_clock"] == "fail"
    assert report["cases"]["A"]["state"]["max_abs"] == 0.25
    assert report["cases"]["A"]["state"]["per_mode"]["original"][1] == 0.25
    assert report["cases"]["A"]["truncated"]["status"] == "fail"
    assert report["cases"]["A"]["is_grasped"]["per_mode"]["rebuilt"][4] == 1
    assert report["cases"]["A"]["is_grasped"]["status"] == "fail"
    assert report["cases"]["A"]["success"]["status"] == "fail"
    np.save(tmp_path / "cuda" / "A" / "actions.npy", np.ones((3, 2, 8)))
    with pytest.raises(ValueError, match="mismatched evidence"):
        devices.compare_devices(tmp_path / "cpu", tmp_path / "cuda")


def test_cpu_matrix_cannot_be_mistaken_for_full_integration(tmp_path: Path) -> None:
    args = Namespace(
        profile="integration", cpu_only=True, locked_deps=False, out=tmp_path
    )
    report = run.start(args)
    assert report["profile"] == "integration-cpu"
    assert any("CUDA" in gap for gap in report["uncovered"])
    args.cpu_only = False
    assert run.start(args)["profile"] == "integration"


@pytest.mark.parametrize(
    "flags", [["fast"], ["integration", "--revision", "HEAD", "--gpu", "2"]]
)
def test_cpu_matrix_rejects_ambiguous_flags(
    tmp_path: Path,
    flags: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "sys.argv", ["run", *flags, "--cpu-only", "--out", str(tmp_path)]
    )
    with pytest.raises(SystemExit) as error:
        run.main()
    assert error.value.code == 2 and "--cpu-only requires" in capsys.readouterr().err
