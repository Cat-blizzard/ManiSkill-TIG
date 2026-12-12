"""Source and output integrity for the frozen Panda replay commands."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from benchmarks.common.ms3 import sha256
from benchmarks.ms3.replay_input import read_recording
from benchmarks.scenes import physical_replay as replay


@pytest.mark.parametrize(
    "task,filename",
    [
        ("StackCube-v1", "stackcube_100hz.npz"),
        ("PushCube-v1", "pullcube_240hz.npz"),
    ],
)
def test_rejects_wrong_clock_or_task_even_after_renaming(
    tmp_path: Path, task: str, filename: str
) -> None:
    source = tmp_path / "input.npz"
    source.write_bytes((replay.REFERENCE / filename).read_bytes())
    with pytest.raises(ValueError, match="does not match"):
        replay.recording_inputs(task, source, seeds=[0])


def test_holdout_checks_template_digest_and_full_seed_order(tmp_path: Path) -> None:
    archive, template = read_recording(replay.REFERENCE / "pushcube_240hz.npz")
    archive["objects0"][0, 0, 0] += 0.002
    fixture = tmp_path / "pushcube-holdout.npz"
    np.savez_compressed(fixture, allow_pickle=False, **archive)
    with pytest.raises(ValueError, match="missing"):
        replay.recording_inputs("PushCube-v1", fixture)

    manifest = tmp_path / "manifest.json"
    layout = {
        "template_sha256": template,
        "fixture_sha256": sha256(fixture),
        "seeds": archive["seeds"].tolist(),
    }
    manifest.write_text(json.dumps({"pushcube": layout}))
    recording, data, digest = replay.recording_inputs("PushCube-v1", fixture, [1, 0])
    np.testing.assert_array_equal(data.seeds, [1, 0])
    np.testing.assert_array_equal(data.objects0, archive["objects0"][[1, 0]])
    commands = tmp_path / "commands.npz"
    replay.write_commands(commands, recording, digest, data.seeds, data.actions)
    _, base, frozen, _ = replay.read_commands(commands, fixture)
    np.testing.assert_array_equal(base.seeds, [1, 0])
    np.testing.assert_array_equal(frozen.actions[1], data.actions[1])

    for invalid in (
        {"template_sha256": sha256(replay.REFERENCE / "pushcube_100hz.npz")},
        {"fixture_sha256": template},
        {"seeds": [1, 0]},
    ):
        manifest.write_text(json.dumps({"pushcube": {**layout, **invalid}}))
        with pytest.raises(ValueError, match="does not match"):
            replay.read_commands(commands, fixture)


@pytest.mark.parametrize("hardlink", [False, True])
def test_report_cannot_overwrite_implicit_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hardlink: bool
) -> None:
    reference = tmp_path / "tasks"
    reference.mkdir()
    source = reference / "stackcube_240hz.npz"
    source.write_bytes(b"original")
    monkeypatch.setattr(replay, "REFERENCE", reference)
    output = source
    if hardlink:
        output = tmp_path / "alias.json"
        output.hardlink_to(source)
    monkeypatch.setattr(
        sys,
        "argv",
        ["physical_replay", "--commands", "commands.npz", "--output", str(output)],
    )
    with pytest.raises(SystemExit) as failure:
        replay.main()
    assert failure.value.code == 2
    assert source.read_bytes() == b"original"


def test_replay_uses_local_config_and_reports_compiled_values(tmp_path: Path):
    import newton

    from benchmarks.scenes import tasks
    from mani_skill.sim.newton.sim import NewtonSimConfig

    stock = newton.solvers.SolverMuJoCo
    rec, base, digest = replay.recording_inputs("PushCube-v1", seeds=[2])
    path = tmp_path / "actions.npz"
    replay.write_commands(path, rec, digest, base.seeds, [base.actions[0][:2]])
    report = replay.replay_commands(path, "cpu")
    assert newton.solvers.SolverMuJoCo is stock
    assert NewtonSimConfig().integrator == "implicitfast"
    for name, rows in report["runs"].items():
        result = rows["revised"]
        runtime = result["runtime"]
        assert runtime["env_id"] is None
        assert runtime["task_class"] == "ParityEnv"
        assert runtime["simulation"]["compiled"]["integrator"] == name
        assert runtime["simulation"]["config"]["integrator"] == name
        assert result["compiled_integrator"] == replay.INTEGRATORS[name]
        assert runtime["simulation"]["collision_refresh_hz"] == 60
        assert (
            runtime["simulation"]["iteration_flags_since_compile"]["world_steps"] == 8
        )
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError, match="integrator"):
        replay.replay_commands(path, "cpu", integrators=["discrete", "discrete"])
    with pytest.raises(ValueError, match="integrator"):
        replay.replay_config(rec, integrator="unknown")
    with pytest.raises(ValueError, match="duplicate replay"):
        tasks.run_ms4(rec, base, "cpu", [tasks.ReplayRun("a")] * 2)


def test_replay_rejects_malformed_commands(tmp_path: Path):
    rec, base, digest = replay.recording_inputs("PushCube-v1", seeds=[2, 4])
    path = tmp_path / "actions.npz"
    replay.write_commands(path, rec, digest, base.seeds, [a[:2] for a in base.actions])
    with np.load(path, allow_pickle=False) as data:
        saved = dict(data)
    for key, value in [
        ("commands", np.array(42.0)),
        ("commands", saved["commands"].astype(complex)),
        ("offsets", np.array([0, 2**64 - 1, 4], np.uint64)),
    ]:
        np.savez(path, allow_pickle=False, **{**saved, key: value})
        with pytest.raises(ValueError, match="Malformed"):
            replay.read_commands(path)


def test_replayed_steel_row_override_is_explicit_and_verified(tmp_path: Path):
    rec, base, digest = replay.recording_inputs("PushCube-v1", seeds=[2])
    path = tmp_path / "actions.npz"
    replay.write_commands(path, rec, digest, base.seeds, [base.actions[0][:2]])
    with pytest.raises(ValueError, match="requires include_steel"):
        replay.replay_commands(path, "cpu", steel_rows=512)
    with pytest.raises(ValueError, match="positive integer"):
        replay.replay_commands(path, "cpu", include_steel=True, steel_rows=0)
    report = replay.replay_commands(
        path, "cpu", integrators=["discrete"], include_steel=True, steel_rows=512
    )
    result = report["runs"]["steel"]["revised"]
    assert result["compiled_integrator"] is None
    assert (
        result["runtime"]["simulation"]["compiled"]["articulation_constraint_max"]
        == 512
    )
