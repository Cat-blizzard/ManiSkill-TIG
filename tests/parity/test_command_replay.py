"""Integrity and numerical contracts for fixed PickCube command experiments."""

import hashlib
import json
from argparse import Namespace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from benchmarks.replay_commands import replay
from benchmarks.scenes.pick_commands import Commands
from mani_skill.envs import make


def _archive(path: Path, **values: np.ndarray) -> str:
    np.savez_compressed(path, allow_pickle=False, **values)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_archive_requires_consistent_measured_targets(tmp_path: Path):
    obs = np.zeros((4, 2, 42), np.float32)
    action = np.zeros((3, 2, 8), np.float32)
    target = np.zeros((3, 2, 9), np.float32)
    path = tmp_path / "commands.npz"

    def save():
        return _archive(path, obs=obs, action=action, target=target)

    with pytest.raises(ValueError, match="finger"):
        Commands.load(path, save())
    target[:, :, 7:] = 0.015
    sha = save()
    commands = Commands.load(path, sha)
    for ids in ([], [-1], [0, 1, 0], [2]):
        with pytest.raises(ValueError):
            commands.select(ids)
    target[1, 0, 1] = 0.015
    changed = save()
    with pytest.raises(ValueError, match="sha256"):
        Commands.load(path, sha)
    with pytest.raises(ValueError, match="arm"):
        Commands.load(path, changed)


@pytest.mark.parametrize("solver", ["mj_warp", "steel"])
def test_direct_solver_and_public_control_match_on_a_frozen_prefix(
    tmp_path: Path, solver: str
):
    source = make(
        "PickCube-v1",
        physics_backend=f"newton.{solver}:cpu",
        num_envs=2,
        control_mode="pd_joint_delta_pos",
    )
    path = tmp_path / "commands.npz"
    try:
        assert source.agent is not None
        first, _ = source.reset(seed=334)
        obs = [first]
        actions = (
            np.random.default_rng(7).uniform(-0.1, 0.1, (3, 2, 8)).astype(np.float32)
        )
        targets: list[np.ndarray] = []
        for action in actions:
            obs.append(source.step(action)[0])
            targets.append(
                cast(np.ndarray, source.agent.robot.get_drive_targets().numpy()).copy()
            )
        sha = _archive(
            path, obs=np.stack(obs), action=actions, target=np.stack(targets)
        )
    finally:
        source.close()
    traces: dict[str, dict[str, np.ndarray]] = {}
    records: list[dict[str, Any]] = []
    for impl, mode in (("direct", "target"), ("eager", "target"), ("eager", "delta")):
        out = tmp_path / (impl + mode)
        replay(
            Namespace(
                trace=path,
                sha256=sha,
                worlds=[1, 0],
                steps=None,
                device="cpu",
                mode=mode,
                execution=impl,
                sim_freq=240,
                solver=solver,
                steel_rows=512 if solver == "steel" else None,
                integrator="implicitfast" if solver == "mj_warp" else None,
                refresh=False,
                out=out,
            )
        )
        with np.load(out / "samples.npz", allow_pickle=False) as data:
            traces[impl + mode] = {k: data[k] for k in data.files}
        cfg = json.loads((out / "result.json").read_text())
        records.append(cfg)
        assert cfg["steps"] == 3 and cfg["worlds"] == [1, 0]
        if solver == "steel":
            assert (
                cfg["runtime"]["simulation"]["compiled"]["articulation_constraint_max"]
                == 512
            )
        if mode == "target":
            assert cfg["target_sha256"] == cfg["applied_target_sha256"]
    for key in (
        "model_array_sha256",
        "initial_state_sha256",
        "start_sha256",
        "action_sha256",
        "target_sha256",
        "urdf_sha256",
    ):
        assert records[0][key] == records[1][key] == records[2][key]
    direct = traces["directtarget"]
    assert direct["normal_impulse"].shape == (12, 2, 3)
    for key in (
        "cube",
        "velocity",
        "tcp",
        "qpos",
        "qvel",
        "relative",
        "rows",
        "solver_dist",
        "forces",
        "normal_impulse",
        "gap",
        "finger_gap",
    ):
        if key == "solver_dist" and solver == "steel":
            assert np.isnan(traces["eagertarget"][key]).all()
            assert np.isfinite(direct[key][-1, :, 0]).all()
            continue
        np.testing.assert_allclose(
            direct[key][3::4], traces["eagertarget"][key], atol=1e-5
        )
    if solver == "steel":
        np.testing.assert_allclose(
            direct["normal_impulse"][-1, :, 0] * 240,
            direct["forces"][-1, :, 0, 2],
            atol=1e-5,
        )
    np.testing.assert_allclose(
        traces["eagerdelta"]["drive"], np.stack(targets)[:, ::-1], atol=1e-5
    )
