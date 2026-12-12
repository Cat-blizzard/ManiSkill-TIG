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
    np.savez_compressed(fixture, **archive)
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
