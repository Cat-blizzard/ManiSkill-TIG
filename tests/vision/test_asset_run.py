"""Optional joint-archive QA for asset readback, visual origins and the recording."""

from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from examples.vision.asset_run import record, verify
from examples.vision.inspect_run import export, pack_run
from mani_skill.envs import BaseEnv, make
from mani_skill.sim.core import Pose
from mani_skill.vision import Appearance, Camera, Intrinsics, look_at
from mani_skill.vision.env import VisionEnv
from mani_skill.vision.provenance import visual_manifest

api: Any = pytest.importorskip("mani_skill.asset_manager")


def test_asset_recording(tmp_path: Path) -> None:
    """Check direct construction, cross-link identities and decoded appearance replay."""
    original = tmp_path / "first"
    replay = tmp_path / "replay"
    run = record(original)
    first = original / "binding-1.json"
    repeat = record(replay, replay=first)
    assert run["run"] != repeat["run"]
    assert run["preflight"] == repeat["preflight"]
    assert [sample["time_s"] for sample in run["samples"]] == pytest.approx(
        [0, 0, 1 / 60, 5 / 240, 0, 0, 0]
    )
    assert run["samples"][2]["elapsed"] == [1, 1, 1]
    config = json.loads(first.read_text())
    visuals = config["visuals"]
    robots = [p for p in visuals["parts"] if p["semantic_class"] == "robot_link"]
    fingers = [p for p in robots if p["link"].endswith("finger")]
    assert len(fingers) == 6
    assert {p["instance"] for p in fingers} == {"panda"}
    assert len({p["segmentation_id"] for p in fingers}) == 2
    assert len({p["resource"]["sha256"] for p in fingers}) == 1
    assert all(p["resource"]["role"] == "visual_mesh" for p in robots)
    assert all(".stl" not in p["resource"]["path"] for p in robots)
    tables = [p for p in visuals["parts"] if p["instance"] == "table-workspace"]
    assert len(tables) == 3 and all(p["texture_bound"] for p in tables)
    decoded = visuals["meshes"][tables[0]["mesh"]]
    assert decoded["uv"]["shape"][1] == 2
    assert decoded["texture"]["shape"] == [2048, 2048, 4]
    cubes = [p for p in visuals["parts"] if p["instance"] == "cube"]
    assert len({tuple(p["base_color_srgb"]) for p in cubes}) == 3
    assert all(p["resource"] is None for p in cubes)
    assert str(tmp_path) not in json.dumps(visuals)
    for i in (0, 1, 5, 6):
        with (
            np.load(original / f"frame-{i}.npz", allow_pickle=False) as a,
            np.load(replay / f"frame-{i}.npz", allow_pickle=False) as b,
        ):
            for key in a.files:
                if key != "stamp":
                    np.testing.assert_array_equal(a[key], b[key])
    # The offline page should preserve every original value and the unselected row.
    html = tmp_path / "inspect.html"
    export([original], html)
    payload = (
        html.read_text("utf8")
        .split('<script id="recordings" type="application/json">', 1)[1]
        .split("</script>", 1)[0]
    )
    packed = json.loads(payload)[0]
    images = packed["frames"]
    assert images[1]["front"][1] == images[5]["front"][1]
    assert images[1]["front"][0] != images[5]["front"][0]
    for i, row in enumerate(images):
        with np.load(original / f"frame-{i}.npz", allow_pickle=False) as sample:
            for camera in ("front", "wrist"):
                for world, index in enumerate(row[camera]):
                    raw = zlib.decompress(base64.b64decode(packed["blobs"][index]))
                    geo = np.concatenate(
                        (
                            sample[f"{camera}_depth"][world],
                            sample[f"{camera}_pointcloud"][world],
                        ),
                        axis=-1,
                    )
                    assert raw == (
                        geo.astype("<f4").tobytes()
                        + sample[f"{camera}_segmentation"][world]
                        .astype("<i4")
                        .tobytes()
                        + sample[f"{camera}_rgb"][world].tobytes()
                    )
    # Foreign frames must be rejected even with their original, valid digest.
    path = original / "frame-0.npz"
    path.write_bytes((replay / path.name).read_bytes())
    run["samples"][0]["frame_sha256"] = repeat["samples"][0]["frame_sha256"]
    (original / "run.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match="metadata"):
        verify(original)
    with pytest.raises(ValueError, match="metadata"):
        pack_run(original)


def test_asset_construction_ownership(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed recorder validation and a failed camera adoption each have one owner."""
    for pass_recorder in (False, True):
        recorder = api.AssetRecorder()
        raw = make("PickCube-v1", physics_backend="newton.steel:cpu", obs_mode="none")
        close = Mock(wraps=raw.close)
        monkeypatch.setattr(raw, "close", close)
        if pass_recorder:
            checked = recorder.build_environment(
                Mock(return_value=raw), "panda", "table"
            )
            with pytest.raises(ValueError, match="camera"):
                VisionEnv(checked, ())
        else:
            with pytest.raises(api.AssetError):
                recorder.build_environment(Mock(return_value=raw), "panda")
        close.assert_called_once_with()


def _mesh_files(root: Path) -> None:
    """One source file, a material library and four distinct texel quadrants."""
    (root / "tile.obj").write_text(
        "mtllib tile.mtl\nusemtl tile\n"
        "v -0.095 -0.095 0\nv 0.095 -0.095 0\nv 0.095 0.095 0\nv -0.095 0.095 0\n"
        "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf 1/1 2/2 3/3\nf 1/1 3/3 4/4\n"
    )
    (root / "tile.mtl").write_text("newmtl tile\nKd 1 1 1\nmap_Kd quadrants.png\n")
    colors = np.array(
        [[[240, 8, 8], [8, 240, 8]], [[8, 8, 240], [240, 240, 8]]], np.uint8
    )
    Image.fromarray(colors.repeat(8, 0).repeat(8, 1)).save(root / "quadrants.png")


def test_multiple_meshes_per_actor(tmp_path: Path) -> None:
    """Verify repeated file reads across worlds, actors and parts of the same actor."""
    _mesh_files(tmp_path)
    spec = api.AssetSpec("demo/tile", "v1", "Textured tile", "model", "tile.obj")
    manager = api.AssetManager(api.AssetRegistry([spec], local_root=tmp_path))
    spec = manager.pin_local(spec.ref)
    manager = api.AssetManager(api.AssetRegistry([spec], local_root=tmp_path))
    (graph,) = manager.inspect(spec.ref)
    assert {f.path for f in graph.files} == {"tile.obj", "tile.mtl", "quadrants.png"}
    source = str(manager.resolve(spec.ref))

    class Tiles(BaseEnv):
        def _load_scene(self) -> None:
            for instance, y in (("north", 0.14), ("south", -0.14)):
                builder = self.scene.create_actor_builder()
                for name, x in (("left", -0.14), ("right", 0.14)):
                    builder.add_visual_from_file(
                        source, pose=Pose((x, y, 0)), name=name
                    )
                builder.build_static(instance)

    recorder = api.AssetRecorder(manager)
    env = recorder.build_environment(
        lambda: Tiles(num_envs=2, physics_backend="newton.mj_warp:cpu"), spec.ref
    )
    cam = Camera(
        "top",
        Intrinsics(101, 101, 150, 150, 50, 50),
        look_at((0, 0, 1), (0, 0, 0), (0, 1, 0)),
    )
    with VisionEnv(env, [cam], obs_mode="rgb+segmentation") as view:
        kwargs: dict[str, Any] = dict(
            roots={str(spec.ref): tmp_path}, classes={"north": "tile", "south": "tile"}
        )
        manifest = recorder.manifest()
        table = visual_manifest(
            view.visual_scene, Appearance(), assets=manifest, **kwargs
        )
        parts = table["parts"]
        assert len(parts) == 8
        assert {p["part_name"] for p in parts} == {"left", "right"}
        assert {p["part"] for p in parts} == {0, 1}
        assert len({p["mesh"] for p in parts}) == 1
        assert all(p["texture_bound"] for p in parts)
        frame = view.capture()["top"].numpy()
        for y, instance in ((29, "north"), (71, "south")):
            for x in (29, 71):
                assert np.all(
                    frame["segmentation"][:, y, x, 0] == view.labels[instance]
                )
                rgb = frame["rgb"][0]
                assert [
                    int(rgb[j, i].argmax())
                    for j, i in ((y - 7, x - 7), (y - 7, x + 7), (y + 7, x - 7))
                ] == [0, 1, 2]
        manifest["uses"][0]["builder_files"][0]["role"] = "collision_mesh"
        with pytest.raises(ValueError, match="no observed visual"):
            visual_manifest(view.visual_scene, Appearance(), assets=manifest, **kwargs)
    path = tmp_path / "assets.json"
    recorder.save(path)
    api.verify_manifest(path, manager=manager).require_match()
    (tmp_path / "quadrants.png").write_bytes(b"changed")
    assert not api.verify_manifest(path, manager=manager).ok


@pytest.mark.skipif(
    not hasattr(api.AssetRecorder, "environment"), reason="needs leased session API"
)
@pytest.mark.parametrize("solver", ["mj_warp", "steel"])
def test_leased_asset_session(
    solver: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the optional later phase-2 lease API with one explicit owner."""
    recorder = api.AssetRecorder(history=True)

    def native() -> BaseEnv:
        return make(
            "PickCube-v1",
            num_envs=2,
            obs_mode="none",
            physics_backend=f"newton.{solver}:cpu",
        )

    from mani_skill.vision.pick_cube import pick_cube_cameras

    def adopt(raw: BaseEnv) -> VisionEnv:
        return VisionEnv(raw, pick_cube_cameras(64, 48), close_on_init_error=False)

    def invalid(raw: BaseEnv) -> VisionEnv:
        return VisionEnv(raw, (), close_on_init_error=False)

    with recorder.environment(native, "panda", "table") as session:
        close = Mock(wraps=session.native.close)
        monkeypatch.setattr(session.native, "close", close)
        wrapped = session.bind(adopt)
        reset = session.reset(seed=13)[0]["sensor_data"]
        stepped = wrapped.step(None)[0]["sensor_data"]
        partial = session.reset(seed=47, env_idx=[1])[0]["sensor_data"]
        np.testing.assert_array_equal(
            partial["wrist"]["depth"][0], stepped["wrist"]["depth"][0]
        )
        assert session.generation == 0 and wrapped.binding_generation == 1
        rebuilt = session.reset(seed=13, reconfigure=True)[0]["sensor_data"]
        np.testing.assert_array_equal(
            rebuilt["wrist"]["depth"], reset["wrist"]["depth"]
        )
        assert session.generation == 1 and wrapped.binding_generation == 2
        session.checkpoint()
        output = tmp_path / "leased.json"
        recorder.save_run(output)
        api.verify_run(
            output, runtime_config=wrapped.get_runtime_config()
        ).require_match()
        session.close()
    close.assert_called_once_with()
    events = json.loads(output.read_text())["events"]
    assert [e["operation"] for e in events] == [
        "build",
        "bind",
        "reset",
        "reset",
        "reset",
        "checkpoint",
    ]
    assert events[3]["details"]["reset"]["worlds"] == [1]
    with recorder.environment(native, "panda", "table") as session:
        close = Mock(wraps=session.native.close)
        monkeypatch.setattr(session.native, "close", close)
        with pytest.raises(ValueError, match="camera"):
            session.bind(invalid)
    close.assert_called_once_with()
