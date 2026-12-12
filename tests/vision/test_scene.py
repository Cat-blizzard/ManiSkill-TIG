"""Check render ownership, packed transforms and state-only isolation on CPU."""

import subprocess
import sys
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from mani_skill.envs import make
from mani_skill.vision import Scene, SceneFrame, SensorSuite
from mani_skill.vision.newton_source import NewtonSource
from mani_skill.vision.scene import Body, Mesh, Visual


def test_state_import_excludes_vision() -> None:
    """Use a fresh interpreter so other tests cannot hide eager imports."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from mani_skill.envs import make; "
            "assert not any(n.startswith('mani_skill.vision') for n in sys.modules)",
        ],
        check=True,
    )


class Clock:
    """Record the exact source sample shared by the sensors in this test."""

    def __init__(self) -> None:
        """Start with no calls to close."""
        self.closed = 0

    def capture(self, frame: SceneFrame) -> tuple[int, float]:
        """Return the frame identity and time."""
        return id(frame), frame.time

    def close(self) -> None:
        """Count shutdown calls."""
        self.closed += 1


def test_pickcube_read_only_binding() -> None:
    """Verify visual membership, shared assets, updated poses and invalidation."""
    env = make("PickCube-v1", num_envs=2, physics_backend="newton.mj_warp:cpu")
    try:
        observations = env.get_obs()
        assert isinstance(observations, np.ndarray)
        before = observations.copy()
        source = NewtonSource(env)
        scene = source.scene
        assert scene.worlds == 2
        assert len([v for v in scene.visuals if v.name == "cube"]) == 2
        assert [v.world for v in scene.visuals if v.name == "plane"] == [-1]
        assert len(set(scene.labels.values())) == len(scene.labels)
        assert min(scene.labels.values()) == 1
        tables = [v.mesh for v in scene.visuals if v.name == "table-workspace"]
        assert tables[0] is not None and tables[0] is tables[1]
        assert tables[0].texture is not None and not tables[0].vertices.flags.writeable
        rows = scene.mounts("panda/panda_hand")
        assert [scene.bodies[int(i)].world for i in rows] == [0, 1]
        np.testing.assert_array_equal(before, env.get_obs())
        clocks = {"a": Clock(), "b": Clock()}
        with SensorSuite(source, clocks) as sensors:
            readings = sensors.capture()
            assert readings["a"] == readings["b"]
            assert readings["a"][1] == 0.0
            poses: Any = source.read().body_poses
            prior = poses.numpy()[rows].copy()
            env.reset(env_idx=[1], seed=15)
            poses = source.read().body_poses
            current = poses.numpy()[rows]
            np.testing.assert_array_equal(prior[0], current[0])
            assert not np.array_equal(prior[1], current[1])
            assert sensors.capture()["a"][1] == 0.0
            env.step(None)
            assert sensors.capture()["a"][1] == pytest.approx(1 / 60)
        sensors.close()
        assert [s.closed for s in clocks.values()] == [1, 1]
        with pytest.raises(RuntimeError, match="closed"):
            sensors.capture()
        env.reset(reconfigure=True)
        with pytest.raises(RuntimeError, match="reconfigured"):
            source.read()
    finally:
        env.close()
    with pytest.raises(ValueError, match="open"):
        NewtonSource(env)


def test_ragged_world_membership() -> None:
    """Resolve mounts by name in differently sized worlds and reject foreign references."""
    bodies = (Body(0, "root"), Body(0, "wrist"), Body(1, "wrist"))
    scene = Scene(2, bodies, (), 0)
    np.testing.assert_array_equal(scene.mounts("wrist"), [1, 2])
    np.testing.assert_array_equal(scene.mounts(None), [-1, -1])
    with pytest.raises(ValueError, match="every world"):
        scene.mounts("root")
    with pytest.raises(ValueError, match="ambiguous"):
        Scene(2, bodies + (bodies[1],), (), 0).mounts("wrist")
    foreign = Visual(0, "box", "box", (1, 2, 3), (1, 0, 0), 0, parent=2)
    with pytest.raises(ValueError, match="different world"):
        Scene(2, bodies, (foreign,), 1)


def test_invalid_geometry_never_reaches_device() -> None:
    """Own vertex data and check all local indices, attributes and scales on the host."""
    vertices = np.eye(3, dtype=np.float32)
    indices = np.array([[0, 1, 2]], np.int32)
    mesh = Mesh(vertices, indices)
    vertices[1] = 0
    indices[0, 0] = 50
    np.testing.assert_array_equal(mesh.vertices, np.eye(3))
    np.testing.assert_array_equal(mesh.indices, [0, 1, 2])
    assert not mesh.vertices.flags.writeable and not mesh.indices.flags.writeable
    with pytest.raises(ValueError, match="indices"):
        replace(mesh, indices=indices)
    with pytest.raises(ValueError, match="indices"):
        replace(mesh, indices=np.array([1, 2], np.int32))
    with pytest.raises(ValueError, match="uvs"):
        replace(mesh, uvs=np.empty((2, 2), np.float32))
    with pytest.raises(ValueError, match="vertices"):
        replace(mesh, vertices=np.full((3, 3), np.nan, np.float32))
    item = Visual(0, "a", "mesh", (1, 1, 1), (0.3, 0.5, 0.7), 0, mesh=mesh)
    with pytest.raises(ValueError, match="triangle"):
        replace(item, mesh=None)
    with pytest.raises(ValueError, match="scale"):
        replace(item, scale=(1, 1, 0))
    with pytest.raises(ValueError, match="sRGB"):
        replace(item, color=(0.1, np.nan, 0.5))
    with pytest.raises(ValueError, match="Warp"):
        poses: Any = np.zeros((0, 7), np.float32)
        SceneFrame(Scene(1, (), (), 0), poses, poses, 0.0)
