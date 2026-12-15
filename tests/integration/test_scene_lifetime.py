"""Verify ownership and invalidation at scene replacement and exceptional close."""

import gc
import warnings
import weakref
from unittest.mock import Mock

import pytest

from mani_skill.envs import make
from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.base_sim import BaseSim
from mani_skill.sim.newton.sim import NewtonSim
from mani_skill.vision.newton_source import NewtonSource


@pytest.mark.parametrize("solver", ["mj_warp", "steel"])
def test_rebuild_retires_templates_without_touching_live_inputs(solver: str) -> None:
    """Keeping a stale link must not keep MS4's old mesh template bindings alive."""
    task = make("PickCube-v1", physics_backend=f"newton.{solver}:cpu")
    try:
        sim = task.scene.physics_sim
        table = sim.actors["table-workspace"]
        robot = sim.articulations["panda"]
        template = weakref.ref(robot.mb)
        old_source = NewtonSource(task)
        identities = sim.get_geometry_sources()
        task.reset(seed=83)
        assert robot.mb is template()
        assert old_source.is_current(task)
        task.reset(seed=83, reconfigure=True)
        assert not old_source.is_current(task)
        with pytest.raises(RuntimeError, match="closed"):
            old_source.read()
        with pytest.raises(RuntimeError, match="closed"):
            robot.get_qpos()
        with pytest.raises(RuntimeError, match="closed"):
            _ = robot.mb
        with pytest.raises(RuntimeError, match="closed"):
            _ = table.mb
        with pytest.raises(RuntimeError, match="compiled static"):
            table.static_shape_indices()
        assert robot.compiled.model_builder is None
        assert task.scene.physics_sim.get_geometry_sources() == identities
        assert task.scene.physics_sim.articulations["panda"].mb is not template()
        # Also cover stale user bindings that outlive the original scene.
        gc.collect()
        assert template() is None
    finally:
        task.close()


def test_mujoco_rebuild_releases_native_owners_without_cyclic_gc() -> None:
    """A callback stored on its owner must not pin old geometry or model buffers."""
    task = make("PickCube-v1", num_envs=2, physics_backend="newton.mj_warp:cpu")
    was_enabled = gc.isenabled()
    try:
        gc.disable()
        for _ in range(2):
            task.step(None)
            sim = task.scene.physics_sim
            assert isinstance(sim, NewtonSim)
            retired = {
                "template": weakref.ref(sim.articulations["panda"].mb),
                "model": weakref.ref(sim.model),
            }
            # Old spellings must still refer to the live canonical arrays.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*dof_passive_stiffness.*")
                namespace = getattr(sim.model, "mujoco", None)
                assert namespace is not None
                assert namespace.dof_passive_stiffness is sim.model.joint_stiffness
            task.reset(seed=83, reconfigure=True)
            assert not gc.isenabled()
            assert [key for key, ref in retired.items() if ref() is not None] == []
    finally:
        if was_enabled:
            gc.enable()
        task.close()


@pytest.mark.parametrize("rebuild", [False, True])
def test_viewer_failure_does_not_leak_or_retry_an_old_backend(
    monkeypatch: pytest.MonkeyPatch, rebuild: bool
) -> None:
    """Cleanup must finish before surfacing a viewer error, even during a reset."""
    task = make("PickCube-v1", physics_backend="newton.mj_warp:cpu")
    try:
        scene = task.scene
        native = scene.physics_sim
        close = Mock(wraps=scene.close)
        monkeypatch.setattr(scene, "close", close)
        viewer = Mock()
        viewer.close.side_effect = RuntimeError("viewer cleanup")
        monkeypatch.setattr(native, "_viewer", viewer)
        with pytest.raises(RuntimeError, match="viewer cleanup"):
            if rebuild:
                task.reset(reconfigure=True)
            else:
                task.close()
        task.close()
        close.assert_called_once_with()
        viewer.close.assert_called_once_with()
        assert not native.articulations and not native.actors
        assert not hasattr(native, "model")
        with pytest.raises(RuntimeError, match="closed"):
            task.get_observation_clock()
        task.reset(seed=29)
        assert task.get_observation_clock()["scene_generation"] == 2
        close.assert_called_once_with()
    finally:
        task.close()


def test_distinct_backends_release_independently() -> None:
    """Render teardown still runs after a separate physics backend fails."""
    physics = Mock(spec=BaseSim)
    render = Mock(spec=BaseSim)
    physics.close.side_effect = RuntimeError("physics cleanup")
    scene = ManiSkillScene(physics_sim=physics, render_sim=render)
    with pytest.raises(RuntimeError, match="physics cleanup"):
        scene.close()
    physics.close.assert_called_once_with()
    render.close.assert_called_once_with()
