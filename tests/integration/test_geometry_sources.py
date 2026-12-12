"""Verify that both observers identify the inputs used to build the live scene."""

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from mani_skill.asset_manager import AssetRecorder
from mani_skill.envs import make
from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.builders.records import MeshVisualRecord
from mani_skill.sim.newton.sim import NewtonSim
from mani_skill.vision.newton_source import NewtonSource


@pytest.mark.parametrize("backend", ["newton.mj_warp:cpu", "newton.steel:cpu"])
def test_retained_builder_edit_cannot_rewrite_scene_identity(backend: str) -> None:
    """A later builder edit must change neither imagery provenance nor asset history."""
    env = make("PickCube-v1", physics_backend=backend, num_envs=2)
    try:
        sim = env.scene.physics_sim
        compiled = sim.get_geometry_sources()
        (table,) = [
            p
            for p in compiled
            if p.instance == "table-workspace" and p.role == "visual"
        ]
        assert table.filename and Path(table.filename).name == "table.glb"
        with pytest.raises(FrozenInstanceError):
            type(table).__setattr__(table, "filename", "replacement.glb")
        assert len({(p.instance, p.link, p.role, p.part) for p in compiled}) == len(
            compiled
        )
        fingers = [
            p for p in compiled if "finger" in (p.link or "") and p.role == "visual"
        ]
        assert len(fingers) == 2
        assert (
            fingers[0].filename == fingers[1].filename
            and fingers[0].link != fingers[1].link
        )

        recorder = AssetRecorder(history=True)
        recorder.observe_environment(env, "panda", "table")
        before = env.capture_episode()
        builder = sim.actors[table.instance].builder
        mesh = builder.visual_records[0]
        assert isinstance(mesh, MeshVisualRecord)
        builder.visual_records[0] = replace(mesh, filename="unused.glb")
        builder.collision_records.clear()
        env.reset(seed=[43], env_idx=[1])
        env.restore_episode(before)
        assert sim.get_geometry_sources() == compiled
        source = NewtonSource(env)
        tables = [
            v
            for v in source.scene.visuals
            if v.origin and v.origin.instance == table.instance
        ]
        assert {v.world for v in tables} == {0, 1}
        for visual in tables:
            assert visual.origin and visual.origin.filename == table.filename
            assert visual.origin.part == table.part

        recorder.observe_environment(env, "panda", "table")
        run = recorder.run_record()
        assert len(run["events"]) == 2
        assert len(run["topologies"]) == 1
        assert (
            run["events"][0]["topology_sha256"] == run["events"][1]["topology_sha256"]
        )
        assert "unused.glb" not in str(run)
        env.reset(seed=11, reconfigure=True)
        with pytest.raises(RuntimeError, match="compiled scene"):
            sim.get_geometry_sources()
        assert not source.is_current(env)
        assert env.get_observation_clock()["scene_generation"] == 2
        assert env.scene.physics_sim.get_geometry_sources() == compiled
    finally:
        env.close()


def test_geometry_respects_enabled_roles_and_shared_worlds() -> None:
    """Excluded input records and mutable builders cannot add phantom sources."""
    sim = NewtonSim(num_envs=2, physics_device="cpu")
    try:
        scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
        shared = scene.create_actor_builder()
        shared.add_box_visual(half_size=(0.2, 0.2, 0.1))
        shared.build_shared_static("floor")
        collider = scene.create_actor_builder().set_name("object")
        collider.add_box_collision(half_size=(0.05, 0.05, 0.05))
        collider.add_box_visual(half_size=(0.05, 0.05, 0.05))
        sim.add_actor_builder(collider, build_render=False)
        shared.visual_records.clear()
        collider.collision_records.clear()
        with pytest.raises(RuntimeError, match="compiled scene"):
            sim.get_geometry_sources()
        sim.compile_physical_scene()
        parts = sim.get_geometry_sources()
        assert [(p.instance, p.role, p.worlds) for p in parts] == [
            ("floor", "visual", "shared"),
            ("object", "collision", "all"),
        ]
        assert all(p.part == 0 and p.filename is None for p in parts)
    finally:
        sim.close()
