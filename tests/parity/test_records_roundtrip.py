"""The benchmark scene export: builder records survive a JSON round trip unchanged."""

import json
from typing import Any

from benchmarks.common.records_io import actor_to_json, articulation_to_json, from_json
from mani_skill.agents.robots.panda.panda import Panda
from mani_skill.sim.core.builders.actor import ActorBuilder
from mani_skill.sim.core.builders.records import PhysicalMaterialRecord
from mani_skill.sim.core.loaders.urdf import URDFLoader
from mani_skill.sim.core.pose import Pose


def _round_trip(data: dict[str, Any]) -> Any:
    return from_json(json.loads(json.dumps(data, allow_nan=False)))


def test_actor_records_round_trip() -> None:
    material = PhysicalMaterialRecord(
        static_friction=0.7, dynamic_friction=0.5, restitution=0.1
    )
    builder = ActorBuilder()
    builder.add_box_collision(
        pose=Pose((0.1, 0.0, 0.0)), half_size=(0.1, 0.2, 0.3), material=material
    )
    builder.add_sphere_collision(radius=0.05, density=500.0)
    builder.add_capsule_collision(
        pose=Pose(q=(0.0, 0.0, 0.7071068, 0.7071068)), radius=0.02, half_length=0.1
    )
    builder.add_cylinder_collision(radius=0.03, half_length=0.04)
    builder.set_mass_and_inertia(
        2.0, Pose((0.0, 0.0, 0.01)), inertia=(0.01, 0.02, 0.03)
    )
    builder.set_initial_pose(Pose((1.0, 2.0, 3.0)))
    builder.set_name("probe")
    data = actor_to_json(builder)
    back = _round_trip(data)
    assert back["name"] == "probe"
    assert back["body_type"] == "dynamic"
    assert back["initial_pose"] == builder.initial_pose
    assert back["mass_properties"] == builder.mass_properties
    assert list(back["collisions"]) == builder.collision_records


def test_urdf_articulation_records_round_trip() -> None:
    urdf_path = Panda.urdf_path
    assert urdf_path is not None
    builder = URDFLoader().load_file_as_articulation_builder(urdf_path)
    back = _round_trip(articulation_to_json(builder))
    assert len(back["links"]) == len(builder.link_builders)
    for link, data in zip(builder.link_builders, back["links"], strict=True):
        assert data["name"] == link.link_name
        assert data["parent"] == (None if link.parent is None else link.parent.index)
        assert data["joint"] == link.joint_record
        assert list(data["collisions"]) == link.collision_records
        assert data["mass_properties"] == link.mass_properties
        assert data["disable_gravity"] == link.disable_gravity
    assert list(back["mimic_joints"]) == builder.mimic_joint_records
