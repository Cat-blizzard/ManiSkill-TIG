# Verifies MuJoCo's collision masks on Newton: two shapes collide only when the type of
# one shares a bit with the affinity of the other, for actors and articulations, for
# template shapes and for the scene-0 ground, in every environment.

from typing import Any

import numpy as np
import pytest

from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.builders.records import (
    BoxCollisionRecord,
    PlaneCollisionRecord,
    PoseRecord,
)
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

HALF = 0.05
"""Half size [m] of the dropped boxes."""
GROUND_Z = -2.0
PLATFORM_TOP = 0.0
REST_TOLERANCE = 5e-3
"""Distance [m] of a resting box from its support height: contact softness, well
below the 2 m between the platform and the ground."""

# name: (collision_type, collision_affinity, expected resting height of the centre)
BOXES: dict[str, tuple[int, int, float]] = {
    # Platform masks (2, 2): rests on it.
    "same_bits": (2, 2, PLATFORM_TOP + HALF),
    # Type 2 meets the platform's affinity 2; misses the ground (1, 1).
    "type_only": (2, 0, PLATFORM_TOP + HALF),
    # Default masks pass through the platform and land on the default ground.
    "default": (1, 1, GROUND_Z + HALF),
    # Affinity 1 meets the ground's type 1; misses the platform.
    "affinity_only": (0, 1, GROUND_Z + HALF),
}
FALLING = {"other_bits": (4, 4), "no_bits": (0, 0)}
"""Boxes that collide with neither platform nor ground."""


def _box(scene: ManiSkillScene, name: str, x: float, bits: tuple[int, int]) -> Any:
    builder = scene.create_actor_builder()
    builder.collision_records.append(
        BoxCollisionRecord(
            half_size=(HALF, HALF, HALF),
            collision_type=bits[0],
            collision_affinity=bits[1],
        )
    )
    builder.set_initial_pose(Pose([x, 0.0, 0.3]))
    return builder.build(name)


def test_collision_masks_decide_which_shapes_touch() -> None:
    sim = NewtonSim(num_envs=2, cfg=NewtonSimConfig(spacing=0.0))
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    ground = scene.create_actor_builder()
    ground.collision_records.append(
        PlaneCollisionRecord(pose=PoseRecord(position=(0.0, 0.0, GROUND_Z)))
    )
    ground.set_scene_idxs([0])
    ground.build_static("ground")
    platform = scene.create_actor_builder()
    platform.collision_records.append(
        BoxCollisionRecord(
            half_size=(5.0, 1.0, 0.1),
            pose=PoseRecord(position=(0.0, 0.0, PLATFORM_TOP - 0.1)),
            collision_type=2,
            collision_affinity=2,
        )
    )
    platform.build_static("platform")
    boxes = {
        name: _box(scene, name, 0.5 * index - 2.0, bits[:2])
        for index, (name, bits) in enumerate((BOXES | FALLING).items())
    }
    # An articulation root with the platform's masks rests on it like an actor.
    builder = scene.create_articulation_builder()
    root = builder.create_link_builder()
    root.set_name("root")
    root.collision_records.append(
        BoxCollisionRecord(
            half_size=(HALF, HALF, HALF), collision_type=2, collision_affinity=2
        )
    )
    builder.set_initial_pose(Pose([2.0, 0.0, 0.3]))
    articulation = builder.build("floating", fix_root_link=False)
    sim.compile_physical_scene()

    for _ in range(int(1.5 * sim.cfg.control_freq)):
        sim.control_step()

    for name, (_, _, height) in BOXES.items():
        z = boxes[name].pose.numpy()[:, 2]
        np.testing.assert_allclose(
            z, [height, height], atol=REST_TOLERANCE, err_msg=name
        )
    for name in FALLING:
        assert (boxes[name].pose.numpy()[:, 2] < GROUND_Z - 1.0).all(), name
    z = articulation.root_pose.numpy()[:, 2]
    np.testing.assert_allclose(z, [PLATFORM_TOP + HALF] * 2, atol=REST_TOLERANCE)
    sim.close()


@pytest.mark.parametrize(
    ("bits", "error"),
    [
        ((-1, 1), ValueError),
        ((1, 2**32), ValueError),
        ((1.0, 1), TypeError),
        ((True, 1), TypeError),
    ],
)
def test_collision_masks_are_32_bit_ints(bits: tuple[Any, Any], error: type) -> None:
    with pytest.raises(error):
        BoxCollisionRecord(collision_type=bits[0], collision_affinity=bits[1])
