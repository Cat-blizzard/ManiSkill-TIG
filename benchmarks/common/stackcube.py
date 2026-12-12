"""Shared initialization and finger contact measurements for StackCube probes."""

from typing import Any

import numpy as np
import warp as wp
from numpy.typing import NDArray

from benchmarks.common.solver_probe import contact_hashes
from benchmarks.scenes import tasks
from benchmarks.scenes.env import ParityEnv
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.contact_query import pairwise_contact_forces

Array = NDArray[Any]


def set_initial_state(env: ParityEnv, data: tasks.Solutions) -> None:
    """Set the recorded Panda and object states before the first control."""
    n = len(data.seeds)
    assert env.agent is not None
    env.agent.reset(data.qpos0.astype(np.float32))
    warp: Any = wp
    still = warp.zeros(n, dtype=warp.vec3f, device="cpu")
    for i, name in enumerate(tasks.OBJECTS["StackCube-v1"]):
        pose = tasks.xyzw(data.objects0[:, i].astype(np.float64))
        actor = env.parity_actors[name]
        actor.set_pose(Pose(pose[:, :3], q=pose[:, 3:]))
        actor.linear_velocity = still
        actor.angular_velocity = still


def finger_contacts(
    sim: Any, solver: Any, cube: Any, fingers: list[Any]
) -> tuple[tuple[str, str], dict[str, Array]]:
    """Separate collision witnesses, active constraints and actual finger forces."""
    d = solver.mjw_data
    n = int(d.nacon.numpy()[0])
    if not 0 <= n <= d.naconmax:
        raise RuntimeError("MuJoCo Warp contact overflow")
    fields: dict[str, Array] = {
        key: getattr(d.contact, key).numpy()[:n]
        for key in (
            "worldid",
            "geom",
            "dist",
            "pos",
            "frame",
            "includemargin",
            "dim",
            "friction",
            "solref",
            "solreffriction",
            "solimp",
        )
    }
    worlds, geom = fields["worldid"], fields["geom"]
    mapping: Array = solver.mjc_geom_to_newton_shape.numpy()
    if (geom < 0).any() or len(mapping) not in (1, sim.num_envs):
        raise RuntimeError("expected rigid geometries in a replicated scene")
    shapes = mapping[worlds[:, None] % len(mapping), geom]
    if (shapes < 0).any():
        raise RuntimeError("contact references a missing shape")
    bodies = sim.model.shape_body.numpy()[shapes]
    active = d.contact.efc_address.numpy()[:n, 0] >= 0
    counts = np.zeros((sim.num_envs, 2), dtype=np.int32)
    constrained = np.zeros_like(counts)
    penetration = np.zeros_like(counts, dtype=np.float64)
    forces: list[Array] = []
    cube_ids = sim._contact_bodies(cube)
    target = cube_ids[0].numpy()[worlds, cube_ids[1]]
    for i, finger in enumerate(fingers):
        ids = sim._contact_bodies(finger)
        link = ids[0].numpy()[worlds, ids[1]]
        pair = ((bodies[:, 0] == link) & (bodies[:, 1] == target)) | (
            (bodies[:, 1] == link) & (bodies[:, 0] == target)
        )
        np.add.at(counts[:, i], worlds[pair], 1)
        np.add.at(constrained[:, i], worlds[pair & active], 1)
        np.maximum.at(penetration[:, i], worlds[pair], -fields["dist"][pair])
        forces.append(
            pairwise_contact_forces(
                solver, sim.model.shape_body, ids, cube_ids, sim.num_envs
            )
        )
    return contact_hashes(list(fields.values())), {
        "witness_count": counts,
        "active_count": constrained,
        "penetration_m": penetration,
        "force_on_finger_world_N": np.stack(forces, axis=1),
    }
