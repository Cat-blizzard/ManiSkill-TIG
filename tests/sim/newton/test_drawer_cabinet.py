# Verifies a generated drawer cabinet loaded from URDF: a joint force pulls the drawer
# open and pushes it shut along the axis the URDF defines, in 1 and 1024 environments.

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import warp as wp

from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.entities.articulation import Articulation
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

Array = np.ndarray[Any, Any]

DENSITY = 600.0
"""Wood, kg/m^3."""
DAMPING = 20.0
"""Slide damping, N s/m."""
FORCE = 10.0
"""Joint force that pulls (+) and pushes (-) the drawer, N."""
PHASE_SECONDS = 1.5
STROKE = 0.30
OFF_AXIS_TOLERANCE = 1e-3
LIMIT_TOLERANCE = 1e-3
"""The drawer must come at least this close to each limit."""
ROOT_POSITION = (0.6, -0.3, 0.2)
ROOT_YAW = math.radians(30.0)


@dataclass(frozen=True)
class DrawerCabinet:
    """A generated cabinet and the values the simulation is checked against."""

    urdf: str
    drawer_mass: float
    handle_in_drawer: Array
    """Handle center in the drawer link frame."""
    axis_in_cabinet: Array
    """Unit slide direction in the cabinet link frame."""


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> Array:
    """URDF fixed-axis roll-pitch-yaw: Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _box_link(name: str, boxes: list[tuple[Array, Array]]) -> tuple[str, float]:
    """Return a URDF link of boxes ``(size, center)`` with its exact inertia, and its
    mass."""
    masses = [DENSITY * float(np.prod(size)) for size, _ in boxes]
    mass = sum(masses)
    com: Array = np.sum([m * c for m, (_, c) in zip(masses, boxes)], axis=0) / mass
    inertia = np.zeros((3, 3))
    for m, (size, center) in zip(masses, boxes):
        a, b, c = size
        inertia += np.diag(
            [
                m * (b * b + c * c) / 12,
                m * (a * a + c * c) / 12,
                m * (a * a + b * b) / 12,
            ]
        )
        r = center - com
        inertia += m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    collisions = "".join(
        f'<collision><origin xyz="{c[0]:.9g} {c[1]:.9g} {c[2]:.9g}"/>'
        f'<geometry><box size="{s[0]:.9g} {s[1]:.9g} {s[2]:.9g}"/></geometry>'
        "</collision>"
        for s, c in boxes
    )
    link = (
        f'<link name="{name}"><inertial>'
        f'<origin xyz="{com[0]:.12g} {com[1]:.12g} {com[2]:.12g}"/>'
        f'<mass value="{mass:.12g}"/>'
        f'<inertia ixx="{inertia[0, 0]:.12g}" iyy="{inertia[1, 1]:.12g}" '
        f'izz="{inertia[2, 2]:.12g}" ixy="{inertia[0, 1]:.12g}" '
        f'ixz="{inertia[0, 2]:.12g}" iyz="{inertia[1, 2]:.12g}"/>'
        f"</inertial>{collisions}</link>"
    )
    return link, mass


def drawer_cabinet() -> DrawerCabinet:
    """Generate the cabinet: a fixed carcass of five panels and a drawer of five panels
    and a handle on a prismatic joint.

    The joint origin is rotated a quarter turn about z and the URDF axis is ``0 -1 0``,
    so the drawer slides along the cabinet's +x (its front) only if the loader applies
    both correctly.
    """
    # Carcass, cabinet frame: front at +x.
    depth, width, height, wall = 0.40, 0.40, 0.16, 0.02
    v = np.array
    carcass = [
        (v([depth, width, wall]), v([0.0, 0.0, -(height - wall) / 2])),
        (v([depth, width, wall]), v([0.0, 0.0, (height - wall) / 2])),
        (v([depth, wall, height - 2 * wall]), v([0.0, -(width - wall) / 2, 0.0])),
        (v([depth, wall, height - 2 * wall]), v([0.0, (width - wall) / 2, 0.0])),
        (
            v([wall, width - 2 * wall, height - 2 * wall]),
            v([-(depth - wall) / 2, 0, 0]),
        ),
    ]
    # Drawer, drawer frame: front at -y.
    d_width, d_depth, d_height, t = 0.34, 0.34, 0.10, 0.008
    handle = v([0.0, -d_depth / 2 - 0.01, 0.0])
    drawer = [
        (v([d_width, d_depth, t]), v([0.0, 0.0, -(d_height - t) / 2])),
        (v([d_width, t, d_height - t]), v([0.0, -(d_depth - t) / 2, t / 2])),
        (v([d_width, t, d_height - t]), v([0.0, (d_depth - t) / 2, t / 2])),
        (v([t, d_depth - 2 * t, d_height - t]), v([-(d_width - t) / 2, 0.0, t / 2])),
        (v([t, d_depth - 2 * t, d_height - t]), v([(d_width - t) / 2, 0.0, t / 2])),
        (v([0.12, 0.02, 0.02]), handle),
    ]
    carcass_link, _ = _box_link("carcass", carcass)
    drawer_link, drawer_mass = _box_link("drawer", drawer)
    # Closed: the drawer front is flush with the carcass front.
    origin_xyz = (depth / 2 - d_depth / 2, 0.0, 0.0)
    origin_rpy = (0.0, 0.0, math.pi / 2)
    axis = (0.0, -1.0, 0.0)
    joint = (
        '<joint name="slide" type="prismatic">'
        '<parent link="carcass"/><child link="drawer"/>'
        f'<origin xyz="{origin_xyz[0]:.9g} {origin_xyz[1]:.9g} {origin_xyz[2]:.9g}" '
        f'rpy="{origin_rpy[0]:.12g} {origin_rpy[1]:.12g} {origin_rpy[2]:.12g}"/>'
        f'<axis xyz="{axis[0]:g} {axis[1]:g} {axis[2]:g}"/>'
        f'<limit lower="0" upper="{STROKE:g}" effort="100" velocity="10"/>'
        f'<dynamics damping="{DAMPING:g}"/></joint>'
    )
    urdf = f'<robot name="drawer_cabinet">{carcass_link}{drawer_link}{joint}</robot>\n'
    return DrawerCabinet(
        urdf=urdf,
        drawer_mass=drawer_mass,
        handle_in_drawer=handle,
        axis_in_cabinet=_rpy_matrix(*origin_rpy) @ np.array(axis),
    )


def _rotate(q: Array, v: Array) -> Array:
    """Rotate vectors by ``xyzw`` quaternions, row by row."""
    xyz, w = q[:, :3], q[:, 3:4]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def _build(
    tmp_path: Path, num_envs: int, device: str | None
) -> tuple[NewtonSim, Articulation, DrawerCabinet]:
    cabinet = drawer_cabinet()
    path = tmp_path / "drawer_cabinet.urdf"
    path.write_bytes(cabinet.urdf.encode("utf-8"))
    sim = NewtonSim(
        num_envs=num_envs, cfg=NewtonSimConfig(spacing=0.0), physics_device=device
    )
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    loader = scene.create_urdf_loader()
    # Only the slide joint is under test; the drawer never touches the carcass.
    loader.disable_self_collisions = True
    builder = loader.load_file_as_articulation_builder(str(path))
    builder.set_initial_pose(
        Pose(
            ROOT_POSITION, q=(0.0, 0.0, math.sin(ROOT_YAW / 2), math.cos(ROOT_YAW / 2))
        )
    )
    articulation = builder.build(fix_root_link=True)
    sim.compile_physical_scene()
    return sim, articulation, cabinet


def run_pull_and_push(
    tmp_path: Path, num_envs: int, device: str | None
) -> dict[str, Array]:
    """Pull with +FORCE, then push with -FORCE; return the joint positions and the
    handle positions of every control step, and the expected world axis."""
    sim, articulation, cabinet = _build(tmp_path, num_envs, device)
    drawer = articulation.find_link_by_name("drawer")
    steps = round(PHASE_SECONDS * sim.cfg.control_freq)
    qpos: list[Array] = []
    handle: list[Array] = []

    def record() -> None:
        pose = cast(Array, drawer.pose.numpy()).astype(np.float64)
        local = np.tile(cabinet.handle_in_drawer, (num_envs, 1))
        handle.append(pose[:, :3] + _rotate(pose[:, 3:], local))
        qpos.append(
            cast(Array, articulation.get_qpos().numpy())[:, 0].astype(np.float64)
        )

    record()
    for force in (FORCE, -FORCE):
        articulation.set_qf(np.full((num_envs, 1), force, dtype=np.float32))
        for _ in range(steps):
            sim.control_step()
            record()
    velocity = cast(Array, articulation.get_qvel().numpy())[:, 0]
    sim.close()
    root_rotation = _rpy_matrix(0.0, 0.0, ROOT_YAW)
    return dict(
        qpos=np.stack(qpos, axis=1),
        handle=np.stack(handle, axis=1),
        axis=root_rotation @ cabinet.axis_in_cabinet,
        final_velocity=velocity,
    )


def _check(result: dict[str, Array], drawer_mass: float) -> None:
    qpos, handle, axis = result["qpos"], result["handle"], result["axis"]
    steps = (qpos.shape[1] - 1) // 2
    # The handle moves along the expected world axis through its start.
    offset = handle - handle[:, :1]
    along = offset @ axis
    off_axis = np.linalg.norm(offset - along[..., None] * axis, axis=2)
    assert off_axis.max() <= OFF_AXIS_TOLERANCE, off_axis.max()
    # It moves as far as the joint does, in the same direction.
    np.testing.assert_allclose(along, qpos - qpos[:, :1], atol=1e-4)
    # Before the open limit the drawer follows m x'' = F - d x' from rest, which
    # checks the mass and the URDF damping. The 1/240 s steps lag the continuous
    # solution by about 4e-4 m.
    tau = drawer_mass / DAMPING
    t: Array = np.arange(steps + 1, dtype=np.float64) / 60.0
    free: Array = (FORCE / DAMPING) * (t - tau * (1.0 - np.exp(-t / tau)))
    before: Array = free < STROKE - 0.01
    count = int(np.count_nonzero(before))
    assert count > 30
    np.testing.assert_allclose(
        qpos[:, : steps + 1][:, before],
        np.broadcast_to(free[before], (qpos.shape[0], count)),
        atol=1e-3,
    )
    # Full stroke: the pull reaches the open limit and the push the closed one.
    # The default joint limits are soft and the drawer bounces off them, so the
    # positions at the end of each phase are not asserted here.
    assert np.all(qpos[:, : steps + 1].max(axis=1) >= STROKE - LIMIT_TOLERANCE)
    assert np.all(qpos[:, steps:].min(axis=1) <= LIMIT_TOLERANCE)


def test_drawer_axis_and_mass_come_from_the_urdf(tmp_path: Path) -> None:
    cabinet = drawer_cabinet()
    np.testing.assert_allclose(cabinet.axis_in_cabinet, [1.0, 0.0, 0.0], atol=1e-12)
    assert 1.1 < cabinet.drawer_mass < 1.3
    sim, articulation, _ = _build(tmp_path, 1, None)
    model: Any = sim.model
    drawer = articulation.find_link_by_name("drawer")
    bodies = cast(Any, articulation.physics_articulation).link_body_indices.numpy()[0]
    masses = model.body_mass.numpy()[bodies]
    np.testing.assert_allclose(masses[drawer.index], cabinet.drawer_mass, rtol=1e-6)
    np.testing.assert_allclose(
        cast(Array, articulation.get_qlimits().numpy())[0, 0], [0.0, STROKE], atol=1e-7
    )
    sim.close()


def test_drawer_slides_along_its_axis_in_one_env(tmp_path: Path) -> None:
    _check(run_pull_and_push(tmp_path, 1, None), drawer_cabinet().drawer_mass)


@pytest.mark.gpu_sim
def test_drawer_slides_along_its_axis_in_1024_envs(tmp_path: Path) -> None:
    if not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    _check(run_pull_and_push(tmp_path, 1024, "cuda:0"), drawer_cabinet().drawer_mass)
