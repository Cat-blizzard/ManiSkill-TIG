"""Compare Newton force-space contact (#5762) and stock MS4 contact."""

from __future__ import annotations

import argparse
import json
import math
from importlib import metadata
from pathlib import Path
from typing import Any

import newton
import numpy as np
import warp as wp
from newton._src.solvers.mujoco.solver_mujoco import (  # pyright: ignore[reportMissingTypeStubs]
    SOLREF_MODE_FORCE_SPACE,
)
from numpy.typing import NDArray

from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

MASS = 5.0
RADIUS = 0.1
INITIAL_Z = RADIUS + 0.05
STIFFNESS = 10_000.0
TARGET_DAMPING_RATIO = 1.1
DAMPING = 2 * TARGET_DAMPING_RATIO * math.sqrt(MASS * STIFFNESS)


def _solref(solver: Any) -> list[float]:
    data = solver.mjw_data
    if int(data.nacon.numpy()[0]) != 1:
        raise RuntimeError("Expected one active sphere–plane contact")
    return [float(value) for value in data.contact.solref.numpy()[0]]


def _metrics(height: NDArray[np.float64]) -> dict[str, float]:
    depth = RADIUS - height
    touched = np.flatnonzero(depth > 0)
    if not len(touched):
        raise RuntimeError("The sphere never reached the plane")
    return {
        "peak_penetration_mm": float(1000 * depth.max()),
        "rebound_mm": float(1000 * max(0.0, -depth[touched[0] :].min())),
        "final_penetration_mm": float(1000 * depth[-1]),
    }


def _force_space() -> dict[str, Any]:
    # An elliptic cone isolates the normal response from pyramidal friction rows.
    frequency = 1000
    builder = newton.ModelBuilder()
    solver_type = newton.solvers.SolverMuJoCo
    solver_type.register_custom_attributes(builder)
    material = newton.ModelBuilder.ShapeConfig(
        ke=STIFFNESS, kd=DAMPING, margin=0.0, gap=0.0, density=0.0
    )
    builder.add_ground_plane(cfg=material)
    inertia = 0.4 * MASS * RADIUS**2
    body = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, INITIAL_Z), wp.quat_identity()),
        mass=MASS,
        inertia=wp.mat33(inertia, 0.0, 0.0, 0.0, inertia, 0.0, 0.0, 0.0, inertia),
    )
    builder.add_shape_sphere(body, radius=RADIUS, cfg=material)
    model: Any = builder.finalize(device="cpu")
    model.mujoco.solref_mode.fill_(SOLREF_MODE_FORCE_SPACE)
    solver: Any = solver_type(model, cone="elliptic", use_mujoco_contacts=False)
    pipeline = newton.CollisionPipeline(model)
    contact = pipeline.contacts()
    current, updated = model.state(), model.state()
    control = model.control()
    # Start from the same free-joint state the compiled solver reads.
    newton.eval_fk(model, model.joint_q, model.joint_qd, current)
    height = np.empty(3 * frequency + 1)
    height[0] = INITIAL_Z
    velocity = np.empty_like(height)
    velocity[0] = 0.0
    contact_ref = None
    for step in range(1, len(height)):
        current.clear_forces()
        pipeline.collide(current, contact)
        solver.step(current, updated, control, contact, 1 / frequency)
        current, updated = updated, current
        height[step] = current.body_q.numpy()[body, 2]
        velocity[step] = current.body_qd.numpy()[body, 2]
        if contact_ref is None and RADIUS - height[step - 1] > 0.002:
            contact_ref = _solref(solver)

    # Fit z acceleration where penetration is beyond the impedance ramp. Include
    # a constant term for gravity. Evaluate drag at the end of the implicit step.
    depth = RADIUS - height[:-1]
    mask = depth > 0.002
    features = np.column_stack((depth, -velocity[1:], np.ones(len(depth))))
    acceleration = np.diff(velocity) * frequency
    fit, _, rank, _ = np.linalg.lstsq(features[mask], acceleration[mask], rcond=None)
    if rank != 3 or np.any(fit[:2] <= 0) or contact_ref is None:
        raise RuntimeError("Could not identify the force-space contact response")
    return {
        "sim_hz": frequency,
        "cone": "elliptic",
        "target_stiffness_n_m": STIFFNESS,
        "target_damping_n_s_m": DAMPING,
        "expected_static_penetration_mm": 1000 * MASS * 9.81 / STIFFNESS,
        "requested_damping_ratio": TARGET_DAMPING_RATIO,
        "fitted_damping_ratio": float(fit[1] / (2 * np.sqrt(fit[0]))),
        "contact_solref": contact_ref,
        **_metrics(height),
    }


def _ms4_default() -> dict[str, Any]:
    frequency = 240
    cfg = NewtonSimConfig(sim_freq=frequency, control_freq=frequency)
    sim = NewtonSim(num_envs=1, cfg=cfg, physics_device="cpu")
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    try:
        ground = scene.create_actor_builder()
        ground.add_plane_collision()
        ground.build_shared_static(name="ground")
        sphere = scene.create_actor_builder()
        volume = 4 * math.pi * RADIUS**3 / 3
        sphere.add_sphere_collision(radius=RADIUS, density=MASS / volume)
        sphere.set_initial_pose(Pose((0.0, 0.0, INITIAL_Z)))
        actor = sphere.build(name="sphere")
        sim.compile_physical_scene()
        solver: Any = sim._solver  # pyright: ignore[reportPrivateUsage]
        height = np.empty(3 * frequency + 1)
        height[0] = INITIAL_Z
        contact_ref = None
        for step in range(1, len(height)):
            sim.control_step()
            height[step] = actor.pose.numpy()[0, 2]
            if contact_ref is None and height[step - 1] < RADIUS:
                contact_ref = _solref(solver)
        if contact_ref is None:
            raise RuntimeError("Did not observe the compiled MS4 default contact")
        return {
            "sim_hz": frequency,
            "contact_solref": contact_ref,
            **_metrics(height),
        }
    finally:
        scene.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    versions = {
        name: metadata.version(name)
        for name in ("newton", "mujoco", "mujoco-warp", "warp-lang")
    }
    measurements = {
        "versions": versions,
        "sphere": {"mass_kg": MASS, "radius_m": RADIUS, "drop_height_m": 0.05},
        "force_space": _force_space(),
        "ms4_default": _ms4_default(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(measurements, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
