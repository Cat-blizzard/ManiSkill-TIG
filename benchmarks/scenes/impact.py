"""First impact within one 60 Hz control interval.

A 40 mm box starts 6 mm above a level kinematic table, moving down 1.2 m/s.
Gravity alone closes the gap during the second 240 Hz tick. Contact candidates
can exist well before carrying any load. Compare the public simulation with
a fresh Newton solver and collision pipeline on the same model and state.
"""

from dataclasses import asdict, dataclass
from typing import Any, Literal, cast

import newton
import warp as wp

from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

Integrator = Literal["implicitfast", "discrete"]
HALF = 0.02
GAP = 0.006
INITIAL_VZ = -1.2
GRAVITY = 9.81


@dataclass(frozen=True)
class Tick:
    index: int
    refresh: bool
    contact_candidates: int
    gap_m: float
    vz_m_s: float
    support_impulse_ns: float


@dataclass
class Impact:
    runtime: dict[str, Any]
    mass_kg: float
    direct: list[Tick]
    gap_m: float
    vz_m_s: float
    force_z_n: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def free_gap(ticks: int, dt: float) -> float:
    """Semi-implicit Euler under constant gravity and zero contact impulse."""
    return GAP + ticks * dt * INITIAL_VZ - GRAVITY * dt**2 * ticks * (ticks + 1) / 2


def _direct(sim: Any, cfg: NewtonSimConfig, index: int, mass: float) -> list[Tick]:
    # No environment step, controller, solver cache or MS4 contact query here.
    # Keep solver settings explicit so changes to the MS4 setup are detectable.
    model = sim.model
    pipeline = newton.CollisionPipeline(
        model,
        reduce_contacts=True,
        rigid_contact_max=cfg.contacts_per_world,
        broad_phase="nxn",
    )
    contacts = pipeline.contacts()
    solver: Any = newton.solvers.SolverMuJoCo(
        model,
        solver="newton",
        integrator=cfg.integrator,
        iterations=30,
        ls_iterations=10,
        nconmax=cfg.contacts_per_world,
        cone="elliptic",
        impratio=50.0,
        use_mujoco_cpu=False,
        use_mujoco_contacts=False,
    )
    a, b = model.state(), model.state()
    a.assign(sim.state)
    control = model.control()
    dt = 1 / cfg.sim_freq
    trace: list[Tick] = []
    for i in range(cfg.sim_freq // cfg.control_freq):
        refresh = i == 0 or cfg.collide_every_substep
        if refresh:
            pipeline.collide(a, contacts)
        a.clear_forces()
        vz = float(a.body_qd.numpy()[index, 2])
        solver.step(a, b, control, contacts, dt)
        after = float(b.body_qd.numpy()[index, 2])
        # Table is the only support and the cube's centre of mass is at its origin.
        impulse = mass * (after - vz + GRAVITY * dt)
        trace.append(
            Tick(
                i + 1,
                refresh,
                int(solver.mjw_data.nacon.numpy()[0]),
                float(b.body_q.numpy()[index, 2]) - HALF,
                after,
                impulse,
            )
        )
        a, b = b, a
    return trace


def impact(
    integrator: Integrator,
    refresh: bool,
    device: str = "cpu",
    graph: bool = True,
    *,
    sim_freq: int = 240,
) -> Impact:
    cfg = NewtonSimConfig(
        integrator=integrator,
        collide_every_substep=refresh,
        sim_freq=sim_freq,
        control_freq=60,
        use_cuda_graph=graph,
    )
    sim = NewtonSim(num_envs=1, cfg=cfg, physics_device=device)
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    try:
        floor = scene.create_actor_builder()
        floor.add_box_collision(half_size=(0.5, 0.5, 0.05))
        floor.set_initial_pose(Pose((0, 0, -0.05)))
        table = floor.build_kinematic("table")
        body = scene.create_actor_builder()
        body.add_box_collision(half_size=(HALF,) * 3)
        body.set_initial_pose(Pose((0, 0, HALF + GAP)))
        cube = body.build("box")
        sim.compile_physical_scene()
        cube.linear_velocity = wp.array(
            [[0.0, 0.0, INITIAL_VZ]], dtype=wp.vec3f, device=device
        )
        index = int(cast(Any, cube.physics_actor).body_indices.numpy()[0])
        mass = float(cast(Any, sim.model).body_mass.numpy()[index])
        runtime = sim.get_runtime_config()
        before = sim.capture_state()
        sim.control_step()
        gap = float(cube.pose.numpy()[0, 2]) - HALF
        vz = float(cast(Any, cube.linear_velocity).numpy()[0, 2])
        force_z = float(scene.get_pairwise_contact_forces(cube, table)[0, 2])
        sim.restore_state(before)
        return Impact(runtime, mass, _direct(sim, cfg, index, mass), gap, vz, force_z)
    finally:
        scene.close()
