"""Joint limit impact (Goal 5 design 2.6, M1 report 5.1): a fixed base and a horizontal
prismatic joint; its child, a link of mass m without collision shape, starts at q = 0
moving at v towards the upper limit at 0.1 m. No drive, no joint friction or damping
(ManiSkill 3 sets PhysX's defaults to 0). Both sides run at 240 Hz with one physics
step per control step, so every physics step is recorded.

MS4 runs its production limit response (MuJoCo solref 0.02 s, damping ratio 1)
and the M1 gain experiment with ke 1e5 and kd = 2 sqrt(ke m). The second setting
edits Newton's gains after compilation.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import newton
import numpy as np

from benchmarks.scenes.env import SceneSpec
from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.builders.articulation import ArticulationBuilder
from mani_skill.sim.core.builders.records import DriveRecord, PrismaticJointRecord
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

Array = np.ndarray[Any, Any]

MASSES = (0.1, 1.0, 10.0)
SPEEDS = (0.1, 0.5, 1.0)
UPPER = 0.1
LOWER = -1.0
FREQUENCY = 240
"""Physics and control frequency."""
STEPS = 480
"""2 s."""
SIDE = 0.1
"""Edge of the cube-shaped link; only its inertia uses it."""
STIFF_KE = 1e5
SETTLE_POSITION = 1e-3
SETTLE_SPEED = 1e-2
TOUCH = 1e-5
"""The joint touches the limit when it comes this close (float32 rounding)."""


@dataclass(frozen=True)
class LimitCase:
    mass: float
    speed: float

    @property
    def name(self) -> str:
        return f"{self.mass:g} kg, {self.speed:g} m/s"


@dataclass(frozen=True)
class LimitGains:
    """A native MuJoCo limit (``ke`` None) or explicit Newton gains."""

    name: str
    ke: float | None = None

    def kd(self, mass: float) -> float:
        assert self.ke is not None
        return 2.0 * math.sqrt(self.ke * mass)


DEFAULT = LimitGains("native solref (0.02 s, 1)")
STIFF = LimitGains("ke 1e5, critical", STIFF_KE)
CASES = tuple(LimitCase(m, v) for m in MASSES for v in SPEEDS)
QUICK_CASE = LimitCase(1.0, 0.5)


def rig(
    builder: ArticulationBuilder, mass: float, *, drive: DriveRecord | None = None
) -> None:
    """Fill ``builder`` with the rig: a fixed base box and the sliding link."""
    base = builder.create_link_builder()
    base.set_name("base").add_box_collision(half_size=(0.05, 0.05, 0.05))
    link = builder.create_link_builder(base)
    inertia = mass * SIDE * SIDE / 6
    link.set_name("link").set_mass_and_inertia(mass, inertia=(inertia,) * 3)
    link.set_joint_properties(
        PrismaticJointRecord(name="slide", limits=(LOWER, UPPER), drive=drive)
    )
    builder.set_initial_pose(Pose((0.0, 0.0, 1.0)))
    builder.set_name("limit_rig")


def rig_scene(mass: float) -> SceneSpec:
    """The rig as a scene for the ManiSkill 3 side."""

    def articulations(
        new: Callable[[], ArticulationBuilder],
    ) -> list[ArticulationBuilder]:
        builder = new()
        rig(builder, mass)
        return [builder]

    return SceneSpec(
        name=f"limit_{mass:g}kg",
        ground=False,
        articulations=articulations,
        sim_freq=FREQUENCY,
        control_freq=FREQUENCY,
    )


def build_rig(
    mass: float,
    gains: LimitGains,
    num_envs: int,
    device: str | None,
    *,
    drive: DriveRecord | None = None,
) -> tuple[NewtonSim, Any]:
    """Build the rig in MS4 with the given limit gains.

    Returns:
        The simulation and the rig's articulation.
    """
    sim = NewtonSim(
        num_envs=num_envs,
        cfg=NewtonSimConfig(sim_freq=FREQUENCY, control_freq=FREQUENCY, spacing=0.0),
        physics_device=device,
    )
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    builder = scene.create_articulation_builder()
    rig(builder, mass, drive=drive)
    articulation = builder.build("limit_rig", fix_root_link=True)
    sim.compile_physical_scene()
    if gains.ke is not None:
        model: Any = sim.model
        model.joint_limit_ke.fill_(gains.ke)
        model.joint_limit_kd.fill_(gains.kd(mass))
        sim.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    return sim, articulation


def _require_finite(values: Array, name: str) -> None:
    """Identify the first bad sample before reducing over time or worlds."""
    if values.dtype.kind not in "fiu":
        raise ValueError(f"expected real {name} samples, got {values.dtype}")
    invalid = ~np.isfinite(values)
    if invalid.any():
        first = np.unravel_index(invalid.argmax(), values.shape)
        location = f"step {first[0]}"
        if values.ndim == 2:
            location += f", world {first[1]}"
        raise ValueError(f"non-finite {name} at {location}")


def run_ms4(
    case: LimitCase, gains: LimitGains, num_envs: int, device: str | None
) -> tuple[Array, Array, float]:
    """Run a case in MS4; every world starts the same.

    Returns:
        World 0's joint position and speed per physics step (STEPS + 1 rows), and the
        largest difference of any world's position from world 0's.
    """
    q = np.empty((STEPS + 1, num_envs), dtype=np.float64)
    v = np.empty_like(q)
    sim, articulation = build_rig(case.mass, gains, num_envs, device)
    try:
        articulation.set_qpos(np.zeros((num_envs, 1), np.float32))
        articulation.set_qvel(np.full((num_envs, 1), case.speed, np.float32))
        for tick in range(STEPS + 1):
            if tick:
                sim.control_step()
            for target, name, source in (
                (q, "position", articulation.get_qpos()),
                (v, "velocity", articulation.get_qvel()),
            ):
                sample = cast(Array, source.numpy())
                if sample.shape != (num_envs, 1) or sample.dtype.kind not in "fiu":
                    raise ValueError(
                        f"expected real {name} shape ({num_envs}, 1) at step {tick}, "
                        f"got {sample.shape} {sample.dtype}"
                    )
                target[tick] = sample[:, 0]
    finally:
        sim.close()
    # Both coordinates must be valid in every world, including worlds that
    # only contribute to the position spread.
    _require_finite(q, "position")
    _require_finite(v, "velocity")
    spread = float(np.abs(q - q[:, :1]).max())
    return q[:, 0].copy(), v[:, 0].copy(), spread


def ms3_task() -> dict[str, Any]:
    """The ``task`` part of the ManiSkill 3 spec for one mass: the speeds to run."""
    return {"speeds": list(SPEEDS), "steps": STEPS}


def metrics(q: Array, v: Array, speed: float) -> dict[str, float]:
    """Measure overshoot, settle time, rebound fraction and retreat on one trace.

    Inputs must be finite, aligned, nonempty position and velocity vectors
    with positive impact speed. A valid trace that never settles returns an
    infinite settle time. Invalid samples raise ValueError before any scoring.
    """
    if q.ndim != 1 or not q.size or q.shape != v.shape:
        raise ValueError("expected matching nonempty position and velocity vectors")
    if not math.isfinite(speed) or speed <= 0.0:
        raise ValueError("expected a finite positive impact speed")
    _require_finite(q, "position")
    _require_finite(v, "velocity")
    # Do arithmetic on real-valued data even for integer reference traces.
    q = q.astype(np.float64, copy=False)
    v = v.astype(np.float64, copy=False)
    touched = np.flatnonzero(q >= UPPER - TOUCH)
    overshoot = float(np.maximum(q.max() - UPPER, 0.0))
    if len(touched) == 0:
        return {
            "overshoot": overshoot,
            "settle": math.inf,
            "rebound": 0.0,
            "retreat": 0.0,
        }
    first = int(touched[0])
    calm = (np.abs(q - UPPER) <= SETTLE_POSITION) & (np.abs(v) <= SETTLE_SPEED)
    restless = np.flatnonzero(~calm[first:])
    if len(restless) == 0:
        settle = 0.0
    elif restless[-1] == len(calm) - first - 1:
        settle = math.inf
    else:
        settle = float(restless[-1] + 1) / FREQUENCY
    return {
        "overshoot": overshoot,
        "settle": settle,
        "rebound": float(max(0.0, -v[first:].min()) / speed),
        "retreat": float(max(0.0, UPPER - q[first:].min())),
    }
