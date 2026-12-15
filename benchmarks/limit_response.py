"""Separate limit activation, regularized impact and post-impact free drift.

    python -m benchmarks.limit_response --out response.json

All conditions use the parity slider and the same two-second end condition.
Native MuJoCo gets the effective Warp limit parameters and the same pre-step
state on each passive step. The comparison avoids attributing a one-tick
change in float32 activation time to the constraint law.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any, cast

import mujoco  # pyright: ignore[reportMissingTypeStubs]
import newton
import numpy as np
from numpy.typing import NDArray

from benchmarks.scenes import limit
from mani_skill.sim.core.builders.records import DriveRecord

Array = NDArray[Any]
DT = 1.0 / limit.FREQUENCY
CONDITIONS = ("passive", "push", "servo", "zero_gain")


def _summary(
    q: Array,
    v: Array,
    constraint: Array,
    other: Array,
    case: limit.LimitCase,
    *,
    feedback: Array | None = None,
) -> dict[str, Any]:
    """Impulses use the force on the slider. Index 0 is the first completed step."""
    n = len(q) - 1
    if n < 1 or any(a.shape != (n,) for a in (constraint, other)):
        raise ValueError("mismatched force samples")
    if not np.isfinite([constraint, other]).all():
        raise ValueError("non-finite force")
    scores = limit.metrics(q, v, case.speed)
    active = np.flatnonzero(constraint != 0.0)
    if not len(active):
        raise ValueError("no limit reaction")
    end = int(active[-1]) + 1
    # implicitfast linearizes a driven joint's damping at the end velocity.
    # Keep the pre-integration sample and the predicted correction distinct.
    correction = np.zeros(n) if feedback is None else feedback
    if correction.shape != (n,) or not np.isfinite(correction).all():
        raise ValueError("invalid velocity feedback")
    explicit = case.mass * np.diff(v) - DT * (constraint + other)
    residual = explicit - DT * correction
    free = end < n and not np.any(other[end:]) and not np.any(correction[end:])
    return dict(
        overshoot_mm=1000 * scores["overshoot"],
        retreat_mm=1000 * scores["retreat"],
        rebound=scores["rebound"],
        settle_s=scores["settle"] if math.isfinite(scores["settle"]) else None,
        first_force_tick=int(active[0]) + 1,
        last_force_tick=end,
        force_ticks=len(active),
        limit_impulse_ns=float(constraint.sum() * DT),
        other_impulse_ns=float(other.sum() * DT),
        implicit_feedback_ns=float(correction.sum() * DT),
        max_explicit_residual_ns=float(np.max(np.abs(explicit))),
        max_step_momentum_residual_ns=float(np.max(np.abs(residual))),
        exit_velocity_m_s=float(v[end]),
        free_ticks=n - end if free else 0,
        free_delta_v_m_s=float(np.max(np.abs(v[end:] - v[end]))) if free else None,
        free_endpoint_error_m=float(q[-1] - q[end] - (n - end) * DT * v[end])
        if free
        else None,
        final_energy_ratio=float((v[-1] / v[0]) ** 2),
        final_q_m=float(q[-1]),
        final_v_m_s=float(v[-1]),
    )


def _settings(model: Any) -> dict[str, Any]:
    return {
        k: getattr(model, k).numpy().reshape(-1).astype(float).tolist()
        for k in (
            "jnt_range",
            "dof_invweight0",
            "dof_armature",
            "dof_damping",
            "dof_frictionloss",
            "jnt_solref",
            "jnt_solimp",
        )
    }


def _reference(solver: Any, fields: dict[str, Any]) -> tuple[Any, Any]:
    # An independent CPU model. Do not mutate the live solver or rely on its
    # host copy to reflect changes to Warp arrays made after compilation.
    mj: Any = mujoco
    ref = copy.copy(solver.mj_model)
    if ref.nq != 1 or ref.nv != 1 or ref.nu != 0:
        raise ValueError("expected a passive single-axis slider")
    ref.opt.timestep = DT
    for k in ("jnt_range", "jnt_solref", "jnt_solimp"):
        getattr(ref, k)[0] = fields[k]
    return ref, mj.MjData(ref)


def run(
    case: limit.LimitCase, gains: limit.LimitGains, condition: str
) -> dict[str, Any]:
    """Change the input only after touch. The zero-gain actuator controls for compilation."""
    if condition not in CONDITIONS and not (
        condition == "ratio_one" and gains.ke is not None
    ):
        raise ValueError("unknown condition or no explicit gains to rescale")
    servo = condition in ("servo", "zero_gain")
    sim, robot = limit.build_rig(
        case.mass,
        gains,
        1,
        "cpu",
        drive=DriveRecord(mode="position") if servo else None,
    )
    try:
        solver: Any = cast(Any, sim)._solver
        mj: Any = mujoco
        model = solver.mjw_model
        data = solver.mjw_data
        if condition == "ratio_one":
            # Diagnostic change to damping only. Leave the input stiffness fixed.
            correction = math.sqrt(1.0 - float(model.jnt_solimp.numpy()[0, 0, 1]))
            cast(Any, sim.model).joint_limit_kd.fill_(gains.kd(case.mass) / correction)
            sim.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
        compiled = _settings(model)
        host = solver.mj_model.jnt_solref[0].tolist()
        m = cast(Any, sim.model)
        requested = [float(a.numpy()[0]) for a in (m.joint_limit_ke, m.joint_limit_kd)]
        native = condition in ("passive", "ratio_one")
        ref, ref_data = _reference(solver, compiled) if native else (None, None)
        q = np.zeros(limit.STEPS + 1)
        v = np.zeros_like(q)
        constraint = np.zeros(limit.STEPS)
        other = np.zeros_like(constraint)
        robot.set_qpos(np.zeros((1, 1), dtype=np.float32))
        robot.set_qvel(np.full((1, 1), case.speed, dtype=np.float32))
        v[0] = robot.get_qvel().numpy()[0, 0]
        touch = None
        dv, df = 0.0, 0.0
        for i in range(limit.STEPS):
            if touch is None and q[i] >= limit.UPPER - limit.TOUCH:
                touch = i
                if condition == "servo":
                    joint = robot.active_joints[0]
                    joint.set_drive_properties(400.0 * case.mass, 40.0 * case.mass)
                    joint.set_drive_target(limit.UPPER + 0.0025)
            if touch is not None and condition == "push":
                robot.set_qf([[case.mass]])
            if ref is not None and ref_data is not None:
                ref_data.qpos[0], ref_data.qvel[0] = q[i], v[i]
                ref_data.qacc_warmstart[0] = data.qacc_warmstart.numpy()[0, 0]
                mj.mj_step(ref, ref_data)
            sim.control_step()
            q[i + 1] = robot.get_qpos().numpy()[0, 0]
            v[i + 1] = robot.get_qvel().numpy()[0, 0]
            constraint[i] = data.qfrc_constraint.numpy()[0, 0]
            other[i] = data.qfrc_smooth.numpy()[0, 0]
            if ref is not None and ref_data is not None:
                delta = abs(float(ref_data.qvel[0]) - v[i + 1])
                force_delta = abs(float(ref_data.qfrc_constraint[0]) - constraint[i])
                if not math.isfinite(delta) or not math.isfinite(force_delta):
                    raise ValueError("invalid native reference")
                dv, df = max(dv, float(delta)), max(df, float(force_delta))
        if touch is None or _settings(model) != compiled:
            raise RuntimeError("missing touch or changed limit settings")
        feedback = np.zeros_like(other)
        velocity_gain = 0.0
        if condition == "servo":
            velocity_gain = float(model.actuator_biasprm.numpy().reshape(-1)[2])
            feedback[touch:] = velocity_gain * np.diff(v)[touch:]
        return dict(
            mass_kg=case.mass,
            speed_m_s=case.speed,
            gains=gains.name,
            condition=condition,
            touch_tick=touch,
            servo_velocity_bias=velocity_gain,
            newton_gains=requested,
            host_solref=host,
            compiled=compiled,
            max_native_step_delta_v_m_s=dv if native else None,
            max_native_step_delta_f_n=df if native else None,
            **_summary(q, v, constraint, other, case, feedback=feedback),
        )
    finally:
        sim.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records: list[dict[str, Any]] = []
    for case in limit.CASES:
        for gains in (limit.DEFAULT, limit.STIFF):
            conditions: list[str] = list(CONDITIONS)
            if gains.ke is not None:
                conditions.append("ratio_one")
            group = [run(case, gains, condition) for condition in conditions]
            for record in group[1:4]:
                if any(record[k] != group[0][k] for k in ("compiled", "touch_tick")):
                    raise RuntimeError(
                        "inconsistent limit model or pre-intervention timing"
                    )
            records.extend(group)
            print(case.name, gains.name, flush=True)
    args.out.write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
