"""Freeze two headless Panda trajectories using forward kinematics from MS3 PhysX."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ms3 import GraspScene, pose_xyzw
from scipy.optimize import least_squares


def target_poses(spec, moving):
    """Return the desired TCP x/z and master finger position at each control tick."""
    hz = spec["control_hz"]
    z_grasp = spec["cube_half_size_m"] + 0.001
    z_lift = 0.12
    transfer_x = -0.065
    start_x = -0.012 if moving else 0.0
    end_x = 0.012 if moving else 0.0
    open_finger, closed_finger = 0.04, -0.01
    segments = [
        ("approach", 1.3, (start_x, z_grasp, open_finger)),
        ("ready", 1.0, (start_x, z_grasp, open_finger)),
        ("close", 0.45, (end_x, z_grasp, closed_finger)),
        ("lift", 1.4, (end_x, z_lift, closed_finger)),
        ("hold", 1.5, (end_x, z_lift, closed_finger)),
        ("transfer", 1.5, (transfer_x, z_lift, closed_finger)),
        ("lower", 1.4, (transfer_x, z_grasp, closed_finger)),
        ("release", 0.9, (transfer_x, z_grasp, open_finger)),
        ("retreat", 1.0, (transfer_x, z_lift, open_finger)),
    ]
    initial = spec["expected_tcp_pose_xyzw"]
    previous = np.array([initial[0], initial[2], open_finger])
    poses, phases = [], []
    for phase, duration, waypoint in segments:
        n = round(duration * hz)
        # Each sample is a command held for the interval starting at t_s. Include
        # the endpoint on the last tick so stationary phases hold exactly one pose.
        u = (np.arange(n) + 1.0) / n
        fraction = u**3 * (10.0 - 15.0 * u + 6.0 * u**2)
        target = np.array(waypoint)
        poses.append(previous + fraction[:, None] * (target - previous))
        phases.extend([phase] * n)
        previous = target
    return np.concatenate(poses), np.asarray(phases)


class PlanarPandaIK:
    """Preserve the downward TCP by solving Panda joints 2 and 4 in the x/z plane."""

    def __init__(self, env, spec):
        self.native = env.agent.robot._objs[0]
        self.tcp = env.agent.tcp._objs[0]
        self.initial = np.asarray(spec["initial_qpos"], dtype=float)
        self.names = [joint.name for joint in env.agent.robot.active_joints]
        if self.names != env.agent.arm_joint_names + env.agent.gripper_joint_names:
            raise ValueError(f"Unexpected MS3 active joint order: {self.names}")
        self.q = self.initial.copy()
        self.limits = np.asarray(self.native.get_qlimits(), dtype=float)
        self.expected_quat = np.asarray(spec["expected_tcp_pose_xyzw"][3:], dtype=float)

    def fk(self, values):
        self.q[[1, 3]] = values
        # The axes of joints 2, 4 and 6 are parallel in this Panda configuration.
        self.q[5] = (
            self.initial[5] + values[0] - self.initial[1] - values[1] + self.initial[3]
        )
        self.native.set_qpos(self.q.astype(np.float32))
        return np.asarray(pose_xyzw(self.tcp.pose))

    def solve(self, target, guess):
        def residual(values):
            return self.fk(values)[[0, 2]] - target

        def jacobian(values):
            # SAPIEN returns float32 poses. An explicit perturbation avoids the
            # cancellation of SciPy's default float64 finite difference.
            h = 5e-4
            return np.column_stack(
                [
                    (residual(values + step) - residual(values - step)) / (2 * h)
                    for step in np.eye(2) * h
                ]
            )

        bounds = self.limits[[1, 3]].T
        result = least_squares(
            residual,
            guess,
            jac=jacobian,
            bounds=bounds,
            gtol=1e-9,
            xtol=1e-9,
            ftol=1e-9,
            max_nfev=30,
        )
        pose = self.fk(result.x)
        expected_position = np.array([target[0], 0.0, target[1]])
        position_error = np.linalg.norm(pose[:3] - expected_position)
        orientation_error = min(
            np.linalg.norm(pose[3:] - self.expected_quat),
            np.linalg.norm(pose[3:] + self.expected_quat),
        )
        if position_error > 3e-6 or orientation_error > 1e-5:
            raise ValueError(f"MS3 IK failed at x/z {target}: FK {pose.tolist()}")
        if np.any(self.q < self.limits[:, 0] - 1e-7) or np.any(
            self.q > self.limits[:, 1] + 1e-7
        ):
            raise ValueError(f"Joint limit exceeded: {self.q}")
        return self.q[:7].copy()


def freeze(env, spec, spec_hash, output, moving):
    poses, phase = target_poses(spec, moving)
    ik = PlanarPandaIK(env, spec)
    arm = ik.initial[:7].copy()
    previous_xz = None
    commands = []
    for x, z, finger in poses:
        if (x, z) != previous_xz:
            arm = ik.solve(np.array([x, z]), arm[[1, 3]])
            previous_xz = (x, z)
        commands.append([*arm, finger])
    controls = np.asarray(commands, dtype=np.float64)
    # Only the command for the master finger may go below the mechanical range.
    # The engine-specific controller adapter handles that command, as in MS3.
    np.savez_compressed(
        output,
        t_s=np.arange(len(phase)) / spec["control_hz"],
        q_target=controls,
        phase=phase,
        physics_hz=spec["physics_hz"],
        control_hz=spec["control_hz"],
        scene_sha256=spec_hash,
    )
    print(
        f"{output}: {len(phase)} ticks, sha256={hashlib.sha256(output.read_bytes()).hexdigest()}"
    )


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=directory / "replay")
    args = parser.parse_args()
    spec_text = (directory / "scene.json").read_bytes().replace(b"\r\n", b"\n")
    spec = json.loads(spec_text)
    spec_hash = hashlib.sha256(spec_text).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = GraspScene(spec)
    try:
        env.reset(seed=0)
        for label, moving in (("steady", False), ("moving", True)):
            freeze(env, spec, spec_hash, args.output_dir / f"{label}.npz", moving)
    finally:
        env.close()


if __name__ == "__main__":
    main()
