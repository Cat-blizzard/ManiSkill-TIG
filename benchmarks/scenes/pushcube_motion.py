"""Generate table-clear absolute joint targets for a Panda PushCube replay."""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import cast

import numpy as np
from scipy.spatial.transform import Rotation  # pyright: ignore[reportMissingTypeStubs]

from benchmarks.scenes import tasks
from benchmarks.scenes.physical_replay import recording_inputs, write_commands
from mani_skill import PACKAGE_ASSET_DIR

PUSH_CUBE = "PushCube-v1"
PUSH_GOAL_RADIUS_M = 0.1
POSE_TOL_M = 1e-5
POSE_TOL_RAD = 1e-4
APPROACH_SPEED_M_S = 0.15
DESCENT_SPEED_M_S = 0.06
PUSH_SPEED_M_S = 0.08
TURN_SPEED_RAD_S = 0.8
SIGNS = np.array(list(product((-1.0, 1.0), repeat=3)))


def _vector(text: str) -> np.ndarray:
    result = np.fromstring(text, sep=" ")
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"invalid URDF vector {text!r}")
    return result


def _origin(joint_or_shape: ET.Element) -> tuple[np.ndarray, np.ndarray]:
    element = joint_or_shape.find("origin")
    if element is None:
        return np.zeros(3), np.eye(3)
    return (
        _vector(element.get("xyz", "0 0 0")),
        Rotation.from_euler("xyz", _vector(element.get("rpy", "0 0 0"))).as_matrix(),
    )


def _joint_attribute(joint: ET.Element, tag: str, attribute: str) -> str:
    element = joint.find(tag)
    if element is None or attribute not in element.attrib:
        raise ValueError(f"joint {joint.get('name')!r} requires {tag}.{attribute}")
    return element.attrib[attribute]


class PandaPushGeometry:
    """Forward kinematics, the arm Jacobian and closed finger boxes from one URDF."""

    def __init__(self, path: Path):
        robot = ET.parse(path).getroot()
        joints = {joint.attrib["name"]: joint for joint in robot.findall("joint")}
        moving = [joints[f"panda_joint{i}"] for i in range(1, 8)]
        fixed_names = ("panda_joint8", "panda_hand_joint", "panda_hand_tcp_joint")
        fixed = [joints[name] for name in fixed_names]
        self.arm = tuple(_origin(joint) for joint in moving)
        self.fixed = tuple(_origin(joint) for joint in fixed)
        self.axes = np.stack(
            [_vector(_joint_attribute(joint, "axis", "xyz")) for joint in moving]
        )
        self.lower = np.array(
            [float(_joint_attribute(joint, "limit", "lower")) for joint in moving]
        )
        self.upper = np.array(
            [float(_joint_attribute(joint, "limit", "upper")) for joint in moving]
        )

        links = {link.attrib["name"]: link for link in robot.findall("link")}
        tcp_center, tcp_rotation = _origin(fixed[-1])
        fingers: list[np.ndarray] = []
        for index, side in enumerate(("left", "right"), start=1):
            finger_center, finger_rotation = _origin(
                joints[f"panda_finger_joint{index}"]
            )
            boxes: list[np.ndarray] = []
            for collision in links[f"panda_{side}finger"].findall("collision"):
                box = collision.find("geometry/box")
                if box is None:
                    raise ValueError(f"expected a box on panda_{side}finger")
                center, rotation = _origin(collision)
                corners = SIGNS * (_vector(box.attrib["size"]) / 2)
                corners = (
                    corners @ rotation.T + center
                ) @ finger_rotation.T + finger_center
                boxes.append((corners - tcp_center) @ tcp_rotation)
            if not boxes:
                raise ValueError(f"panda_{side}finger has no collision boxes")
            fingers.append(np.stack(boxes))
        self.boxes = np.stack(fingers)

    def tcp(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """World TCP position and rotation, and its six-row Jacobian."""
        position = np.array(tasks.ROBOT_POSITION)
        rotation = np.eye(3)
        joint_axes: list[np.ndarray] = []
        pivots: list[np.ndarray] = []
        for value, (origin, basis), axis in zip(q, self.arm, self.axes, strict=True):
            position = position + rotation @ origin
            rotation = rotation @ basis
            joint_axes.append(rotation @ axis)
            pivots.append(position)
            rotation = rotation @ Rotation.from_rotvec(value * axis).as_matrix()

        for origin, basis in self.fixed:
            position = position + rotation @ origin
            rotation = rotation @ basis

        axes = np.stack(joint_axes)
        jacobian = np.vstack([np.cross(axes, position - np.stack(pivots)).T, axes.T])
        return position, rotation, jacobian

    def solve(
        self, q: np.ndarray, position: np.ndarray, rotation: np.ndarray
    ) -> np.ndarray:
        q = q.copy()
        for _ in range(30):
            current_position, current_rotation, jacobian = self.tcp(q)
            offset = position - current_position
            angle = Rotation.from_matrix(rotation @ current_rotation.T).as_rotvec()
            if (
                np.linalg.norm(offset) <= POSE_TOL_M
                and np.linalg.norm(angle) <= POSE_TOL_RAD
            ):
                return q
            normal = jacobian @ jacobian.T + np.eye(6) * 1e-5
            step = cast(
                np.ndarray, jacobian.T @ np.linalg.solve(normal, np.r_[offset, angle])
            )
            q = np.clip(q + np.clip(step, -0.08, 0.08), self.lower, self.upper)
        raise ValueError(f"unreachable push waypoint {position.tolist()}")

    def boxes_world(self, position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        return self.boxes @ rotation.T + position


@dataclass(frozen=True)
class PushPlan:
    actions: np.ndarray
    push_start: int
    planned_tip_clearance_m: float
    end_cube_goal_margin_m: float


def _segment(
    model: PandaPushGeometry,
    q: np.ndarray,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    speed: float,
    control_freq: int,
) -> list[np.ndarray]:
    start_position, start_rotation, _ = model.tcp(q)
    offset = target_position - start_position
    turn = cast(
        np.ndarray, Rotation.from_matrix(target_rotation @ start_rotation.T).as_rotvec()
    )
    # A cubic smoothstep has a peak speed of 1.5 times the average segment speed.
    duration = 1.5 * max(
        np.linalg.norm(offset) / speed, np.linalg.norm(turn) / TURN_SPEED_RAD_S
    )
    count = max(1, int(np.ceil(control_freq * duration)))
    actions: list[np.ndarray] = []
    for index in range(1, count + 1):
        t = index / count
        fraction = t * t * (3 - 2 * t)
        q = model.solve(
            q,
            start_position + fraction * offset,
            Rotation.from_rotvec(fraction * turn).as_matrix() @ start_rotation,
        )
        actions.append(q)
    return actions


def plan_push(
    model: PandaPushGeometry,
    qpos0: np.ndarray,
    cube_pose: np.ndarray,
    goal: np.ndarray,
    control_freq: int,
) -> PushPlan:
    """Keep the closed gripper off the table and push through the cube's side."""
    q = np.asarray(qpos0[:7], dtype=np.float64)
    start_position, start_rotation, _ = model.tcp(q)
    cube_position = cube_pose[:3]
    xy_delta = goal[:2] - cube_position[:2]
    goal_distance = float(np.linalg.norm(xy_delta))
    if goal_distance <= PUSH_GOAL_RADIUS_M:
        raise ValueError("the cube starts in the goal region")
    forward = np.r_[xy_delta / goal_distance, 0.0]
    lateral = np.cross([0.0, 0.0, 1.0], forward)
    cube_corners = SIGNS * tasks.HALF
    cube_corners = (
        cube_corners @ Rotation.from_quat(cube_pose[[4, 5, 6, 3]]).as_matrix().T
    )

    # Keep the starting yaw and level the gripper. The jaw axes stay horizontal.
    down = np.array([0.0, 0.0, -1.0])
    heading = start_rotation[:, 0] * np.array([1.0, 1.0, 0.0])
    heading_norm = np.linalg.norm(heading)
    heading = heading / heading_norm if heading_norm > POSE_TOL_RAD else forward
    rotation = np.column_stack([heading, np.cross(down, heading), down])
    boxes = model.boxes @ rotation.T
    tips = np.stack([finger[finger[..., 2].min(axis=1).argmin()] for finger in boxes])
    push_z = float(cube_position[2] - tips[..., 2].mean())
    table_z = tasks.TABLE_POSITION[2] + tasks.TABLE_HEIGHT
    tip_z = tips[..., 2] + push_z
    box_clearance = float(boxes[..., 2].min() + push_z - table_z)
    cube_z = cube_corners[:, 2] + cube_position[2]
    if box_clearance <= POSE_TOL_M:
        raise ValueError("the side-aligned push position does not clear the table")
    cube_support = cube_corners @ lateral
    for tip, tip_height in zip(tips, tip_z, strict=True):
        support = tip @ lateral
        vertical_overlap = min(tip_height.max(), cube_z.max()) - max(
            tip_height.min(), cube_z.min()
        )
        lateral_overlap = min(support.max(), cube_support.max()) - max(
            support.min(), cube_support.min()
        )
        if min(vertical_overlap, lateral_overlap) <= POSE_TOL_M:
            raise ValueError("the fingertip does not overlap the intended cube side")

    cube_half_forward = float((cube_corners @ forward).max())
    # Include other finger boxes that can reach the cube's side at this height.
    box_z = boxes[..., 2] + push_z
    box_sideways = boxes @ lateral
    side_boxes = (box_z.max(axis=-1) > cube_z.min()) & (
        box_z.min(axis=-1) < cube_z.max()
    )
    side_boxes &= (box_sideways.max(axis=-1) > cube_support.min()) & (
        box_sideways.min(axis=-1) < cube_support.max()
    )
    forward_extent = float((boxes[side_boxes] @ forward).max())
    touch_position = cube_position - (cube_half_forward + forward_extent) * forward
    approach_position = touch_position - cube_half_forward * forward
    approach_position[2] = push_z

    # Aim one cube support radius inside the goal boundary for a non-grazing finish.
    requested_margin = min(cube_half_forward, PUSH_GOAL_RADIUS_M)
    enter_distance = goal_distance - PUSH_GOAL_RADIUS_M
    hover = approach_position.copy()
    hover[2] = max(
        start_position[2], cube_z.max() - boxes[..., 2].min() + cube_half_forward
    )

    approach = _segment(model, q, hover, rotation, APPROACH_SPEED_M_S, control_freq)
    descend = _segment(
        model,
        approach[-1],
        approach_position,
        rotation,
        DESCENT_SPEED_M_S,
        control_freq,
    )

    def push_to(margin: float) -> list[np.ndarray]:
        finish = touch_position + (enter_distance + margin) * forward
        finish[2] = push_z
        return _segment(
            model, descend[-1], finish, rotation, PUSH_SPEED_M_S, control_freq
        )

    margin = requested_margin
    try:
        push = push_to(margin)
    except ValueError:
        # A far layout can reach the goal boundary but miss the preferred inward margin.
        # Search the same straight stroke, keeping a strictly interior goal target.
        margin, upper = POSE_TOL_M, requested_margin
        push = push_to(margin)
        for _ in range(8):
            middle = (margin + upper) / 2
            try:
                candidate = push_to(middle)
            except ValueError:
                upper = middle
            else:
                margin, push = middle, candidate
    joints = np.stack(approach + descend + push)
    clearance = min(
        model.boxes_world(*model.tcp(q)[:2])[..., 2].min() - table_z for q in joints
    )
    if clearance <= POSE_TOL_M:
        raise ValueError("an interpolated joint target violates table clearance")
    actions = np.c_[joints, -np.ones(len(joints))].astype(np.float32)
    return PushPlan(actions, len(approach) + len(descend), float(clearance), margin)


def generate(source: Path | None, seeds: list[int] | None, output: Path) -> None:
    recording, solutions, digest = recording_inputs(PUSH_CUBE, source, seeds)
    model = PandaPushGeometry(PACKAGE_ASSET_DIR / "robots/panda/panda_v2.urdf")
    plans: list[PushPlan] = []
    for seed, qpos, cubes, goal in zip(
        solutions.seeds,
        solutions.qpos0,
        solutions.objects0,
        solutions.goal,
        strict=True,
    ):
        try:
            plans.append(plan_push(model, qpos, cubes[0], goal, recording.control_freq))
        except ValueError as exc:
            raise ValueError(f"cannot plan PushCube seed {seed}: {exc}") from exc
    write_commands(
        output, recording, digest, solutions.seeds, [plan.actions for plan in plans]
    )
    print(
        json.dumps(
            {
                "seeds": solutions.seeds.tolist(),
                "commands_per_seed": [len(plan.actions) for plan in plans],
                "push_start_per_seed": [plan.push_start for plan in plans],
                "min_planned_tip_clearance_mm": 1000
                * min(plan.planned_tip_clearance_m for plan in plans),
                "min_end_cube_goal_margin_mm": 1000
                * min(plan.end_cube_goal_margin_m for plan in plans),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.source, args.seeds, args.output)


if __name__ == "__main__":
    main()
