"""Replay physical Panda joint targets and preserve the exact plan used in each trace."""

import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from grasp_cases import case_digest


def scene_digest():
    data = Path(__file__).with_name("scene.json").read_text(encoding="utf-8")
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def panda_action(qtarget, lower, upper):
    """Encode seven absolute arm targets and one physical finger target."""
    action = np.array(qtarget, dtype=np.float32, copy=True)
    low, high = float(np.asarray(lower).item()), float(np.asarray(upper).item())
    if not low - 1e-7 <= action[-1] <= high + 1e-7:
        raise ValueError(f"Finger target {action[-1]} outside [{low}, {high}]")
    action[-1] = np.clip(2 * (action[-1] - low) / (high - low) - 1, -1, 1)
    return action


def run_replay(
    plan_path,
    output_path,
    backend,
    read_state,
    step,
    *,
    finger_armatures,
    case=None,
    cube_mass_kg=None,
    initial_cube_pose=None,
    physics_device=None,
    cuda_graph=None,
):
    """Apply command i on [i/hz, (i+1)/hz); state i is sampled before that command."""
    plan_path, output_path = Path(plan_path), Path(output_path)
    # Hash the bytes actually loaded, even if a plan is replaced concurrently.
    raw = plan_path.read_bytes()
    scene = json.loads(Path(__file__).with_name("scene.json").read_text())
    with np.load(BytesIO(raw), allow_pickle=False) as plan:
        targets = plan["q_target"]
        times, phases = plan["t_s"], plan["phase"]
        hz = int(plan["control_hz"])
        if hz != scene["control_hz"] or int(plan["physics_hz"]) != scene["physics_hz"]:
            raise ValueError("Plan frequencies differ from the scene")
        if str(plan["scene_sha256"].item()) != scene_digest():
            raise ValueError("The plan was generated for a different scene")
    n = len(targets)
    if (
        n == 0
        or targets.shape != (n, 8)
        or phases.shape != (n,)
        or not np.isfinite(targets).all()
    ):
        raise ValueError("Invalid target or phase array")
    np.testing.assert_allclose(times, np.arange(n) / hz, rtol=0, atol=1e-7)

    states = [read_state()]
    for target in targets:
        step(target)
        states.append(read_state())
    trace = {key: np.array([s[key] for s in states]) for key in states[0]}
    for key in trace:
        if not np.isfinite(trace[key]).all():
            raise ValueError(f"{backend}: non-finite {key}")
    for field, size in (
        ("qpos", 9),
        ("cube_pose", 7),
        ("tcp_pose", 7),
        ("left_pose", 7),
        ("right_pose", 7),
        ("drive_target", 8),
    ):
        if trace[field].shape != (n + 1, size):
            raise ValueError(f"{backend}: {field} must have shape {(n + 1, size)}")
    np.testing.assert_allclose(
        trace["drive_target"][1:],
        targets,
        rtol=0,
        atol=2e-6,
        err_msg=f"{backend}: drive readback differs from the frozen plan",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    case_fields = {}
    if case is not None:
        if cube_mass_kg is None or initial_cube_pose is None:
            raise ValueError("Case runs must record actual cube mass and spawn pose")
        case_fields = dict(
            case=case,
            case_sha256=case_digest(case),
            cube_mass_kg=float(cube_mass_kg),
            initial_cube_pose=np.asarray(initial_cube_pose).reshape(7),
        )
    device_fields = {}
    if physics_device is not None:
        device_fields = dict(physics_device=physics_device, cuda_graph=cuda_graph)
    np.savez_compressed(
        output_path,
        **trace,
        t_state_s=np.arange(n + 1) / hz,
        t_s=times,
        phase=phases,
        q_target=targets,
        backend=backend,
        finger_armatures=np.asarray(finger_armatures).reshape(2),
        plan_sha256=hashlib.sha256(raw).hexdigest(),
        scene_sha256=scene_digest(),
        **case_fields,
        **device_fields,
    )
