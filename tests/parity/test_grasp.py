# Checks layer 2's grasp (benchmarks/scenes/grasp.py): its metrics, the stored plan and
# replays, that the finger settings reach MuJoCo Warp, and the cause of the explained
# differences (benchmarks/layers/grasp.py), so that a change in it is noticed.

from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest

from benchmarks.layers import grasp as layer
from benchmarks.report import REFERENCE_DIR, Context
from benchmarks.scenes import grasp
from benchmarks.scenes.env import ParityEnv
from benchmarks.tolerances import GRASP

CLOSE, LIFT, LOWER, RETREAT, END = 2, 12, 16, 19, 20
MARKS = {
    "reach": 0,
    "close": CLOSE,
    "lift": LIFT,
    "shake": 14,
    "lower": LOWER,
    "release": 17,
    "retreat": RETREAT,
    "end": END,
}


def _run(fingers: list[tuple[float, float]], z: list[float]) -> grasp.GraspRun:
    """A synthetic run of END + 1 frames; the cube at the origin in xy."""
    assert len(fingers) == len(z) == END + 1
    cube = np.zeros((END + 1, 3))
    cube[:, 2] = z
    return grasp.GraspRun(
        cube=cube, in_tcp=np.zeros((END + 1, 3)), fingers=np.array(fingers)
    )


def test_metrics_of_a_held_cube() -> None:
    q = [(0.04, 0.04)] * 3 + [(0.03, 0.025)] + [(0.0195, 0.0195)] * 17
    z = [0.02] * 13 + [0.1, 0.2, 0.2, 0.1] + [0.02] * 4
    values = grasp.metrics(_run(q, z), MARKS)
    assert values["finger_gap"] == pytest.approx(0.005)
    assert values["penetration_max"] == pytest.approx(0.001)
    assert values["slip"] == 0.0
    assert not values["dropped"]
    assert values["lifted_max_z"] == pytest.approx(0.2)


def test_metrics_of_a_dropped_cube() -> None:
    q = [(0.04, 0.04)] * 3 + [(0.02, 0.02)] * 18
    z = [0.02] * 13 + [0.1] + [0.02] * 7
    run = _run(q, z)
    run.in_tcp[14:, 2] = 0.08
    values = grasp.metrics(run, MARKS)
    assert values["dropped"]
    assert values["slip"] == pytest.approx(0.08)


@pytest.mark.parametrize(
    ("field", "frame", "bad"),
    [("fingers", 9, np.nan), ("in_tcp", LIFT, np.inf), ("cube", END, -np.inf)],
)
def test_grasp_metrics_reject_nonfinite_trajectory(
    field: str, frame: int, bad: float
) -> None:
    run = _run([(0.02, 0.02)] * (END + 1), [0.02] * (END + 1))
    getattr(run, field)[frame, 0] = bad
    with pytest.raises(ValueError, match=rf"{field} is non-finite at frame {frame}"):
        grasp.metrics(run, MARKS)


def test_grasp_metrics_reject_truncated_replay() -> None:
    run = _run([(0.02, 0.02)] * (END + 1), [0.02] * (END + 1))
    run.fingers = run.fingers[:-1]
    with pytest.raises(ValueError, match="fingers has shape"):
        grasp.metrics(run, MARKS)


def test_grasp_rejects_bad_height_in_another_world() -> None:
    run = _run([(0.02, 0.02)] * (END + 1), [0.02] * (END + 1))
    heights = np.full((2, END + 1), 0.02)
    heights[1, LOWER] = np.nan
    run.heights = heights
    with pytest.raises(ValueError, match=rf"heights is non-finite at frame {LOWER}"):
        grasp.metrics(run, MARKS)
    with pytest.raises(ValueError, match=rf"height is non-finite at frame {LOWER}"):
        layer._dropped(heights, MARKS)


def test_grasp_plan_rejects_nonfinite_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "plan.npz"
    run = _run([(0.02, 0.02)] * (END + 1), [0.02] * (END + 1))
    actions = np.zeros((END, 8))
    actions[3, 0] = np.nan
    frames = run.to_npz()
    np.savez(
        path,
        allow_pickle=False,
        cube=frames["cube"],
        fingers=frames["fingers"],
        in_tcp=frames["in_tcp"],
        marks=np.array([MARKS[name] for name in grasp.SEGMENTS]),
        actions=actions,
    )
    monkeypatch.setattr(layer, "ms3_result", Mock(return_value=path))
    context = Context(
        suite="quick",
        work_dir=tmp_path,
        reference_dir=tmp_path,
        ms3_python=None,
        record_ms3=False,
        gpu=None,
    )
    with pytest.raises(ValueError, match="actions is non-finite at frame 3"):
        layer.plan(context)


def test_dropped_reads_any_world() -> None:
    held = np.array([0.02] * 13 + [0.1, 0.2, 0.2, 0.1] + [0.02] * 4)
    fallen = np.array([0.02] * 13 + [0.1] + [0.02] * 7)
    never = np.full(END + 1, 0.02)
    assert [grasp.dropped(z, MARKS) for z in (held, fallen, never)] == [
        False,
        True,
        False,
    ]


def test_flip_offsets() -> None:
    offsets = np.asarray(layer.flip_offsets())
    assert offsets.shape == (5, 3)
    assert np.allclose(np.linalg.norm(offsets, axis=1), 1e-6)
    assert np.all(offsets[:, 2] == 0)
    assert len({tuple(o) for o in offsets.tolist()}) == 5


def test_the_stored_plan_and_its_replay() -> None:
    plan = np.load(REFERENCE_DIR / "grasp" / "plan.npz")
    marks = plan["marks"]
    assert len(marks) == len(grasp.SEGMENTS)
    assert np.all(np.diff(marks) > 0)
    actions = plan["actions"]
    assert actions.shape == (marks[-1], 8)
    # Gripper: open while reaching, closed from closing to release.
    close, release = marks[1], marks[5]
    assert np.all(actions[:close, 7] == 1.0)
    assert np.all(actions[close:release, 7] == -1.0)
    assert np.all(actions[release:, 7] == 1.0)
    planned = grasp.GraspRun.from_npz(plan)
    replay = grasp.GraspRun.from_npz(
        np.load(REFERENCE_DIR / layer.stored_name(grasp.PLAN_MASS, "cpu"))
    )
    assert np.abs(replay.cube - planned.cube).max() <= 1e-6
    values = grasp.metrics(planned, dict(zip(grasp.SEGMENTS, marks.tolist())))
    assert not values["dropped"]
    assert values["lifted_max_z"] > grasp.LIFT


def test_finger_settings_reach_mujoco_warp() -> None:
    env = ParityEnv(
        grasp.grasp_scene(grasp.PLAN_MASS),
        num_envs=1,
        device="cpu",
        control_mode="pd_joint_pos",
    )
    try:
        env.reset()
        fingers = grasp.FingerSet(
            "test",
            armature=0.1,
            solimp=(0.99, 0.99, 0.001, 0.5, 2.0),
            pad_friction=1.15,
        )
        grasp.apply_finger_set(env, fingers)
        sim: Any = env.scene.physics_sim
        solver: Any = sim._solver  # pyright: ignore[reportPrivateUsage]
        model = solver.mjw_model
        to_dof = solver.mjc_jnt_to_newton_dof.numpy()[0]
        dofs = grasp._finger_dofs(env)  # pyright: ignore[reportPrivateUsage]
        joints = [int(np.flatnonzero(to_dof == dof)[0]) for dof in dofs]
        dofadr = model.jnt_dofadr.numpy()[joints]
        assert np.allclose(model.dof_armature.numpy()[..., dofadr], 0.1)
        assert np.allclose(
            model.jnt_solimp.numpy()[..., joints, :], (0.99, 0.99, 0.001, 0.5, 2.0)
        )
        robot: Any = cast(Any, env.agent).robot
        bodies = np.concatenate(
            [
                robot.find_link_by_name(n).body_indices.numpy()
                for n in grasp.FINGER_LINKS
            ]
        )
        shapes = np.flatnonzero(np.isin(sim.model.shape_body.numpy(), bodies))
        assert len(shapes) > 0
        assert np.allclose(sim.model.shape_material_mu.numpy()[shapes], 1.15)
        # The finger shapes MuJoCo Warp collides with (not every Newton shape is one).
        to_shape = solver.mjc_geom_to_newton_shape.numpy()[0]
        geoms = np.flatnonzero(np.isin(to_shape, shapes))
        assert len(geoms) > 0
        assert np.allclose(model.geom_friction.numpy()[..., geoms, 0], 1.15)
    finally:
        env.close()


def test_set_a_drops_the_cube_and_set_b_holds_it_as_explained() -> None:
    # benchmarks/layers/grasp.py explains set A's numbers with M1 report 5.5's light
    # fingers; set B (armature 0.1), M1's recommended setting, keeps the cube.
    plan = np.load(REFERENCE_DIR / "grasp" / "plan.npz")
    marks: dict[str, int] = dict(
        zip(grasp.SEGMENTS, plan["marks"].tolist(), strict=True)
    )
    a = grasp.metrics(
        grasp.run_ms4(plan["actions"], grasp.PLAN_MASS, grasp.SET_A, 1, "cpu"), marks
    )
    b = grasp.metrics(
        grasp.run_ms4(plan["actions"], grasp.PLAN_MASS, grasp.SET_B, 1, "cpu"), marks
    )
    assert layer.KNOWN[(grasp.SET_A.name, "dropped")] == layer.SOFT_FINGERS
    assert a["dropped"]
    assert a["penetration_mean"] > 10 * GRASP["penetration_max"].value
    assert not b["dropped"]
    # Set B's explained excess: the closing impact, then about 1.2 mm per finger.
    assert layer.KNOWN[(grasp.SET_B.name, "penetration_max")] == layer.FINGER_IMPACT
    assert 2e-3 < b["penetration_mean"] < 6e-3
    assert b["penetration_max"] < 2e-2
