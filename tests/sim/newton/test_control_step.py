# Checks one control step of the Newton backend (collision detection, then
# sim_freq / control_freq physics steps) for even and odd step counts, launched kernel by
# kernel and replayed as a captured CUDA graph. A falling box touches nothing, so its
# height follows MuJoCo's semi-implicit Euler step, computed here in float32 as MS4
# stores it: on the CPU MS4 matches that bit for bit; on the GPU fused multiply-adds
# round differently (5.7e-6 m after 1 s at 500 Hz). The float64 solution differs from
# the float32 one by rounding alone, 2.5e-6 m after 1 s at 240 Hz and 1.3e-5 m at 500 Hz.

from typing import Any, cast

import numpy as np
import pytest
import warp as wp

from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.entities.actor import Actor
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

GRAVITY = 9.81
START_HEIGHT = 10.0
FREQUENCIES = [(240, 60), (100, 20), (500, 20)]
"""Physics and control frequencies: 4, 5 and 25 physics steps per control step."""
TOLERANCE = 1e-5
"""Metres, against the float32 step-by-step solution."""


def _falling_box(
    sim_freq: int,
    control_freq: int,
    device: str | None,
    use_cuda_graph: bool = True,
    *,
    refresh: bool = False,
) -> tuple[NewtonSim, Actor]:
    sim = NewtonSim(
        num_envs=1,
        cfg=NewtonSimConfig(
            sim_freq=sim_freq,
            control_freq=control_freq,
            spacing=0.0,
            use_cuda_graph=use_cuda_graph,
            collide_every_substep=refresh,
        ),
        physics_device=device,
    )
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    builder = scene.create_actor_builder()
    builder.add_box_collision(half_size=(0.05, 0.05, 0.05))
    builder.set_initial_pose(Pose((0.0, 0.0, START_HEIGHT)))
    box = builder.build("box")
    sim.compile_physical_scene()
    return sim, box


def _height(box: Actor) -> float:
    return float(cast(np.ndarray[Any, Any], box.pose.numpy())[0, 2])


def _discrete_fall(sim_freq: int, control_freq: int) -> tuple[list[float], float]:
    """What :func:`_fall_then_teleport` should return: semi-implicit Euler in float32,
    v += a dt, then z += v dt, every physics step."""
    dt = np.float32(1.0 / sim_freq)
    a = np.float32(-GRAVITY)
    z, v = np.float32(START_HEIGHT), np.float32(0.0)
    per_control = sim_freq // control_freq
    heights: list[float] = []
    for step in range(1, sim_freq + per_control + 1):
        v = np.float32(v + np.float32(dt * a))
        z = np.float32(z + np.float32(dt * v))
        if step <= sim_freq and step % per_control == 0:
            heights.append(float(z))
        if step == sim_freq:
            z = np.float32(START_HEIGHT)
    return heights, float(z)


def _fall_then_teleport(
    sim_freq: int, control_freq: int, device: str | None, use_cuda_graph: bool = True
) -> tuple[list[float], float]:
    """Heights after each control step of one second of falling, and after one more
    control step that starts from the box moved back to the start height (keeping its
    velocity)."""
    sim, box = _falling_box(sim_freq, control_freq, device, use_cuda_graph)
    heights: list[float] = []
    for _ in range(control_freq):
        sim.control_step()
        heights.append(_height(box))
    box.set_pose(Pose((0.0, 0.0, START_HEIGHT)))
    sim.control_step()
    after_teleport = _height(box)
    sim.close()
    return heights, after_teleport


def _check_discrete(
    sim_freq: int, control_freq: int, heights: list[float], after_teleport: float
) -> None:
    expected, expected_after = _discrete_fall(sim_freq, control_freq)
    np.testing.assert_allclose(heights, expected, rtol=0, atol=TOLERANCE)
    assert abs(after_teleport - expected_after) < TOLERANCE


@pytest.mark.parametrize(("sim_freq", "control_freq"), FREQUENCIES)
def test_free_fall_follows_the_discrete_solution(
    sim_freq: int, control_freq: int
) -> None:
    heights, after_teleport = _fall_then_teleport(sim_freq, control_freq, None)
    _check_discrete(sim_freq, control_freq, heights, after_teleport)


@pytest.mark.parametrize(("sim_freq", "control_freq"), FREQUENCIES)
def test_control_step_keeps_the_state_buffer(sim_freq: int, control_freq: int) -> None:
    # A captured graph reads the buffer it was captured with, so the state Python holds
    # must be the same buffer at the start of every control step.
    sim, _ = _falling_box(sim_freq, control_freq, None)
    state = sim.state
    for _ in range(3):
        sim.control_step()
        assert sim.state is state
    sim.close()


@pytest.mark.gpu_sim
@pytest.mark.parametrize(("sim_freq", "control_freq"), FREQUENCIES)
def test_cuda_graph_matches_kernel_by_kernel_launches(
    sim_freq: int, control_freq: int
) -> None:
    if not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    graph = _fall_then_teleport(sim_freq, control_freq, "cuda:0", True)
    launches = _fall_then_teleport(sim_freq, control_freq, "cuda:0", False)
    # No contact, so the GPU result does not depend on the order of atomic sums.
    assert graph == launches
    _check_discrete(sim_freq, control_freq, *graph)


@pytest.mark.gpu_sim
def test_capturing_the_graph_does_not_advance_the_simulation_time() -> None:
    if not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    sim, _ = _falling_box(100, 20, "cuda:0")
    assert sim.sim_time == 0.0
    sim.control_step()
    assert sim.sim_time == pytest.approx(1 / 20)
    sim.close()


def _cube_on_ground(
    collide_every_substep: bool,
    device: str | None,
    contacts_per_world: int = NewtonSimConfig.contacts_per_world,
) -> tuple[NewtonSim, Actor]:
    """A 4 cm cube 1 cm above the ground, 240/60 Hz."""
    sim = NewtonSim(
        num_envs=1,
        cfg=NewtonSimConfig(
            spacing=0.0,
            collide_every_substep=collide_every_substep,
            contacts_per_world=contacts_per_world,
        ),
        physics_device=device,
    )
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    ground = scene.create_actor_builder()
    ground.add_plane_collision()
    ground.build_static("ground")
    builder = scene.create_actor_builder()
    builder.add_box_collision(half_size=(0.02, 0.02, 0.02))
    builder.set_initial_pose(Pose((0.0, 0.0, 0.03)))
    cube = builder.build("cube")
    sim.compile_physical_scene()
    return sim, cube


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu_sim)]
)
def test_four_contact_budget_retains_all_twelve_friction_rows(device: str) -> None:
    if device == "cuda" and not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    sim, _ = _cube_on_ground(True, device, contacts_per_world=4)
    try:
        for _ in range(30):
            sim.control_step()
        data = cast(Any, sim)._solver.mjw_data
        assert data.nacon.numpy().tolist() == [4]
        assert data.nefc.numpy().tolist() == [12]
        assert data.overflow.numpy().tolist() == [0]
        rows = data.contact.efc_address.numpy()[:4, :3]
        np.testing.assert_array_equal(np.sort(rows.ravel()), np.arange(12))
    finally:
        sim.close()


@pytest.mark.parametrize("collide_every_substep", [False, True])
def test_collision_detection_runs_once_per_control_step_or_per_physics_step(
    collide_every_substep: bool,
) -> None:
    sim, _ = _cube_on_ground(collide_every_substep, None)
    pipeline = cast(Any, sim)._collision_pipeline
    collide = pipeline.collide
    calls: list[int] = []

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return collide(*args, **kwargs)

    pipeline.collide = counting
    sim.control_step()
    sim.close()
    assert len(calls) == (4 if collide_every_substep else 1)


@pytest.mark.parametrize("collide_every_substep", [False, True])
def test_cube_lands_and_rests_with_either_contact_rate(
    collide_every_substep: bool,
) -> None:
    sim, cube = _cube_on_ground(collide_every_substep, None)
    for _ in range(60):
        sim.control_step()
    height = _height(cube)
    sim.close()
    assert abs(height - 0.02) < 1e-3


@pytest.mark.gpu_sim
def test_cuda_graph_with_contacts_at_every_physics_step() -> None:
    if not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    sim, cube = _cube_on_ground(True, "cuda:0")
    for _ in range(60):
        sim.control_step()
    height = _height(cube)
    sim.close()
    assert abs(height - 0.02) < 1e-3


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu_sim)]
)
def test_standalone_steps_refresh_contacts_and_preserve_graph_input(
    device: str,
) -> None:
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    sim, cube = _cube_on_ground(True, device)
    try:
        state = sim.state
        for _ in range(241):
            sim.physics_step()
        assert sim.sim_time == pytest.approx(241 / 240)
        assert sim.state is state
        assert abs(_height(cube) - 0.02) < 1e-3
        cube.pose = Pose([0, 0, 1])
        sim.control_step()
        assert sim.state is state
        assert sim.sim_time == pytest.approx(245 / 240)
        assert 0.99 < _height(cube) < 1.0
    finally:
        sim.close()


@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize("hz", [180, 240])
def test_split_capture_uses_one_control_interval(
    monkeypatch: pytest.MonkeyPatch, refresh: bool, hz: int
) -> None:
    """Splitting off collision must preserve tick order, buffer identity and host state."""
    sim, actor = _falling_box(hz, 60, "cpu", refresh=refresh)
    try:
        log: list[str] = []
        pipeline = sim._collision_pipeline
        collide = pipeline.collide
        advance = sim.physics_step
        before = sim.state

        def record(*args: Any, **kwargs: Any) -> Any:
            log.append("contact")
            return collide(*args, **kwargs)

        def step() -> None:
            log.append("physics")
            advance()

        monkeypatch.setattr(pipeline, "collide", record)
        monkeypatch.setattr(sim, "physics_step", step)
        monkeypatch.setattr(
            sim, "check_capacity", lambda: pytest.fail("unexpected host read")
        )
        pipeline.collide(sim.state, sim._contacts)
        sim._advance_from_contacts()
        n = hz // 60
        assert log == (
            ["contact", "physics"] * n if refresh else ["contact"] + ["physics"] * n
        )
        assert sim.state is before and sim.sim_time == 0
        assert _height(actor) == pytest.approx(
            _discrete_fall(hz, 60)[0][0], abs=TOLERANCE
        )
    finally:
        sim.close()
