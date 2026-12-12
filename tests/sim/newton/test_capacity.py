"""Exercise real buffer exhaustion with and without a CUDA graph."""

from typing import Any, Literal, cast

import mujoco_warp  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import pytest
import warp as wp

from mani_skill.envs.scene import ManiSkillScene
from mani_skill.sim.core.entities.actor import Actor
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.newton.capacity import NewtonCapacityError
from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig

DEVICES = [
    ("cpu", False),
    pytest.param("cuda:0", False, id="cuda-eager", marks=pytest.mark.gpu_sim),
    pytest.param("cuda:0", True, id="cuda-graph", marks=pytest.mark.gpu_sim),
]


def _platform(
    device: str,
    graph: bool,
    contacts_per_world: int,
    constraint_rows: int | None,
    *,
    warnings: Literal["backend", "summary"] = "backend",
    iterations: int = 30,
) -> tuple[NewtonSim, Actor]:
    sim = NewtonSim(
        num_envs=2,
        cfg=NewtonSimConfig(
            sim_freq=240,
            control_freq=60,
            spacing=1.0,
            use_cuda_graph=graph,
            collide_every_substep=True,
            contacts_per_world=contacts_per_world,
            constraint_rows_per_world=constraint_rows,
            check_capacity=True,
            iteration_warnings=warnings,
            solver_iterations=iterations,
        ),
        physics_device=device,
    )
    scene = ManiSkillScene(physics_sim=sim, render_sim=sim)
    platform = scene.create_actor_builder()
    platform.add_box_collision(half_size=(0.05, 0.05, 0.01))
    platform.build_static("platform")
    builder = scene.create_actor_builder()
    builder.add_box_collision(half_size=(0.02, 0.02, 0.02))
    builder.set_initial_pose(Pose((-1.0, 0.0, 0.029)))
    cube = builder.build("cube")
    sim.compile_physical_scene()
    return sim, cube


@pytest.mark.parametrize("device,graph", DEVICES)
@pytest.mark.parametrize("budget", ["contacts", "rows", "normal", "summary_rows"])
def test_capacity_accumulates_a_transient_overflow(
    device: str, graph: bool, budget: str
) -> None:
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    sim, cube = _platform(
        device,
        graph,
        contacts_per_world=1
        if budget == "contacts"
        else NewtonSimConfig.contacts_per_world,
        constraint_rows=1 if budget in ("rows", "summary_rows") else None,
        warnings="summary" if budget == "summary_rows" else "backend",
    )
    try:
        assert (sim._control_step_graph is not None) == graph
        sim.control_step()
        # World 1 moves by 25 cm per substep and overlaps the 10 cm platform
        # once, at the start of the second substep of its second control step.
        cube.set_pose(Pose((-0.25, 0.0, 0.029)), env_idx=[1])
        cube.set_linear_velocity(
            wp.array([[60.0, 0.0, 0.0]], dtype=wp.vec3, device=device), env_idx=[1]
        )
        if budget == "normal":
            sim.control_step()
        else:
            with pytest.raises(NewtonCapacityError) as exc:
                sim.control_step()
            if budget == "contacts":
                assert "CONTACT_PIPELINE shared pool at physics step 6" in str(
                    exc.value
                )
                assert "SOLVER_NCONMAX shared pool at physics step 6" in str(exc.value)
                assert "rigid_contact_max=2" in str(exc.value)
            else:
                assert "NEFC: world 1 at physics step 6" in str(exc.value)
                assert "njmax=1 per world" in str(exc.value)
                assert "world 0" not in str(exc.value)
        monitor = cast(Any, sim._capacity_monitor)
        assert monitor.observables.overflow.numpy().tolist() == [0, 0]
        assert sim.sim_time == pytest.approx(8 / 240)
        assert (
            sim.get_runtime_config()["iteration_flags_since_compile"]["world_steps"]
            == 16
        )
    finally:
        sim.close()


@pytest.mark.parametrize("value", [0, -1, 2.5, True])
def test_constraint_rows_per_world_requires_a_positive_integer(value: Any) -> None:
    with pytest.raises(ValueError, match="constraint_rows_per_world"):
        NewtonSimConfig(constraint_rows_per_world=value)


def test_capacity_options_keep_the_previous_positional_config() -> None:
    config = NewtonSimConfig(0.0, 240, 60, "rtx", 32, False)
    assert config.contacts_per_world == 32
    assert config.use_cuda_graph is False
    assert config.constraint_rows_per_world is None
    assert config.check_capacity is None
    assert config.iteration_warnings == "backend"


def test_summary_cannot_hide_solver_limits() -> None:
    with pytest.raises(ValueError, match="check_capacity"):
        NewtonSimConfig(iteration_warnings="summary", check_capacity=False)
    with pytest.raises(ValueError, match="iteration_warnings"):
        NewtonSimConfig(iteration_warnings=cast(Any, "off"))


@pytest.mark.parametrize("device,graph", DEVICES)
def test_summary_collects_real_iteration_limits(device: str, graph: bool) -> None:
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    # An impact can converge on its first tick. Compare the summary with
    # MJWarp's per-step flags in the unmodified run, including the first hit.
    hits: list[int] = []
    modes: tuple[Literal["backend", "summary"], ...] = ("backend", "summary")
    for mode in modes:
        sim, cube = _platform(device, graph, 128, None, warnings=mode, iterations=1)
        try:
            cube.set_pose(Pose((0.0, 0.0, 0.024)), env_idx=[1])
            cube.set_linear_velocity(
                wp.array([[0.0, 0.0, -1.0]], dtype=wp.vec3, device=device), env_idx=[1]
            )
            if mode == "backend":
                monitor = cast(Any, sim._capacity_monitor)
                for tick in range(1, 5):
                    sim.physics_step()
                    raw = monitor.observables.overflow.numpy()
                    if int(raw[1]) & int(mujoco_warp.OverflowType.ITERATIONS):
                        hits.append(tick)
                assert hits
            else:
                sim.control_step()
            report = sim.get_runtime_config()
            assert report["compiled"]["iteration_warning_prints"] == {
                "ITERATIONS": mode == "backend",
                "LS_ITERATIONS": mode == "backend",
            }
            assert report["compiled"]["capacity_check"]
            flags = report["iteration_flags_since_compile"]
            assert flags["world_steps"] == 8
            assert flags["ITERATIONS"] == {
                "worlds": 1,
                "world_steps": len(hits),
                "first": {"world": 1, "physics_step": hits[0]},
            }
        finally:
            sim.close()


@pytest.mark.parametrize(
    "value", [-1, True, float("nan"), float("inf"), 1e39, 1e-50, "bad"]
)
def test_invalid_solver_tolerances(value: Any) -> None:
    with pytest.raises(ValueError, match="solver_tolerance"):
        NewtonSimConfig(solver_tolerance=value)
    with pytest.raises(ValueError, match="line_search_tolerance"):
        NewtonSimConfig(line_search_tolerance=value)


def test_iteration_flags_are_distinct_from_capacity_failures() -> None:
    sim, _ = _platform("cpu", False, 128, None)
    try:
        monitor = cast(Any, sim._capacity_monitor)
        iters = int(mujoco_warp.OverflowType.ITERATIONS)
        search = int(mujoco_warp.OverflowType.LS_ITERATIONS)
        for flags in ([0, search], [iters | search, iters], [0, 0]):
            monitor.observables.overflow.assign(np.array(flags, np.int32))
            monitor.sample()
            monitor.check()
        stats = sim.get_runtime_config()["iteration_flags_since_compile"]
        assert stats == {
            "world_steps": 6,
            "ITERATIONS": {
                "world_steps": 2,
                "worlds": 2,
                "first": {"world": 0, "physics_step": 2},
            },
            "LS_ITERATIONS": {
                "world_steps": 2,
                "worlds": 2,
                "first": {"world": 1, "physics_step": 1},
            },
        }
        assert sim.get_runtime_config()["iteration_flags_since_compile"] == stats
    finally:
        sim.close()
