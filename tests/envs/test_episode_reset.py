"""Episode state and resource ownership through the public environment API."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
import warp as wp

from mani_skill.envs.make import make
from mani_skill.envs.tasks.pick_cube import PickCube
from mani_skill.sim.core.pose import Pose


def test_partial_reset_isolates_cube_state_and_rng() -> None:
    env = make(
        "PickCube-v1",
        num_envs=2,
        physics_backend="newton.mj_warp:cpu",
        render_backend="newton.warp:cpu",
    )
    assert isinstance(env, PickCube)
    try:
        env.cube.pose = Pose([[0, 0, 0.31], [0, 0, 0.68]])
        env.cube.linear_velocity = wp.array(
            [[0.21, 0, 0.11], [0.52, 0, 0.42]], dtype=wp.vec3f, device="cpu"
        )
        env.cube.angular_velocity = wp.array(
            [[1, 0, 0], [0, 2, 0]], dtype=wp.vec3f, device="cpu"
        )
        other_rng = env._batched_episode_rng[1]  # pyright: ignore[reportPrivateUsage]
        env.reset(seed=7, options={"env_idx": [0]})
        np.testing.assert_allclose(
            env.cube.pose.numpy()[:, 2], [env.cube_half_size, 0.68]
        )
        np.testing.assert_allclose(
            env.cube.linear_velocity.numpy(), [[0, 0, 0], [0.52, 0, 0.42]]
        )
        np.testing.assert_allclose(
            env.cube.angular_velocity.numpy(), [[0, 0, 0], [0, 2, 0]]
        )
        assert other_rng is env._batched_episode_rng[1]  # pyright: ignore[reportPrivateUsage]
        draw = env._batched_episode_rng[0].random()  # pyright: ignore[reportPrivateUsage]
        env.reset(seed=7)
        assert draw == env._batched_episode_rng[0].random()  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(ValueError, match="all environments"):
            env.reset(env_idx=[1], reconfigure=True)
        with pytest.raises(ValueError, match="duplicates"):
            env.reset(env_idx=[0, 0])
    finally:
        sim: Any = env.scene.physics_sim
        env.close()
        env.close()
        assert not sim._compiled and not hasattr(sim, "_solver")  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu_sim)]
)
def test_pick_cube_restores_workspace_only_in_reset_worlds(device: str) -> None:
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    env = PickCube(
        num_envs=2,
        physics_backend=f"newton.mj_warp:{device}",
        render_backend=f"newton.warp:{device}",
    )
    try:
        assert env.agent is not None
        robot = env.agent.robot
        original, _ = env.reset(seed=7)
        table = env.table.pose.numpy().copy()
        root = robot.pose.numpy().copy()
        env.table.pose = Pose((0, 0, -2))
        moving = wp.array([[0.1, 0.2, 0.3]], dtype=wp.vec3f, device=device)
        env.table.linear_velocity = moving
        env.table.angular_velocity = moving
        robot.set_root_pose(Pose((-0.5, 0.1, 0.0)))
        moved_table = env.table.pose.numpy().copy()
        moved_root = robot.pose.numpy().copy()
        before = env.get_obs()
        assert isinstance(before, np.ndarray)

        obs, _ = env.reset(seed=7, env_idx=[0])
        np.testing.assert_array_equal(env.table.pose.numpy()[0], table[0])
        np.testing.assert_array_equal(robot.pose.numpy()[0], root[0])
        np.testing.assert_array_equal(env.table.pose.numpy()[1], moved_table[1])
        np.testing.assert_array_equal(robot.pose.numpy()[1], moved_root[1])
        for velocity in (env.table.linear_velocity, env.table.angular_velocity):
            np.testing.assert_allclose(velocity.numpy(), [[0, 0, 0], [0.1, 0.2, 0.3]])
        np.testing.assert_array_equal(obs[0], original[0])
        np.testing.assert_array_equal(obs[1], before[1])

        env.reset(seed=7)
        np.testing.assert_array_equal(env.table.pose.numpy(), table)
        np.testing.assert_array_equal(robot.pose.numpy(), root)
        np.testing.assert_array_equal(env.table.linear_velocity.numpy(), 0)
        np.testing.assert_array_equal(env.table.angular_velocity.numpy(), 0)
        for _ in range(12):
            env.step(None)
        np.testing.assert_allclose(env.cube.pose.numpy()[:, 2], 0.02, atol=0.002)
    finally:
        env.close()


def test_episode_hook_receives_selected_worlds_options_and_seeds() -> None:
    class RandomizedCube(PickCube):
        def _initialize_episode(
            self,
            env_idx: Sequence[int] | None = None,
            options: dict[str, Any] | None = None,
        ) -> None:
            x = None
            if env_idx and options and "offset" in options:
                x = [
                    self._batched_episode_rng[i].random() + options["offset"]
                    for i in env_idx
                ]
            super()._initialize_episode(env_idx, options)
            if x is not None:
                self.cube.set_pose(
                    Pose([[v, 0, self.cube_half_size] for v in x]), env_idx
                )

    env = RandomizedCube(
        num_envs=2,
        physics_backend="newton.mj_warp:cpu",
        render_backend="newton.warp:cpu",
    )
    try:
        env.reset(seed=[11, 22], env_idx=[1, 0], options={"offset": 0.2})
        xs = env.cube.pose.numpy()[:, 0].copy()
        np.testing.assert_allclose(
            xs, [np.random.default_rng(s).random() + 0.2 for s in (22, 11)]
        )
        env.reset(seed=[11], env_idx=[1], options={"offset": 0.3})
        np.testing.assert_allclose(env.cube.pose.numpy()[:, 0], xs + [0.0, 0.1])
    finally:
        env.close()


def test_reconfigure_can_retry_after_scene_setup_fails() -> None:
    class FallibleCube(PickCube):
        fail_setup = False

        def _load_scene(self) -> None:
            super()._load_scene()
            if self.fail_setup:
                raise RuntimeError("injected scene setup error")

    env = FallibleCube(
        physics_backend="newton.mj_warp:cpu", render_backend="newton.warp:cpu"
    )
    try:
        expected = env.cube.pose.numpy().copy()
        env.fail_setup = True
        with pytest.raises(RuntimeError, match="scene setup"):
            env.reset(reconfigure=True)
        assert not env.scene.physics_sim.actors
        env.fail_setup = False
        env.reset(seed=2026)
        np.testing.assert_array_equal(env.cube.pose.numpy(), expected)
    finally:
        env.close()


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu_sim)]
)
def test_contact_reset_matches_a_fresh_world(device: str) -> None:
    import mujoco_warp  # pyright: ignore[reportMissingTypeStubs]

    from benchmarks.scenes.basic import HALF, rest_case
    from benchmarks.scenes.env import ParityEnv

    class RestingCube(ParityEnv):
        def _initialize_episode(
            self,
            env_idx: Sequence[int] | None = None,
            options: dict[str, Any] | None = None,
        ) -> None:
            super()._initialize_episode(env_idx, options)
            cube = self.parity_actors["cube"]
            cube.set_pose(Pose((0, 0, HALF), device=device), env_idx)
            zero = wp.zeros(1, dtype=wp.vec3f, device=device)
            cube.set_linear_velocity(zero, env_idx)
            cube.set_angular_velocity(zero, env_idx)

    def build() -> Any:
        # Isolate the solver's cube/ground history from the robot's contacts.
        return RestingCube(rest_case(0.064).spec, num_envs=2, device=device)

    def state(env: Any) -> Any:
        cube = env.parity_actors["cube"]
        return np.column_stack(
            (
                cube.pose.numpy(),
                cube.linear_velocity.numpy(),
                cube.angular_velocity.numpy(),
            )
        )

    def forces(sim: Any) -> tuple[Any, Any]:
        d = sim._solver.mjw_data
        count = int(d.nacon.numpy()[0])
        with wp.ScopedDevice(device):
            warp: Any = wp
            mjw: Any = mujoco_warp
            ids = warp.array(np.arange(count, dtype=np.int32), dtype=int)
            force = warp.zeros(count, dtype=wp.spatial_vector)
            mjw.contact_force(sim._solver.mjw_model, d, ids, True, force)
        return d.contact.worldid.numpy()[:count], force.numpy()

    env, fresh, uninterrupted = build(), build(), build()
    try:
        sim: Any = env.scene.physics_sim
        data = sim._solver.mjw_data
        initial = Pose([[0.2, 0.1, 0.22], [0.1, 0.1, 0.21]])
        env.parity_actors["cube"].set_pose(initial)
        uninterrupted.parity_actors["cube"].set_pose(initial)
        for _ in range(26):
            env.step(None)
            uninterrupted.step(None)
        warm = data.qacc_warmstart.numpy().copy()
        times = data.time.numpy().copy()
        earlier = state(env)
        worlds, contact_forces = forces(sim)
        for world in (0, 1):
            assert np.any(warm[world]) and times[world] > 0
            assert np.linalg.norm(contact_forces[worlds == world]) > 0

        env.reset(seed=2026, env_idx=[0])
        np.testing.assert_array_equal(data.qacc_warmstart.numpy()[0], 0)
        np.testing.assert_array_equal(data.qacc_warmstart.numpy()[1], warm[1])
        np.testing.assert_array_equal(data.time.numpy(), [0, times[1]])
        np.testing.assert_array_equal(state(env)[1], earlier[1])
        _, current = forces(sim)
        np.testing.assert_array_equal(current[worlds == 0], 0)
        np.testing.assert_array_equal(current[worlds == 1], contact_forces[worlds == 1])
        for _ in range(30):
            env.step(None)
            fresh.step(None)
            uninterrupted.step(None)
            np.testing.assert_allclose(state(env)[0], state(fresh)[0], atol=1e-7)
            np.testing.assert_allclose(
                state(env)[1], state(uninterrupted)[1], atol=1e-7
            )

        env.reset(seed=2026)
        np.testing.assert_array_equal(data.qacc_warmstart.numpy(), 0)
        np.testing.assert_array_equal(data.time.numpy(), 0)
        assert (
            data.nacon.numpy()[0] == sim._contacts.rigid_contact_count.numpy()[0] == 0
        )
        fresh.reset(seed=2026, reconfigure=True)
        for _ in range(10):
            env.step(None)
            fresh.step(None)
            np.testing.assert_allclose(state(env), state(fresh), atol=1e-7)
    finally:
        env.close()
        fresh.close()
        uninterrupted.close()


def test_reset_restores_non_robot_inputs_only_in_selected_worlds() -> None:
    from benchmarks.scenes.env import ParityEnv
    from benchmarks.scenes.force_limit import rig_scene

    env = ParityEnv(rig_scene(), num_envs=2, device="cpu")
    try:
        sim: Any = env.scene.physics_sim
        data = sim._solver.mjw_data
        fields = ("joint_f", "joint_act", "joint_target_q", "joint_target_qd")
        for field in fields:
            getattr(sim.control, field).fill_(2.0)
        for array in (data.qfrc_applied, data.xfrc_applied, data.ctrl):
            values = array.numpy()
            values.fill(3.0)
            array.assign(values)
        env.reset(env_idx=[1])
        for field in fields:
            actual = getattr(sim.control, field).numpy().reshape(2, -1)
            initial = getattr(sim.model, field).numpy().reshape(2, -1)
            np.testing.assert_array_equal(actual[0], 2.0)
            np.testing.assert_array_equal(actual[1], initial[1])
        for array in (data.qfrc_applied, data.xfrc_applied, data.ctrl):
            np.testing.assert_array_equal(array.numpy()[0], 3.0)
            np.testing.assert_array_equal(array.numpy()[1], 0.0)
        env.reset()
        for field in fields:
            np.testing.assert_array_equal(
                getattr(sim.control, field).numpy(), getattr(sim.model, field).numpy()
            )
    finally:
        env.close()
