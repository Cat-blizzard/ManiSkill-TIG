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
        np.testing.assert_allclose(env.cube.pose.numpy()[:, 2], [0.05, 0.68])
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


def test_episode_hook_receives_selected_worlds_options_and_seeds() -> None:
    class RandomizedCube(PickCube):
        def _initialize_episode(
            self,
            env_idx: Sequence[int] | None = None,
            options: dict[str, Any] | None = None,
        ) -> None:
            super()._initialize_episode(env_idx, options)
            if env_idx and options and "offset" in options:
                x = [
                    self._batched_episode_rng[i].random() + options["offset"]
                    for i in env_idx
                ]
                self.cube.set_pose(Pose([[v, 0, 0.05] for v in x]), env_idx)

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
        env.fail_setup = True
        with pytest.raises(RuntimeError, match="scene setup"):
            env.reset(reconfigure=True)
        assert not env.scene.physics_sim.actors
        env.fail_setup = False
        env.reset()
        np.testing.assert_allclose(env.cube.pose.numpy()[0, :3], [0, 0, 0.05])
    finally:
        env.close()
