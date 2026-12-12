"""Public observation boundaries shared by the task, the simulator and cameras."""

import json
from typing import Any, cast

import numpy as np
import pytest
import warp as wp

from mani_skill.envs import make
from mani_skill.vision.env import VisionEnv
from mani_skill.vision.newton_source import NewtonSource
from mani_skill.vision.pick_cube import pick_cube_cameras


@pytest.mark.parametrize("solver", ["mj_warp", "steel"])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu_sim)]
)
def test_clock_tracks_the_bound_scene(solver: str, device: str) -> None:
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA required")
    gpu = device.startswith("cuda")
    env = make("PickCube-v1", num_envs=3, physics_backend=f"newton.{solver}:{device}")
    try:
        with VisionEnv(
            env, pick_cube_cameras(64, 48), obs_mode="rgbd", use_cuda_graph=gpu
        ) as view:
            clock = view.get_observation_clock
            assert clock() == {
                "scene_generation": 1,
                "physics_steps": 0,
                "sim_time_seconds": 0.0,
                "elapsed_steps": [0, 0, 0],
            }
            initial = view.get_runtime_config()["vision"]
            assert initial["obs_mode"] == "rgbd"
            assert initial["visual_cuda_graph_requested"] is gpu
            assert initial["visual_cuda_graph_captured"] is False
            original, _ = view.reset(seed=7)
            assert (
                view.get_runtime_config()["vision"]["visual_cuda_graph_captured"] is gpu
            )
            saved = view.capture_episode()
            view.step(None)
            then = clock()
            view.reset(env_idx=[2, 0], seed=[1, 3])
            assert then["elapsed_steps"] == [1, 1, 1]
            assert clock()["elapsed_steps"] == [0, 1, 0]
            assert clock()["physics_steps"] == then["physics_steps"] == 4
            env.scene.physics_sim.physics_step()
            after = clock()
            assert after["physics_steps"] == 5
            assert after["elapsed_steps"] == [0, 1, 0]
            for frame in view.capture().values():
                assert frame.time == after["sim_time_seconds"] == 5 / 240
            assert json.loads(json.dumps(after, allow_nan=False)) == after == clock()
            view.restore_episode(saved)
            assert clock()["physics_steps"] == 0
            current = view.get_obs()
            for name, channels in original["sensor_data"].items():
                for key, image in channels.items():
                    np.testing.assert_array_equal(
                        current["sensor_data"][name][key], image
                    )
            prior = NewtonSource(env)
            view.reset(seed=7, reconfigure=True)
            assert clock()["scene_generation"] == 2
            assert clock()["physics_steps"] == 0
            with pytest.raises(RuntimeError, match="closed|reconfigured"):
                prior.read()
            with pytest.raises(ValueError, match="original"):
                view.restore_episode(saved)
        with pytest.raises(RuntimeError, match="closed"):
            env.get_observation_clock()
        env.reset()
        assert env.get_observation_clock()["scene_generation"] == 3
    finally:
        env.close()


@pytest.mark.parametrize("manual", [False, True])
def test_observers_reject_incomplete_ticks(
    manual: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = make("PickCube-v1", physics_backend="newton.mj_warp:cpu")
    try:
        sim = env.scene.physics_sim
        source = NewtonSource(env)
        pipeline = cast(Any, sim)._collision_pipeline
        collide = pipeline.collide
        calls: list[int] = []

        def inspect(*args: Any, **kwargs: Any) -> Any:
            calls.append(sim.physics_steps)
            with pytest.raises(RuntimeError, match="boundary"):
                env.get_observation_clock()
            with pytest.raises(RuntimeError, match="boundary"):
                source.read()
            if len(calls) == 1:
                raise RuntimeError("interrupted before solving")
            return collide(*args, **kwargs)

        monkeypatch.setattr(pipeline, "collide", inspect)
        step = sim.physics_step if manual else sim.control_step
        with pytest.raises(RuntimeError, match="interrupted"):
            step()
        assert env.get_observation_clock()["physics_steps"] == 0
        step()
        assert calls == [0, 0]
        assert env.get_observation_clock()["physics_steps"] == (1 if manual else 4)
    finally:
        env.close()
