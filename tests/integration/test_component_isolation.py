"""An asset recorder and an on-demand camera rig must not change task execution."""

from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from mani_skill.asset_manager import AssetRecorder
from mani_skill.envs import BaseEnv, make
from mani_skill.sim.newton.sim import NewtonSimConfig
from mani_skill.vision.env import VisionEnv
from mani_skill.vision.pick_cube import pick_cube_cameras

Trace = dict[str, NDArray[Any]]


def rollout(
    engine: str,
    worlds: int,
    device: str,
    *,
    assets: bool,
    vision: bool,
    graph: bool = False,
) -> Trace:
    """Collect public outputs for one fixed schedule, including reset and replay."""
    backend = "newton.steel" if engine == "steel" else "newton.mj_warp"
    config = (
        NewtonSimConfig(integrator="discrete", viewer_backend="viser")
        if engine == "discrete"
        else None
    )

    def build() -> BaseEnv:
        return make(
            "PickCube-v1",
            physics_backend=f"{backend}:{device}",
            sim_config=config,
            control_mode="pd_joint_delta_pos",
            num_envs=worlds,
            max_episode_steps=3,
        )

    recorder = AssetRecorder() if assets else None
    raw = recorder.build_environment(build, "panda", "table") if recorder else build()
    env: BaseEnv | VisionEnv = raw
    trace: Trace = {}
    try:
        if vision:
            env = VisionEnv(
                raw,
                pick_cube_cameras(64, 48),
                obs_mode="rgb+depth+segmentation+pointcloud",
                render_mode="rgb_array",
                use_cuda_graph=graph,
            )

        def sample(label: str, obs: Any, info: dict[str, Any]) -> None:
            clock = env.get_observation_clock()
            state = raw.get_obs()
            assert isinstance(state, np.ndarray) and raw.agent is not None
            trace[label + "/state"] = state.copy()
            targets = cast(
                NDArray[np.float32], raw.agent.robot.get_drive_targets().numpy()
            )
            trace[label + "/target"] = targets.copy()
            trace[label + "/elapsed"] = np.asarray(clock["elapsed_steps"])
            trace[label + "/clock"] = np.asarray(
                [
                    clock["scene_generation"],
                    clock["physics_steps"],
                    clock["sim_time_seconds"],
                ]
            )
            for key, value in info.items():
                trace[f"{label}/info/{key}"] = np.asarray(value).copy()
            if isinstance(env, VisionEnv):
                assert set(obs) == {"sensor_data"}
                assert set(obs["sensor_data"]) == {"front", "wrist"}
                for name, data in obs["sensor_data"].items():
                    for channel, image in data.items():
                        assert image.shape[:3] == (worlds, 48, 64)
                        assert np.isfinite(image).all()
                        if channel == "segmentation":
                            ids = np.unique(np.asarray(image, dtype=np.int32))
                            assert set(ids) <= {0, *env.labels.values()}
                        # Keep one world for comparing policy pixels after a rebuild.
                        if label in ("initial", "rebuilt", "restored", "saved"):
                            trace[f"{label}/camera/{name}/{channel}"] = image[0].copy()
            else:
                np.testing.assert_array_equal(state, obs)

        def advance(name: str, action: NDArray[np.float32]) -> None:
            obs, reward, done, truncated, info = env.step(action)
            sample(name, obs, info)
            trace[name + "/reward"] = reward.copy()
            trace[name + "/done"] = done.copy()
            trace[name + "/truncated"] = truncated.copy()

        sample("initial", *env.reset(seed=23))
        rng = np.random.default_rng(33)
        # Generate a complete sequence per world. The first world's commands
        # are identical at every batch size.
        actions = (
            rng.uniform(-0.2, 0.2, (worlds, 3, *raw.single_action_space.shape))
            .astype(np.float32)
            .swapaxes(0, 1)
        )
        advance("saved", actions[0])
        saved = env.capture_episode()
        advance("next", actions[1])
        if isinstance(env, VisionEnv):
            recording = env.render()
            assert recording is not None and recording.shape == (worlds, 48, 64, 3)
        selected = [worlds - 1, 0] if worlds >= 3 else [worlds - 1]
        sample("selected", *env.reset(seed=10, env_idx=selected))
        advance("mixed", actions[2])
        expected = np.ones(worlds, dtype=bool)
        expected[selected] = False
        np.testing.assert_array_equal(trace["mixed/truncated"], expected)
        env.restore_episode(saved)
        sample("restored", env.get_obs(), raw.get_info())
        advance("replay", actions[1])
        sample("redraw", *env.reset())

        def rebuild() -> BaseEnv:
            sample("rebuilt", *env.reset(seed=23, reconfigure=True))
            return raw

        if recorder:
            digest = recorder.manifest()["manifest_sha256"]
            recorder.build_environment(rebuild, "panda", "table")
            assert recorder.manifest()["manifest_sha256"] == digest
        else:
            rebuild()
        runtime = env.get_runtime_config()
        compiled = runtime["simulation"]["compiled"]
        assert compiled["integrator"] == (
            "symplectic_euler" if engine == "steel" else engine
        )
        if vision:
            assert runtime["vision"]["visual_cuda_graph_captured"] is graph
        for key in list(trace):
            if key.startswith("initial/camera/"):
                np.testing.assert_array_equal(
                    trace[key], trace[key.replace("initial/", "rebuilt/")]
                )
            if key.startswith("saved/camera/"):
                np.testing.assert_array_equal(
                    trace[key], trace[key.replace("saved/", "restored/")]
                )
        np.testing.assert_array_equal(trace["saved/state"], trace["restored/state"])
        np.testing.assert_array_equal(trace["initial/state"], trace["rebuilt/state"])
        return trace
    finally:
        env.close()


@pytest.mark.parametrize("engine", ["implicitfast", "discrete", "steel"])
def test_cpu_components_preserve_task(engine: str) -> None:
    baseline = rollout(engine, 3, "cpu", assets=False, vision=False)
    for assets, vision in [(True, False), (False, True), (True, True)]:
        candidate = rollout(engine, 3, "cpu", assets=assets, vision=vision)
        for key, expected in baseline.items():
            if key.endswith(("/state", "/reward", "/target")):
                np.testing.assert_allclose(
                    candidate[key], expected, atol=2e-5, rtol=0, err_msg=key
                )
            else:
                np.testing.assert_array_equal(candidate[key], expected, err_msg=key)
