"""Compose an opt-in camera observation and independent recording view with an MS4 task."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import numpy as np
from numpy.typing import NDArray

from mani_skill.agents.spaces import BoxSpec
from mani_skill.envs import BaseEnv, make
from mani_skill.envs.base_env import EpisodeSnapshot

from ._binding import LiveSource, bind_source
from .camera import BrownConrady, Camera
from .output import CHANNELS, CameraFrame, Channel, rgb_array, validate_request
from .pick_cube import pick_cube_cameras
from .rendering import Backend, make_renderer, resolve_device
from .scene import Appearance, Scene

if TYPE_CHECKING:
    from .newton_renderer import NewtonRenderer
    from .osmesa_renderer import OSMesaRenderer

Observation = dict[str, dict[str, dict[str, Any]]]


def channels_for(mode: str) -> tuple[Channel, ...]:
    """Parse explicit visual channels. RGB-D is the rgb+depth combination."""
    requested = ("rgb", "depth") if mode == "rgbd" else tuple(mode.split("+"))
    if len(set(requested)) != len(requested) or not set(requested) <= set(CHANNELS):
        raise ValueError(f"unsupported visual observation mode {mode!r}")
    return cast(tuple[Channel, ...], requested)


def _describe_camera(camera: Camera) -> dict[str, Any]:
    """Describe the calibrated lens and the rigid transform used to sample rays."""
    intrinsics = camera.intrinsics
    lens = intrinsics.lens
    return {
        "name": camera.name,
        "mount": camera.mount,
        "width": intrinsics.width,
        "height": intrinsics.height,
        "K": intrinsics.matrix.tolist(),
        "camera_to_parent_cv": camera.pose.tolist(),
        "near_m": intrinsics.near,
        "far_m": intrinsics.far,
        "lens": type(lens).__name__ if lens is not None else None,
        "distortion": asdict(lens) if isinstance(lens, BrownConrady) else None,
    }


class VisionEnv:
    """Own an existing headless MS4 task and its optional camera resources.

    The native interface keeps the world dimension even for one environment.
    Capture is on demand or after a successful reset or step. It never changes
    rewards, actions, episode counters, reset selection or termination.
    """

    def __init__(
        self,
        env: BaseEnv,
        cameras: Sequence[Camera],
        *,
        obs_mode: str = "rgbd",
        render_mode: Literal["rgb_array"] | None = None,
        record_camera: Camera | None = None,
        renderer: Backend = "newton",
        render_device: str | None = None,
        output: Literal["numpy", "warp"] = "numpy",
        appearance: Appearance | None = None,
        use_cuda_graph: bool = False,
        close_on_init_error: bool = True,
        borrow_observations: bool = False,
    ) -> None:
        """Take ownership on success and normally on failure too.

        Pass close_on_init_error=False only when an outer owner explicitly
        retains the task until the wrapper factory returns successfully.
        """
        with ExitStack() as startup:
            if close_on_init_error:
                startup.callback(env.close)
            if env.render_mode is not None or render_mode not in (None, "rgb_array"):
                raise ValueError(
                    "VisionEnv needs a headless task and supports None or rgb_array"
                )
            if output not in ("numpy", "warp"):
                raise ValueError("choose numpy or warp image output")
            if renderer == "osmesa" and output != "numpy":
                raise ValueError("OSMesa writes NumPy images only")
            self.renderer: Backend = renderer
            self.env = env
            self.cameras = tuple(cameras)
            self.channels = channels_for(obs_mode)
            validate_request(self.cameras, self.channels)
            self.obs_mode = obs_mode
            self.render_mode = render_mode
            self.record_camera = record_camera or self.cameras[0]
            if type(borrow_observations) is not bool or (
                borrow_observations and output != "warp"
            ):
                raise ValueError(
                    "borrow_observations requires Warp output and a boolean flag"
                )
            self.output = output
            self.borrow_observations = borrow_observations
            self.num_envs = env.num_envs
            self._device = render_device
            self._appearance = appearance or Appearance()
            self._use_graph = use_cuda_graph
            self._closed = False
            self._generation = 0
            self._label_history: dict[str, int] = {}
            self._source: LiveSource | None = None
            self._policy: NewtonRenderer | OSMesaRenderer | None = None
            self._recording: NewtonRenderer | OSMesaRenderer | None = None
            startup.callback(self._release)
            self._bind()
            startup.pop_all()

    def _bind(self) -> tuple[LiveSource, NewtonRenderer | OSMesaRenderer]:
        """Compile once per live model, independent of its clock and pose storage."""
        if self._closed:
            raise RuntimeError("visual environment closed, call reset() first")
        if self._source is None or not self._source.is_current(self.env):
            self._release()
            source = bind_source(self.env, tuple(self._label_history.items()))
            device = resolve_device(
                self.renderer, self._device, source.device, self._use_graph
            )
            self._policy = make_renderer(
                source.scene,
                self.cameras,
                renderer=self.renderer,
                device=device,
                channels=self.channels,
                appearance=self._appearance,
                use_cuda_graph=self._use_graph,
            )
            self._source = source
            self._label_history.update(source.scene.labels)
            self._generation += 1
        assert self._policy is not None
        return self._source, self._policy

    def _release(self) -> None:
        """Invalidate before closing. Attempt every cleanup even if one fails."""
        with ExitStack() as cleanup:
            if self._policy is not None:
                cleanup.callback(self._policy.close)
            if self._recording is not None:
                cleanup.callback(self._recording.close)
            self._recording = self._policy = None
            self._source = None

    @property
    def visual_scene(self) -> Scene:
        """Read the current immutable visual description for experiment records."""
        return self._bind()[0].scene

    @property
    def binding_generation(self) -> int:
        """Count successful visual bindings, including rebinds at identical times."""
        self._bind()
        return self._generation

    @property
    def labels(self) -> dict[str, int]:
        """Return the current instance-ID map. Re-read after reconfiguration."""
        return self._bind()[0].scene.labels

    @property
    def action_space(self) -> BoxSpec:
        """Preserve the task's native batched action bounds."""
        return self.env.action_space

    @property
    def single_action_space(self) -> BoxSpec:
        """Return the original task's single-world action specification."""
        return self.env.single_action_space

    @property
    def single_observation_space(self) -> Any:
        """Return the optional Gymnasium space of one host observation."""
        from .gymnasium import observation_space

        return observation_space(self, batched=False)

    @property
    def observation_space(self) -> Any:
        """Return the optional Gymnasium space including the native world axis."""
        from .gymnasium import observation_space

        return observation_space(self, batched=True)

    def capture(self, *, copy: bool = True) -> dict[str, CameraFrame]:
        """Sample live calibrated frames, with optional borrowed device arrays."""
        source, rig = self._bind()
        frame = source.read()
        try:
            return rig.capture(frame, copy=copy)
        except BaseException:
            # A partial draw can leave invalid scratch or graph inputs. Retain
            # the committed task so the caller can retry without another tick.
            self._release()
            raise

    def get_obs(self, *, validate_poses: bool = False) -> Observation:
        """Sample policy images. Borrowed Warp arrays expire on the next policy draw.

        Explicit validation reads the optical matrices on the host, including
        for RGB-only views. Native device observations retain diagnostic values
        and require no extra synchronization by default.
        """
        sampled = self.capture(
            copy=self.output == "warp" and not self.borrow_observations
        )
        images: dict[str, dict[str, Any]] = {}
        for name, frame in sampled.items():
            if validate_poses:
                frame.checked_pose_numpy()
            if self.output == "numpy":
                images[name] = frame.numpy()
            else:
                images[name] = {key: value for key, value in frame.data.items()}
        return {"sensor_data": images}

    def reset(
        self, *, validate_poses: bool = False, **kwargs: Any
    ) -> tuple[Observation, Any]:
        """Forward full or selected resets and sample all worlds after initialization."""
        try:
            _, info = self.env.reset(**kwargs)
        except BaseException:
            if self._source is not None and not self._source.is_current(self.env):
                self._release()
            raise
        self._closed = False
        return self.get_obs(validate_poses=validate_poses), info

    def step(
        self, action: Any, *, validate_poses: bool = False
    ) -> tuple[Observation, Any, Any, Any, Any]:
        """Use the base task's complete control interval before reading any pixels."""
        _, reward, terminated, truncated, info = self.env.step(action)
        return (
            self.get_obs(validate_poses=validate_poses),
            reward,
            terminated,
            truncated,
            info,
        )

    def render(self, *, validate_poses: bool = False) -> NDArray[np.uint8] | None:
        """Return one separate NHWC uint8 recording image per world when requested."""
        if self.render_mode is None:
            return None
        source, rig = self._bind()
        if self._recording is None:
            self._recording = make_renderer(
                source.scene,
                [self.record_camera],
                channels=("rgb",),
                renderer=self.renderer,
                device=str(rig.device),
                appearance=self._appearance,
            )
        frame = source.read()
        try:
            return rgb_array(
                self._recording,
                frame,
                self.record_camera.name,
                validate_pose=validate_poses,
            )
        except BaseException:
            recording, self._recording = self._recording, None
            recording.close()
            raise

    def capture_episode(self) -> EpisodeSnapshot:
        """Use the native episode snapshot. Images are derived data."""
        return self.env.capture_episode()

    def restore_episode(self, snapshot: EpisodeSnapshot) -> None:
        """Restore native state. The next observation always samples the restored poses."""
        self.env.restore_episode(snapshot)

    def get_observation_clock(self) -> dict[str, int | float | list[int]]:
        """Read the optional native clock without sampling or caching a frame.

        A visual rebind after a failed draw is independent of the native scene
        generation. Older cores have no authoritative generation counter.
        """
        clock = getattr(self.env, "get_observation_clock", None)
        if clock is None:
            raise NotImplementedError("the native task has no observation clock")
        return clock()

    def get_runtime_config(self) -> dict[str, Any]:
        """Keep native runtime readback separate from the optical device and modes."""
        source, rig = self._bind()
        config = self.env.get_runtime_config()
        config["vision"] = {
            "binding_generation": self._generation,
            "renderer": self.renderer,
            "obs_mode": self.obs_mode,
            "implementation": type(rig).__name__,
            "driver": getattr(rig, "driver", None),
            "render_device": str(rig.device),
            "pose_device": str(source.device),
            "output": self.output,
            "borrow_observations": self.borrow_observations,
            "channels": list(self.channels),
            "render_mode": self.render_mode,
            "visual_cuda_graph_requested": self._use_graph,
            "visual_cuda_graph_captured": getattr(rig, "cuda_graph_captured", False),
            "appearance": asdict(self._appearance),
            "cameras": [_describe_camera(cam) for cam in self.cameras],
            "record_camera": _describe_camera(self.record_camera)
            if self.render_mode
            else None,
            "labels": source.scene.labels,
        }
        return config

    def close(self) -> None:
        """Release cameras then the owned task. A future full reset can reopen it."""
        if self._closed:
            return
        self._closed = True
        try:
            self._release()
        finally:
            self.env.close()

    def __enter__(self) -> Self:
        """Enter the owning environment scope."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close resources on both success and failure."""
        self.close()


def make_vision(
    env_id: str = "PickCube-v1",
    *,
    cameras: Sequence[Camera] | None = None,
    obs_mode: str = "rgbd",
    render_mode: Literal["rgb_array"] | None = None,
    record_camera: Camera | None = None,
    physics_backend: str = "newton.mj_warp:cpu",
    renderer: Backend = "newton",
    render_device: str | None = None,
    output: Literal["numpy", "warp"] = "numpy",
    borrow_observations: bool = False,
    use_cuda_graph: bool = False,
    appearance: Appearance | None = None,
    **task_options: Any,
) -> VisionEnv:
    """Create an opt-in visual task. Defaults to a single front camera on CPU.

    Pass ordinary task options such as num_envs, control_mode or sim_config
    through unchanged. Choose the sensor device via render_device. The native
    render_backend setting belongs to the base simulator and remains untouched.
    """
    if cameras is None:
        if env_id != "PickCube-v1":
            raise ValueError("specify cameras explicitly for other tasks")
        cameras = pick_cube_cameras()[:1]
    validate_request(cameras, channels_for(obs_mode))
    raw = make(
        env_id,
        physics_backend=physics_backend,
        render_mode=None,
        obs_mode="none",
        **task_options,
    )
    return VisionEnv(
        raw,
        cameras,
        obs_mode=obs_mode,
        render_mode=render_mode,
        record_camera=record_camera,
        renderer=renderer,
        render_device=render_device,
        output=output,
        borrow_observations=borrow_observations,
        appearance=appearance,
        use_cuda_graph=use_cuda_graph,
    )
