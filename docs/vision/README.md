<!-- Explains how to run calibrated MS4 cameras, obtain learning data and verify outputs. -->

# Headless cameras and sensors for MS4

The vision module adds opt-in observations to an existing Newton scene.
The primary path is a private Newton SensorCamera on CPU or CUDA. A second
implementation rasterizes PickCube using software OpenGL on Linux. A small
NumPy ray tracer checks analytic fixtures. The ordinary state environment,
solver, task, dependency declarations and viewer are unchanged. Use
`make_vision` for image observations. The base factory on this revision
still rejects native `obs_mode="rgb"` and `render_mode="rgb_array"`.

[R3 验证](R3.zh-CN.md) · [第二阶段交接](PHASE2.zh-CN.md) · [QA 与复现](QA.zh-CN.md) ·
[生命周期](LIFECYCLE.zh-CN.md) · [资产](ASSETS.md) · [几何](GEOMETRY.md) ·
[性能](PERFORMANCE.zh-CN.md) · [视觉训练](LEARNING.zh-CN.md) ·
[接口评审](INTERFACES.md) · [USD 顺序问题与修复](USD-ORDER.zh-CN.md) ·
[腕部相机回归](QA-07.zh-CN.md) · [联合验收](../ms4-validation/joint-r2.zh-CN.md)

[第一阶段归档](DELIVERY.zh-CN.md) · [Plan](PLAN.md) · [Audit and selection](AUDIT.md) · [Integration](INTEGRATION.md) ·
[Measured results](RESULTS.md) · [Acceptance](ACCEPTANCE.md) ·
[Development log](DEVELOPMENT.md) · [Machine-readable results](measurements.json)

For a run with asset verification, timestamped camera data and replay, see
[the integrated PickCube workflow](../ms4-validation/integration.md).

## Start on Linux

Run commands from the repository root in the existing MS4 environment with
the Newton extra. The measurements used Python 3.13.5, Warp 1.19, Newton
1.8 and MuJoCo / MuJoCo Warp 3.17. Use a separate environment for optional
packages. No display or viewer is needed. On shared machines, select an idle
GPU before making it visible. CPU-only processes may get Warp's CUDA
initialization warning when CUDA is hidden.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
unset DISPLAY WAYLAND_DISPLAY
export CUDA_VISIBLE_DEVICES=''
python -m examples.vision.export --out /tmp/ms4-cameras --width 320 --height 240
```

The following example uses two cameras per world, image observations only,
and a separate lazy recording camera. The native wrapper always keeps the
world dimension. It owns the task and closes both renderers on scope exit.

```python
import numpy as np

from mani_skill.vision.env import make_vision
from mani_skill.vision.pick_cube import pick_cube_cameras

with make_vision(
    num_envs=3,
    cameras=pick_cube_cameras(160, 120),
    obs_mode="rgb+depth+segmentation+pointcloud",
    render_mode="rgb_array",
    record_camera=pick_cube_cameras(320, 240)[0],
    control_mode="pd_joint_delta_pos",
) as env:
    obs, info = env.reset(seed=42)
    rgb = obs["sensor_data"]["front"]["rgb"]
    assert rgb.shape == (3, 120, 160, 3)
    snap = env.capture_episode()
    obs, reward, terminated, truncated, info = env.step(np.zeros((3, 8), np.float32))
    step_image = obs["sensor_data"]["wrist"]["depth"]
    assert step_image.shape == (3, 120, 160, 1)
    video = env.render()
    assert video is not None and video.shape == (3, 240, 320, 3)
    partial, _ = env.reset(env_idx=[2, 0], seed=[19, 37])
    np.testing.assert_array_equal(partial["sensor_data"]["wrist"]["depth"][1], step_image[1])
    env.restore_episode(snap)
    np.testing.assert_array_equal(env.get_obs()["sensor_data"]["front"]["rgb"], rgb)
    print(env.labels, env.get_runtime_config()["vision"]["render_device"])
```

The default task is PickCube-v1 with one 160 × 120 front camera on CPU.
`obs_mode="rgbd"` abbreviates `"rgb+depth"`. Select any individual channel
or join distinct channel names with `+`. Every camera has its own H and W.
Pass calibrated cameras explicitly for other tasks. Unsupported geometry or
a missing mount fails explicitly. Only PickCube and the listed fixtures
have been qualified.

## Data contract

Read `obs["sensor_data"][camera_name][channel]`. Every sample refers to a
single committed state. The native channels are contiguous in the last dimension.

| Channel | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `rgb` | N × H × W × 3 | uint8 | Display RGB, red first, 0–255 |
| `depth` | N × H × W × 1 | float32 | Forward optical z in metres |
| `segmentation` | N × H × W × 1 | int32 | Positive instance ID, 0 for invalid or background |
| `pointcloud` | N × H × W × 3 | float32 | Organized world XYZ in metres, one cloud per camera |

A ray contributes only if its nearest visible hit is inside the inclusive
axial range `[near, far]`. A foreground hit closer than `near` occludes the
surface behind it. All channels are zero for invalid pixels. Use `depth > 0`
or `segmentation > 0` as the validity mask. A black object or a point at the
world origin can be valid. Depth differs from ray length away from the optical
axis. It also differs from MS3's millimetre encoding and GL window depth.

`env.labels` first assigns batch-wide IDs to sorted instance names. Within
the same wrapper, existing IDs remain reserved across rebinds. A new wrapper
starts an independent table. Mesh parts of one link share an ID. Each finger
has its own ID. World copies of a name share that ID. Save the label table
and world index with the image. Optional semantic annotations are separate.

## Configure and inspect a camera

The optical pose is a 4 × 4 column-vector **camera-to-parent** transform.
The parent is the world for a fixed camera or the named rigid body for a
moving mount. Use the robot's actual link transform. No assumption about
a universal robot base or gripper axis is necessary.

```python
import numpy as np
from mani_skill.vision import Camera, Intrinsics, change_optical_frame, look_at
from mani_skill.vision.env import make_vision

cal = Intrinsics(160, 120, fx=145, fy=148, cx=78.25, cy=61.5, near=0.015, far=1.0)
wrist = Camera(
    "wrist",
    cal,
    look_at((0.05, 0, 0.05), (0, 0, 0.22), (0, -1, 0)),
    mount="panda/panda_hand",
)
with make_vision(cameras=[wrist], obs_mode="depth+pointcloud") as env:
    env.reset(seed=42)
    frame = env.capture()["wrist"]
    values, params = frame.numpy(), frame.parameters()
    camera_to_world = np.linalg.inv(params["extrinsic_cv"][0])
    np.testing.assert_allclose(
        change_optical_frame(camera_to_world), params["cam2world_gl"][0], atol=2e-6
    )
    z = values["depth"][0, ..., 0]
    v, u = np.nonzero(z > 0)
    xyz = cal.unproject(np.column_stack((u, v)), z[v, u], camera_to_world)
    np.testing.assert_allclose(xyz, values["pointcloud"][0, v, u], atol=2e-6)
```

- The PickCube world uses metres with z up. Warp poses use xyz followed by
  quaternion xyzw. Link-relative camera poses compose as
  `T_world_camera = T_world_link @ T_link_camera`. For a robot-base point
  use `p_cv = extrinsic_cv @ T_world_base @ p_base` in homogeneous coordinates.
- OpenCV uses +x right, +y down, +z forward. The upper-left pixel centre is
  (0, 0). For positive z and an ideal lens, `u = fx*x/z + cx` and
  `v = fy*y/z + cy`. `from_fov` takes vertical radians and centres the lens
  at ((W−1)/2, (H−1)/2). `project` accepts off-image points at positive z.
  `rays` gives directions with optical z equal to one.
- OpenGL eye axes point right, up and backward. Right-multiply a camera-to-world
  matrix by `diag(1, -1, -1, 1)` to switch between CV and GL. The pinhole
  `projection_gl` uses [-1, 1] NDC with pixel-centre offsets. Recover image
  coordinates with `u = (x_ndc + 1)*W/2 - 0.5` and
  `v = (1 - y_ndc)*H/2 - 0.5`.
- `frame.parameters()` downloads detached `intrinsic_cv` (N,3,3),
  `extrinsic_cv` (N,4,4, world to camera) and `cam2world_gl` (N,4,4).
  The native `frame.camera_to_world` uses CV axes. `frame.time` is the global
  simulation clock. The per-world episode counter comes from the task.
- For a calibrated `BrownConrady(k1, k2, p1, p2, k3)` lens, Newton uses
  per-pixel inverse rays. The [inverse checks](GEOMETRY.md#r3-lens-inversion)
  reject nonfinite values, failed convergence and uncertain invertibility
  across the sampled ray disk. Nonlinear lenses have no single GL projection.
  A custom lens implements `distort` and `undistort` on normalized xy arrays.
  Save custom lens parameters separately.

## Choose a renderer and device

Use `physics_backend` for the solver, `renderer` for the image generator and
`render_device` for its device. Keep the native task's `render_backend` unchanged.
Newton cameras follow physics by default. OSMesa defaults to CPU. CPU↔CUDA
transfers synchronize pose buffers, which can cost more than rendering a small
image. One CUDA device has been qualified. Multi-GPU combinations are untested.

| Choice | Qualified features | Limits |
| --- | --- | --- |
| `renderer="newton"` | Headless CPU and CUDA RGB, axial depth, instance IDs, XYZ, varied resolutions, textures, directional lighting, shadows, pinhole and calibrated Brown–Conrady distortion within the checked domain | Visible Newton primitives and triangle meshes. Tested rigid tasks and synthetic surfaces. No transparent compositing, multi-bounce lighting or RT hardware claim. |
| `renderer="osmesa"` | Mesa llvmpipe on Linux, CPU arrays, same four channels, opaque boxes, planes, indexed meshes, decoded RGB(A) textures, rigid mounts and multiple worlds | One GL thread, sequential world draws, linear pinhole, no shadows, CUDA buffers, nonlinear lens, dynamic surfaces or analytic curved primitives. Requires an OSMesa-capable system. |
| [ReferenceRenderer](../../mani_skill/vision/reference.py) | Independent NumPy intersections, flat colours for front-facing boxes, planes, spheres, cylinders and capsules | Low-level fixture oracle. Cannot render the Panda meshes. |
| ViewerViser, ViewerGL, ViewerRTX, OVRTX, SAPIEN and MuJoCo Warp renderer | [Audited candidates](AUDIT.md) | No qualified sensor adapter or benchmark here. |

### CUDA

Select an idle device externally after checking utilization, processes and memory.
Within that single-device process use `cuda:0`. This example requests owned
Warp images, so later observations cannot change previous policy inputs.

```python
from mani_skill.vision.env import make_vision
from mani_skill.vision.pick_cube import pick_cube_cameras

with make_vision(
    num_envs=64,
    physics_backend="newton.mj_warp:cuda:0",
    render_device="cuda:0",
    cameras=pick_cube_cameras(128, 96)[:1],
    output="warp",
    obs_mode="rgbd",
    use_cuda_graph=True,
) as env:
    first, _ = env.reset(seed=42)
    image = first["sensor_data"]["front"]["rgb"]
    assert image.device.is_cuda
    second, *_ = env.step(None)
    assert image.ptr != second["sensor_data"]["front"]["rgb"].ptr
```

`output="warp"` affects the image channels. Actions, rewards, flags and info
follow native MS4 conventions. For tensor interop a DLPack consumer can share
the Warp allocation. The tests checked aliasing with Warp itself. No PyTorch
installation or end-to-end device policy is assumed. Acquire explicit host
copies using `frame.numpy()`. `env.capture(copy=False)` borrows renderer memory,
which expires on the next capture of those views or close. Consume it on the
same stream or establish explicit synchronization before reuse.

Visual CUDA Graph replay is independent of the physics graph. It requires a
rigid scene, same CUDA device for input and output, fixed camera shapes and
the complete configured set in order. Subsets run eagerly. A changed source
pointer triggers a warm-up and recapture. Keep graph setup and camera binding
outside measured steps. See [results](RESULTS.md) for borrowed and owned times.

### Software OpenGL

Use a fresh process with PyOpenGL and a system libOSMesa capable of GLSL 3.30.
This optional mode is explicitly selected before the first OpenGL import.
The example also limits the software worker pool on a shared Linux host.

```bash
CUDA_VISIBLE_DEVICES='' PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 \
GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1 \
python -m examples.vision.export --renderer osmesa --out /tmp/ms4-osmesa
```

The backend takes the current GL context on its creating thread. Keep that
thread dedicated to these captures and close on the same thread. Each
renderer owns a context, an offscreen framebuffer and mesh buffers. Rebinding
a different sensor or recording camera explicitly selects its context.
The two backends use different shading and edge rules. Compare geometry
and visible labels independently of image appearance.

## Observe, view or record

**Policy.** `reset` and `step` produce new owned observations. The underlying
PickCube task uses `obs_mode="none"` and computes its own native rewards and
boundaries. The visual dictionary contains only sensor data. For the optional
Gymnasium extra a single-world adapter removes only N and preserves every
channel axis. No global environment registration occurs.

```python
from mani_skill.vision.env import make_vision
from mani_skill.vision.gymnasium import VisionGymnasiumEnv

with VisionGymnasiumEnv(make_vision(obs_mode="rgbd", render_mode="rgb_array")) as gym_env:
    obs, _ = gym_env.reset(seed=42)
    assert gym_env.observation_space.contains(obs)
    assert gym_env.render().shape == (120, 160, 3)
    action = gym_env.action_space.sample()  # one bounded float32 action
    obs, reward, terminated, truncated, info = gym_env.step(action)
```

The native wrapper exposes a batched `observation_space` and an unbatched
`single_observation_space` for host output if Gymnasium is available. The
Gymnasium adapter requires an episodic task, one world and NumPy output.
Pass a single float32 array within the declared action bounds. Gymnasium
checks the supplied array with `Box.contains` before control. It rejects
float64 and out-of-range actions without conversion, clipping or a physics
tick. You can correct a rejected input and try again.

The adapter checks each optical pose from the same draw, including RGB-only
observations and recording. A nonfinite frame pose raises `ValueError` naming
the camera. If a valid action reached control, a failed observation may
follow a committed action. Call `reset()` after a control or capture error
during step, an interrupted native reset, termination or truncation. A
second step raises `ResetNeeded` until reset succeeds. A recording failure
leaves the policy clock unchanged.

For selected resets or raw diagnostics use `VisionEnv`. By default Newton
keeps invalid-pose sentinels in native frames (nonfinite pose, black RGB,
NaN depth and world points, segmentation −1). They are diagnostic data
outside ordinary Gymnasium spaces. Use `frame.checked_pose_numpy()` or
`frame.parameters()` to check explicitly. The optional `validate_poses=True`
on native reset, step, get_obs or render also requests host pose checks.
A native user can retry `get_obs()` at a committed step without replaying it.

**Recording.** Enable `render_mode="rgb_array"` and optionally set
`record_camera`. A dedicated RGB renderer is allocated at first render.
Native recording returns NHWC uint8 on the host. It respects the configured
control rate, does not step physics and cannot overwrite borrowed policy
buffers. Without a recording mode, `render()` returns None. A second
renderer costs extra memory. For a state policy that needs just occasional
frames, keep its existing environment and bind a single camera directly.

```python
from mani_skill.envs import make
from mani_skill.vision import make_renderer, rgb_array
from mani_skill.vision.newton_source import NewtonSource
from mani_skill.vision.pick_cube import pick_cube_cameras

task = make("PickCube-v1", physics_backend="newton.mj_warp:cpu")
try:
    task.reset(seed=42)
    source = NewtonSource(task)
    cameras = pick_cube_cameras(160, 120)[:1]
    with make_renderer(source.scene, cameras, channels=("rgb",)) as recorder:
        task.step(None)
        frame = rgb_array(recorder, source.read(), "front")
        assert frame.shape == (1, 120, 160, 3)
finally:
    task.close()
```

**Viewer.** Native human-mode viewers remain interactive debugging tools.
The camera wrapper owns a headless environment. No viewer callbacks, GUI
display offsets, browser clients or interaction forces enter sensor data.

## Reproduce the experiments

Use a new output directory to keep recordings from different settings separate.
The exporter writes one subdirectory per camera. It uses OpenCV for PNG
encoding and imageio with an available H.264 encoder when video is requested.

```bash
out=$(mktemp -d)
python -m examples.vision.export --out "$out/images" --video-steps 48
python -m examples.vision.train_pixels --mode rgb --out "$out/policies"
python -m examples.vision.train_pixels --mode rgbd --out "$out/policies"
python -m examples.vision.randomization
python -m benchmarks.vision.geometry --out "$out/geometry.json"
python -m benchmarks.vision.throughput --worlds 1 --repeats 24 --out "$out/cpu.json"
python -m pytest tests/vision -q -m 'not gpu_sim'
```

- `manifest.json` contains the label map, mount, display palette, seed, camera
  model, K, valid depth range and the depth-preview percentile endpoints.
  `sensor.npz` stores raw HWC channels and single-view calibration matrices
  for world zero. `rgb.png` is lossless, `ids.png` is uint16 for this small
  label set, and `depth.png` and `segmentation.png` are previews. Do not use a
  colourized depth image for geometry. `world.ply` stores valid float32 XYZ,
  uint8 RGB and int32 instance labels in little-endian order. The overview
  recording starts after the first command. The three stills precede it.
- Training is a minimal NumPy policy-gradient experiment, with 8 × 8 pooling,
  a linear policy and a squashed Gaussian. The code saves initial and updated
  weights, held features and update statistics. The generated goal has no
  visible marker in the original task. This example validates the training
  loop without claiming task convergence or full goal observability.
- The randomization example changes per-instance display colours and light
  direction using a separate random stream. Only detached policy input gets
  example noise. See [integration](INTEGRATION.md) for extension points.
- With the optional OpenGL environment variables from above, rerun the CPU
  tests and pass `--renderer osmesa` to either benchmark. Without those
  variables the OpenGL-specific tests skip. Gymnasium tests likewise require
  the Gymnasium extra. Look at the skip reasons before counting coverage.

After checking device load and exposing **one** idle GPU in a fresh process,
use these additional commands. The GPU index in the process is zero.

```bash
out=$(mktemp -d)
python -m pytest tests/vision -m gpu_sim -q
python -m benchmarks.vision.geometry --physics newton.mj_warp:cuda:0 \
  --device cuda:0 --out "$out/geometry-gpu.json"
python -m benchmarks.vision.throughput --physics newton.mj_warp:cuda:0 \
  --device cuda:0 --worlds 64 --render-graph --repeats 30 --out "$out/gpu.json"
```

Inspect the [measurement definitions and limitations](RESULTS.md) before
comparing speed. The largest measured run used 1024 worlds instead of 64.
`--views 2`, `--channels rgb depth segmentation pointcloud`, `--copy`
and `--shadows` change the workload. The throughput program saves individual
synchronized samples, allocator statistics, cold binding and first-frame
costs as well as warmed medians.
