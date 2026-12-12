<!-- Records the checked MS4 boundaries, external rendering options and implementation choice. -->

# Vision audit at 6a595cf7

## What runs

Linux CPU probe on the checked-out revision with no display and CUDA hidden.
Python 3.13.5, Newton 1.8.0, Warp 1.19.0, MuJoCo and MuJoCo Warp 3.17.0.
The source import resolved inside the isolated worktree. The shared installation
had pyglet and no Viser, OVRTX, SAPIEN, Torch or Gymnasium. The Gymnasium 1.3.0
extra for these tests was copied from the existing cache to a private import path.
No shared installation or lockfile was changed.

| Probe on PickCube-v1 | Observed before adding vision |
| --- | --- |
| CPU, two worlds, reset seed 42 | State array (2, 42), simulation clock zero, viewer inactive |
| Headless render and capability check | `env.render()` returns None even though `sim.can_render()` returns True |
| `sim.update_sensors()`, `sim.render_rgb_array()` | Both raise NotImplementedError |
| `render_mode="rgb_array"` | NewtonSim raises NotImplementedError |
| `obs_mode="rgb"` | BaseEnv raises ValueError |
| CPU physics plus explicit CUDA renderer | Backend parser raises ValueError before device use |
| Hold, reset world 1, restore prior episode | Counters [1,1], [1,0], [0,0]. Exact restored state. Indexed reset did not advance the clock. |
| Standalone native camera, 127 × 97, eye z = 1 m | Visible cube top at 0.96000004–0.96000016 m. Expected 0.96 m. Raw shape IDs 3 and 35 refer to the two cubes. Global plane ID 65. |

The last row is a feasibility probe on a disposable test environment, with a
refit before each image. It is separate from the public task API. Two resets at
the same simulation time can produce different images. A clock alone cannot be a
cache key.

## Code paths

* [BaseSim](../../mani_skill/sim/core/base_sim.py) declares human and RGB modes
  and three categories of sensor updates. Its update and RGB methods raise, the
  base render dispatcher discards returns, and ambient light is a placeholder.
* [Backend parsing](../../mani_skill/sim/core/utils/backend.py) admits one
  `newton.warp` renderer on the physics device. [BaseEnv](../../mani_skill/envs/base_env.py)
  shares one NewtonSim with [Scene](../../mani_skill/envs/scene.py), which closes
  it once. The constructor already performs a full seed-2026 reset. Reconfigure
  replaces the scene, loads agent and task, compiles physics and render data,
  initializes the robot, then initializes the episode. Episodic observations
  accept state, state_dict and none. Reward uses the state even in none mode.
  [GymnasiumEnv](../../mani_skill/envs/gymnasium.py) accepts one state world and
  enforces indexed-reset and episode-boundary rules.
* [NewtonSim](../../mani_skill/sim/newton/sim.py) compiles one model, replicates
  worlds at the same origin, masks selected statics and adds shared shapes with
  world -1. [Visual records](../../mani_skill/sim/newton/builders/actor.py) create
  visible, zero-density geometry separately from invisible collision shapes.
  A body may have many visuals. Static actors can have no body. Collision labels,
  shape names and array indices alone cannot identify instances across worlds.
* The interactive viewer logs state at sim time, applies display spacing and can
  apply forces during physics. Its GL, RTX and Viser constructors are chosen by
  the solver configuration. PickCube requests Viser for human mode. None is a
  policy sensor. No browser server, window or viewer force callback was started.
* A control call normally runs four ticks at 240/60 Hz. The solver swaps buffers
  and repairs their order for odd tick counts and CUDA replay. Read the current
  committed state after the call. A selected reset updates solver history and the
  task hook, returning the full batch. [Snapshots](../../mani_skill/sim/newton/snapshot.py)
  cover the original compiled model, solver history, state and control arrays.
  Episode restore also restores task arrays, counters and RNGs. Re-read poses
  after every restore. Reading a snapshot cannot restore a stale framebuffer.
* [PickCube](../../mani_skill/envs/tasks/pick_cube.py) builds a textured table,
  shared floor and 40 mm cube. Its sampled goal is an array without visual
  geometry. A policy cannot infer that sampled goal from the image alone.
* The [deformable review](../../mani_skill/sim/newton/deformable_compatibility.md)
  separates rest topology, packed particles, display vertices and solver history.
  Changes to vertices must invalidate acceleration data even with a stationary
  root. No MS4 deformable task, coupling law or particle snapshot is available
  on this base. Avoid inferring equal world sizes from packed buffer lengths.

## Prior interfaces and direction

At MS3 checkout `62ff3a58`, `mani_skill/sensors/base_sensor.py` separates
capture, readout and parameters. CameraConfig names a sensor and its optional
mount. Camera.get_params returns intrinsic_cv, extrinsic_cv and cam2world_gl.
MS3 uses SAPIEN textures, shader-specific unpacking and millimetre integer
depth. Its [camera guide](https://maniskill.readthedocs.io/en/latest/user_guide/concepts/sensors.html)
distinguishes policy, recording and GUI cameras. Its
[observations](https://maniskill.readthedocs.io/en/latest/user_guide/concepts/observation.html)
include combined modes and a fused point cloud. Use explicit metre units, xyzw
quaternions, persistent world axes and an organized cloud per camera in this
prototype. Converting an MS3 trajectory requires explicit units and axes.

The [MS4 plans](https://github.com/mani-skill/ManiSkill/discussions/1448),
[progress announcement](https://github.com/mani-skill/ManiSkill/discussions/1475)
and [branch design notes](https://github.com/mani-skill/ManiSkill/blob/ms4-redo-branch/MS4_notes.md)
propose independent simulator and renderer choices, including SAPIEN and OVRTX,
USD and Newton support. These are design goals. No released renderer API or
performance commitment is inferred from them.

## Backend decision

| Option | Fit, cost and evidence |
| --- | --- |
| [Newton SensorCamera 1.8](https://newton-physics.github.io/newton/1.8.0/api/_generated/newton.sensors.SensorCamera.html) | Primary path. Existing [Newton](https://github.com/newton-physics/newton) and [Warp](https://github.com/NVIDIA/warp/blob/main/LICENSE.md) core code uses Apache-2.0. Device arrays, explicit worlds, headless CPU or CUDA ray tracing, textures and forward depth. Requires BVH refresh on motion. Avoid the [deprecated tiled interface](https://newton-physics.github.io/newton/1.8.0/api/_generated/newton.sensors.SensorTiledCamera.html). |
| Independent analytic rays | Small CPU geometry oracle with separate intersection math. No graphics runtime. Restrict claims to tested primitives and workloads. |
| [ViewerViser](https://newton-physics.github.io/newton/1.8.0/api/_generated/newton.viewer.ViewerViser.html) | [Apache-2.0](https://github.com/viser-project/viser/blob/main/LICENSE), browser WebGL and server transport. Good for remote inspection. Would add an optional service and client dependency for camera capture. |
| [ViewerGL](https://newton-physics.github.io/newton/1.8.0/api/_generated/newton.viewer.ViewerGL.html) | Interactive debugging and optional headless context. Requires a working GL stack, [pyglet](https://github.com/pyglet/pyglet) (BSD-3-Clause) and a context/interop strategy for batched readback. ViewerGL itself was not exercised. |
| [Mesa software OpenGL](https://docs.mesa3d.org/drivers/llvmpipe.html) | Independent rasterization path with real headless OSMesa, typed framebuffer attachments and CPU readback. Tested on Mesa 23.2.1. Requires a compatible system libOSMesa and [PyOpenGL](https://pyopengl.sourceforge.net/) (BSD-style license). [Mesa core is MIT](https://docs.mesa3d.org/license.html) with component-specific terms. Keep it optional, with one dedicated graphics thread and explicit process configuration. |
| [ViewerRTX](https://newton-physics.github.io/newton/1.8.0/api/_generated/newton.viewer.ViewerRTX.html) and [OVRTX](https://pypi.org/project/ovrtx/) | USD scene conversion and optional headless RTX rendering. Attractive for high-fidelity recording. Additional GPU runtime and proprietary NVIDIA terms. Do not include its binary in this package. |
| [SAPIEN](https://github.com/haosulab/SAPIEN) | [Apache-2.0 source](https://github.com/haosulab/SAPIEN/blob/master/LICENSE), MS3 batched rendering precedent. Vulkan device, resource mapping and a second scene lifecycle would require qualification. |
| [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) | Apache-2.0 project. Installed 3.17 exposes render, depth and segmentation helpers. Requires its own model and camera description. A solver-specific model would omit the independent Steel path. |

Only measured paths can be compared numerically. RT hardware, CUDA capability,
driver stacks and scene complexity change the tradeoff. Package licenses above
describe the named upstream code, without assuming the same terms for hardware
drivers, assets or separately distributed components.

Choose a renderer-owned copy of visible geometry. Fetch the compiled visual
descriptions once, including mesh attributes and stable world ownership. Transfer
only live transforms at capture time. Keep the renderer's acceleration structures
out of the physics model. Use a second analytic implementation for error checks.
Both sensor families and video capture must be optional from the state task's
point of view.
