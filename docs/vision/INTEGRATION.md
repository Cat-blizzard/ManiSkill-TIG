<!-- Defines the current vision boundary and narrow requests for a later public integration. -->

# Integrating visual sensors with a running MS4 scene

For the current integration, read the [Phase 2 update](#phase-2-update),
[capability inventory](INTERFACES.md) and [version matrix](PHASE2.zh-CN.md).
Private fields below describe the fallback on the pinned core. When a
public read check or static-shape accessor is present, the adapter uses it.

## Ownership

The vision branch adds files only under `mani_skill/vision`, `tests/vision`,
`examples/vision`, `benchmarks/vision` and `docs/vision`. No public MS4
methods, registered task, dependency constraints or defaults were modified.
This prototype composes with the existing state task. All optical resources
can be omitted by using the original environment factory.

| Owner | Responsibility |
| --- | --- |
| Native task and simulator | Build actors, integrate physics, handle resets, restore snapshots, compute rewards, expose the committed state and own any interactive viewer |
| [NewtonSource](../../mani_skill/vision/newton_source.py) | Export visible topology once, resolve instance names and read fresh transform references at each boundary |
| [Scene](../../mani_skill/vision/scene.py) | Immutable bodies, visual geometry, materials, optional display surfaces, world membership, instance labels and mount lookup |
| `SceneFrame` | Borrowed physics poses, simulation seconds and optional packed display vertices from exactly one source binding |
| [Camera](../../mani_skill/vision/camera.py) | Calibrated rays and a child-to-parent optical transform independent of the renderer |
| [Renderer](../../mani_skill/vision/output.py) | Convert a `SceneFrame` to named `CameraFrame` batches, own private acceleration, scratch, output and graphics resources |
| [VisionEnv](../../mani_skill/vision/env.py) | Own a native task and its camera rigs, replace them on scene rebuild, choose policy channels and optionally create a recording view |
| [Gymnasium adapter](../../mani_skill/vision/gymnasium.py) | Explicit host-only episodic interface, native actions and one world, no implicit reset or global registry mutation |

The low-level source and renderer never close the task. The high-level wrapper
takes ownership of its wrapped task. `SensorSuite` takes ownership of distinct
sensor instances, reads the source once per capture and closes the sensors in
reverse order. Cleanup of one sensor does not prevent cleanup of the others.
Use context managers. Detached arrays remain valid after close. Treat the
source and its renderer as single-threaded with no concurrent physics writes.

## Geometry and identity

Only shapes marked visible are exported. Mesh vertices, triangle indices,
optional normals, texture coordinates, texture transform and textures are
independent host data. Repeated mesh references share one immutable copy
within the scene. There is no reference to a solver-owned GPU mesh in the
render description. The neutral transport uses the project's Warp transform
and vertex array types. Implement another source by supplying the same
records and either sharing or staging its pose buffers.

A visual's `pose_index` identifies a row of `shape_poses`. Its `parent`
is a row of `body_poses` or -1 for world attachment. A body-attached shape
uses `T_world_body @ T_body_shape`. A static shape can also move, so its
world transform is read at every capture. Only the static world -1 group
is shared. Each local world has its own id and transform indices. The physical
worlds may occupy the same coordinates. Never add viewer grid offsets to
extrinsics or use offsets for isolation.

`Scene.mounts(name)` resolves exactly one parent per world independently of
body count. A packed scene can have different bodies or display topology
in each world. A common wrist camera still requires its link in every world.
Partial rigid and deformable fixtures exercise ragged scenes. The base
simulator's general heterogeneous actor replication remains a separate feature.

### Newton rendering

The adapter compiles a private display model and state without a solver.
Collisions and particle interaction are disabled for the visual shapes.
Live device kernels gather the shape and body rows into private transforms.
The renderer refits its BVH once per sample, places fixed and moving cameras
and converts packed output to the requested camera channels. It does not
refit the physics model. Identical local geometry and appearance can share a
compilation template. Worlds without local shapes receive a shapeless anchor
so Newton retains their rows. No geometry is added to the task.

The primary path uses the installed experimental Newton 1.8 SensorCamera
API. The exporter maps boxes, planes, spheres, cylinders, capsules and
triangle meshes. Boxes, spheres, planes, cylinders and capsules have analytic
fixture coverage. Tests also cover textured triangles and real Panda links.
Unknown visible types and particle physics models raise explicitly.

### Software rasterization

Each OSMesa renderer owns a dedicated context and an FBO sized for its largest
camera. Geometry and textures upload once. A world draw includes only the
local rows and shared rows. RGB, forward z and integer instance identity have
separate typed attachments. The readback flips GL's lower-left origin. The
GL vertex stage uses the calibrated x/y projection and a small geometric clip
epsilon, at most one micrometre. Fragment depth orders hits before applying
the sensor minimum. Objects intersecting the camera plane are outside the
qualified geometry. The client-pointer regression test exercises repeated
creation and disposal. OSMesa has no implicit fallback to CUDA or a window.

## Synchronization contract

1. Construct or rebuild the base scene and complete task initialization.
   The base constructor already initializes one episode. Bind to that live
   model. On any subsequent reconfiguration release old display resources.
2. Commit all ticks of a control step before requesting a policy image.
   Low-level capture also works immediately after a single completed physics
   tick. Calling during a control step is rejected by the Newton adapter.
3. After a partial reset, read the whole current batch at that boundary. Even
   if simulation time did not advance, selected rows may have new poses.
   Tests check untouched worlds exactly. The current implementation renders
   the whole batch to make this guarantee independent of a dirty-mask API.
4. Capture native episode state between steps. Restore only into the same
   supported task/model. Re-read the latest pose arrays and issue new draws.
   No framebuffer or optical array is part of the physics snapshot. Restoring
   images at a state does not guarantee identical future GPU contact solves.
5. Read and consume a borrowed `SceneFrame` before the next mutation. Do not
   key caches on simulation time, body root pose, array identity or episode
   length alone. The renderer rejects frames from a different scene binding.
   The source rejects a closed or replaced model. The high-level wrapper
   automatically rebinds when the native task replaces the scene.

For CUDA, physics and camera launches must use the same current Warp stream
or be explicitly sequenced. Dedicated visual graph replay tracks the actual
array pointers. Dispatch with a changed pointer re-records the graph. Shape
count, topology, calibration, material or output layout changes require a
new renderer. Multi-stream concurrency and replay of a changing topology
have no support claim.

## Extending the system

**Another camera backend.** Implement the [renderer contract](../../mani_skill/vision/output.py).
Consume `Scene` once, select views by name and return the same channel layout
and calibration conventions. Declare unsupported features before capture.
Connect it to the explicit [factory](../../mani_skill/vision/rendering.py)
only after running the geometry, timeline, ownership and isolation tests.
Keep interactive modes outside camera acquisition. A path tracer or external
renderer also needs a material conversion policy, renderer-specific device
synchronization and a separately checked runtime and asset license.

**Material and camera randomization.** `Appearance` accepts texture use, shadows
on Newton, one directional light and a tuple of `ColorOverride` records.
Each override addresses a (world, instance) pair. A shared shape is addressed
with -1. Duplicates, missing names and recolouring a still-textured mesh are
rejected. Disable textures for an albedo-only experiment. Changing the
description requires rebinding. Do this at a declared boundary. A per-world
colour difference disables the identical-geometry template optimization.
Changing camera pose or focal length also requires new rays. Keep the sampled
appearance, calibration and sensor seed alongside the training rollout.

**Noise and other sensors.** The [example](../../examples/vision/randomization.py)
demonstrates separate random streams for lighting and a deterministic noise
key for one camera. Its noise acts on a detached RGB array only. Use a
camera-specific key in a multi-camera rollout. The native snapshot contains
neither the appearance nor state of external processors. A stateful sensor
must explicitly support restoring its history or invalidate that history for
the affected worlds. A contact sensor needs a committed contact/force stream,
time interval, sensor frame, filtering and a separate calibration contract.
An event camera needs timestamps and log-intensity history per pixel, stable
reset handling and a variable-length event buffer. One image per control
step cannot determine all intermediate events. These are future interfaces.

**Deformable objects.** `Surface` is a display triangle mesh with immutable
rest coordinates and local indices. `SceneFrame.vertices` packs updated
world-space vertices in surface order. The display model refits particles and
synchronizes triangle meshes even with an unmoved root. CPU and CUDA tests
exercise unequal vertex counts, a shared optional floor and exact restoration
of vertex inputs. One connected or disconnected display mesh per world can
have one label because this Newton version uses a common triangle sentinel.
An actual deformable task still needs a solver-to-display map, topology
generation, committed vertices, normals where relevant and snapshot support
for the underlying simulation. Never infer particle ownership by dividing
the packed buffer by the number of worlds.

## Requests to the core and asset maintainers

**No public change is needed to use this branch.** For an upstream integration,
the following additions would replace the remaining backend-specific accesses.
They are proposals only.

| Proposed opt-in access | Current implementation | Compatibility consideration |
| --- | --- | --- |
| Export a versioned visual description after scene compilation | `NewtonSource` reads compiled visibility, body labels, shape transforms, mesh data and static `actor._shape_indices` | Add a read-only provider. Keep stable owner names independent of internal shape IDs. Include an optional asset/material key and preserve per-world masks. |
| Borrow a committed pose stream with device, layout, generation and an optional stream event | Reads `sim.state.body_q`, `model.shape_transform`, `sim.sim_time` and guards `sim._inside_control_step` | No per-step work for state-only tasks. A generation should advance after writes, resets, restore and scene rebuild even at identical clock times. |
| Expose optional reset/restore notifications for history-bearing sensors | Pull after boundaries and resample all worlds | Current stateless cameras do not require notifications. Future event or contact sensors need per-world history, rollback and timestamps. |
| Instantiate a sensor provider after a scene has a final layout | `VisionEnv` composes with a task and detects a new scene object | The later `build_simulators` factory still owns physics and viewer selection. Reuse its bound solver and clock. Avoid constructing extra solvers or overriding its renderer choice. |
| Selective native observation and RGB return contracts | `make_vision`, `get_obs` and `render` are opt-in wrapper methods | If adopted centrally, extend supported mode validation and return types, preserve native batches and Gymnasium squeezing, and specify who closes shared resources. |

The asset provider could later supply stable semantic IDs, decoded textures,
UV transforms, per-face material indices and units. Keep collision-only
representations separate. Current instance names suffice for PickCube.
No requirement is placed on the independent asset branch for this prototype.

## Compatibility checks

Test against a clean source export of the chosen main revision with the five
vision directories overlaid, without moving its working tree or branch. First
verify that the added paths do not already exist upstream. Use a clean process
for the baseline and a different process for Gymnasium. The baseline's
`test_box_spec_converts_to_gymnasium_lazily` assumes no cached
`gymnasium.spaces`. If the optional tests import Gymnasium during collection,
masking only the top-level package does not remove its cached submodule.
The failure was reproduced on the original main code. The [development
log](DEVELOPMENT.md) lists revisions and test counts.

```bash
# With the normal MS4 Newton environment, without Gymnasium on the import path.
python -m pytest tests/vision tests/envs tests/sim tests/agents -m 'not gpu_sim' -q -ra

# In a separate process with the optional Gymnasium package.
python -m pytest tests/vision tests/envs/test_gymnasium.py \
  tests/envs/test_backend_selection.py -m 'not gpu_sim' -q -ra

# In either environment, use the same interpreter and checkout for static checks.
paths="mani_skill/vision benchmarks/vision examples/vision tests/vision"
ruff check --no-cache $paths
ruff format --check --no-cache $paths
pyright --pythonpath "$(command -v python)" $paths
```

For the OpenGL-specific cases, set `PYOPENGL_PLATFORM=osmesa` in those
processes as shown in the [usage guide](README.md). Run GPU tests separately
after checking available resources. Keep original CPU tests, optional
extras and GPU test counts distinct.

## Phase 2 update

See [the dependency inventory and minimal proposals](INTERFACES.md). Direct
`VisionEnv(raw, ...)` now transfers ownership at entry, even if validation
fails. Do not close a successfully transferred task from another owner. A
failed policy draw invalidates visual bindings. If the native step succeeded,
retry acquisition with `capture()` or `get_obs()` to avoid a second action.
A failed recording draw discards the recording view alone. A native task
closed by a failed initialization needs a full reset. A rejected reset argument
with a valid binding preserves the current scene. Close is idempotent.
`binding_generation` identifies the local visual resource lifetime. It is
neither a physics commit sequence nor a globally unique episode identifier.

For an outer session retaining ownership through construction, follow the
[lease example](ASSETS.md#optional-lease-api) and opt out of failure cleanup
at the wrapper boundary only. For the core's newer capabilities, see the
[forward contract](INTERFACES.md#additional-integration-snapshot). Keep
`borrow_observations=False` for normal ownership. Only enable it for a
consumer that completes reads before the next policy draw. See the
[training and synchronization audit](LEARNING.zh-CN.md).

## Integration handoff at `8799ed43`

The common Git ancestor of this branch and the integration line is
`abcf45a5`. Comparing the two revisions with that ancestor identifies
seven paths edited independently on both sides. This is a review list.
No branch was merged. The `mani_skill`, `tests/integration` and
`examples/integration` trees at `8799ed43` match `5c12f2e4` exactly.
The additional source export excludes the old visual and asset components
before inserting the two measured versions. Do not replace the integrated
documentation wholesale when reviewing the changes.

| Shared path | What Core should keep on integration |
| --- | --- |
| `mani_skill/vision/env.py` | One native clock delegate, the live graph and observation mode fields, the new binding generation and retry semantics. The wrapper supports a core without a clock through explicit failure on a clock request. |
| `mani_skill/vision/newton_source.py` | Prefer the integrated static row and observation boundary accessors. The opt-in fallback exists for the older pinned core. Do not execute both code paths. |
| `mani_skill/vision/newton_renderer.py` | One read-only captured-graph property. Keep visual scratch cleanup and graph invalidation. |
| `benchmarks/vision/geometry.py` | Preserve the core's explicit float64 XYZ residual before taking the norm, plus the additional named camera frame and reprojection measurements. |
| `docs/vision/README.md` | Preserve the platform integration navigation and the standalone Linux usage, support matrix and QA links. |
| `docs/vision/DELIVERY.zh-CN.md` | Retain the dated first phase scope, the later platform recording links and the second phase entry. |
| `docs/vision/INTEGRATION.md` | Distinguish the already available integrated observation checks from old-core fallbacks and the outstanding review requests. |

The integration line also ships `examples/integration/pickcube.py`.
Its construction contract explicitly retains the verified task until the
wrapper returns. On accepting this version of Vision, specify
`close_on_init_error=False` in that particular constructor call. This
leaves the example's outer exception handler in charge of the task
throughout camera argument evaluation and failed construction. On
success, the wrapper remains the owner. A direct caller with no outer
cleanup should leave the default enabled.
