<!-- Defines the isolated MS4 vision milestones and the evidence needed to pass each one. -->

# Headless vision for ManiSkill 4

The [R3 plan and validation record](R3.zh-CN.md) starts at the integrated
Git tree in `5c8284c3`. It covers single-commit export, lens inversion,
Gymnasium failure handling, live mount checks and retired camera resources.

The original development base was `6a595cf7ccd0f50500bfd7a7dec791bdb22b82b1` on
`codex/ms4-vision`. The target is Linux with the checkout's existing Newton stack.
See the [audit](AUDIT.md), [development log](DEVELOPMENT.md) and
[acceptance checklist](ACCEPTANCE.md).

## Scope

Keep the environment, solvers, contact path, action mapping, reward, episode
ownership, dependency lock and shared scene API unchanged. Activate vision by
explicit import and composition around a running task. Treat a scene rebuild as a
new binding. Never step the simulation, edit solver arrays, instantiate a viewer
or consume the episode RNG to refresh a sensor.

## Milestones in dependency order

1. Separate visual geometry, appearance and pose transport. Define the read-only
   Newton adapter, world and mount identities, sensor and renderer contracts,
   lifetime and device selection. Check that state-only use imports no vision package.
2. Specify and test calibrated pinhole geometry, optical frames, mount composition,
   distortion, clipping, projection matrices, inverse rays and metric depth.
3. Establish an offscreen Newton camera path with independent render resources.
   Publish RGB, axial depth, instance labels, world points, calibration and a
   separate recording view. Check against analytic scenes and independent rays.
4. Verify the initial frame, post-control capture, direct physics ticks, indexed
   reset, restore, model replacement, closed resources and moving cameras.
   Compare untouched worlds and the underlying simulation with and without capture.
   Exercise changing vertices independently of an MS4 soft-body solver.
5. Measure batch scaling, frame ownership, device transfers, GPU/CPU differences,
   world isolation, memory and graph behavior on an idle GPU. Report cold and
   warmed costs separately. Keep all GPU results conditional on actual hardware.
6. Provide explicit visual modes and Gymnasium spaces, export real PickCube
   images and points, exercise a minimal learning update, document integration
   and evaluate additional backends and future sensor channels.

Each milestone gets a commit. Change the order only when a test exposes an earlier
assumption. Record fixes, exclusions, seeds and measured errors. Keep raw logs,
caches, large exports and trial scripts under the private sibling
`ms4-vision-runs/`. Synchronize only this worktree by verified Git bundles.
Test a clean source overlay on the latest available main-thread commit without
moving either branch. Do not push upstream.

## Numerical gates set before the implementation

Use metre-scale fixtures, integer pixel centres, explicit focal lengths and an
off-axis principal point. Include both odd and even image extents. Compare CPU
float64 projections with matrix or OpenCV calculations (max error under
1e-6 px for undistorted points). Require projection / inverse round trips under
1e-7 m. For float32 rendered opaque surfaces, check interior pixels away from
silhouettes against independent analytic first intersections within 1e-4 m in
depth and 2e-4 m in world position. Check reconstructed pixel coordinates within
1e-3 px. Pixel coverage tests allow one pixel at silhouettes. Require exact
background labels and zeros for invalid geometry. Compare integer labels exactly
on unchanged worlds and restored frames on the same device. Characterize GPU
boundary differences explicitly. Report measured speed and memory with units,
resolution and batch size. There is no pre-assumed throughput target.

## Phase 2 · integration and reliability · 2026-12-13

Freeze the previous delivery at `abcf45a594769a29a1dd887e49390dbc622032e3`.
Run in isolated Linux archives of core `75836858103141831531d8afb41df695d1e749a7`
and asset manager `61362a95e965c4ee87d7ddb5190ef964b4d9ab88`.
The second overlay contains only the optional asset package and its tests.
Keep a second check on this branch with neither overlay. Use the existing Python
environment read-only and place logs, caches, recordings and checkpoints under
`ms4-vision-runs/phase2`. Never change another worktree, push or merge branches.

### P0 gates

1. Reproduce the previous CPU suite first. Exercise MuJoCo Warp and Steel, native
   ownership transfer, invalid construction, failed render/close/rebuild, first
   images, full/partial reset, pose writes at constant time, restore, step, manual
   tick, rebuild and reopen. Require no extra physics ticks, identical unselected
   worlds and stale binding rejection. Keep Newton checks inside an adapter.
2. Inspect asset registry, resource graphs, observed construction and verification.
   Bind owner, link, part, semantic class and segmentation identities separately.
   Check collisions, textures, UVs and effective material values at runtime. Test
   repeated instances and appearance replay. Save exact input identities with
   time, reset selection, calibration, poses and pixels in one verifiable run.
3. Independently calculate expected rays, first surfaces and silhouettes for
   off-axis cameras, clipping, occlusion, translated worlds and moving links.
   Apply the numerical gates above per backend. Quantify invalid pixels and
   both camera and world coordinates, including the distinction between axial
   distance and range. Investigate discrepancies before performance work.
4. Classify dependencies by adapter, core, asset and deferred ownership. Give
   evidence, compatibility, cost and tests for each public request.

### P1 gates

5. After checking load and participating in the shared lock, benchmark a bounded
   matrix of 1/16/64/128/256 worlds, 1/2/3 cameras, 64² to 320×240 and selective
   channels. Separate setup, first use, physics, acquisition and end-to-end
   timings, borrowed/owned outputs, D2H costs, graph reuse, repeated cycles and
   sustained memory samples. Preserve the device, driver, load and warmup context.
6. Demonstrate a bounded pixel-only policy loop with device input, terminal
   observations, timeouts, partial resets, gradient updates, deterministic
   evaluation, replay video and a machine-readable record. Audit transfers and
   tensor lifetime. Do not tune the task or change shared training code.
7. Rerun against frozen archives, compare local and server trees, and publish
   independent QA commands, reports, support matrix, failure evidence and
   continuation notes. Keep skipped or unsupported combinations explicit.

Defer new renderers, heavy materials, solver work, event/tactile sensors, broad
training and speculative public abstractions. Preserve all phase 1 reports.

### Phase 2 disposition · 2026-12-13

The pinned integration is ready for independent review. The evidence applies
to the exported revision triples in [the handoff](PHASE2.zh-CN.md).
The public factory, core, task, shared packages and asset code were left intact.

| Gate | Vision work | Evidence |
| --- | --- | --- |
| 1 | `692f08fb`, `64214150`, `f00f0399` | [Lifetime and failed-solve recovery](LIFECYCLE.zh-CN.md) |
| 2 | `9c3d1ba6`, `d7fd0eb1`, `7309d672` | [Provenance, lease ownership and replay](ASSETS.md) |
| 3 | `33f4ea26` | [Analytic and live calibration](GEOMETRY.md) |
| 4 | `64214150`, `a72b9591` | [Dependency classification](INTERFACES.md), [USD initialization order](USD-ORDER.zh-CN.md) |
| 5 | `47b65095`, `22f64512`, `6c615fd5` | [Timing, transfers and lifetimes](PERFORMANCE.zh-CN.md) |
| 6 | `ab0cfeaf`, `22f64512`, `6c615fd5` | [Bounded training and fixed-action replay](LEARNING.zh-CN.md) |
| 7 | Frozen archives, optional environments and independently checked artifacts | [Reproduction](QA.zh-CN.md) and [measured summary](phase2-summary.json) |

For the next integration revision, export to a fresh directory and record
the three source IDs. Check the read boundary and session ownership first.
Rerun the same camera and calibration checks before comparing throughput.
Ask Core to investigate native model retention on rebuild and device-side
action handoff. Agree on a scoped owner-to-part mapping with the asset and
core maintainers before claiming support for another scene compiler.
