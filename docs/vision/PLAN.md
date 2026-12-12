<!-- Defines the isolated MS4 vision milestones and the evidence needed to pass each one. -->

# Headless vision for ManiSkill 4

The development base is `6a595cf7ccd0f50500bfd7a7dec791bdb22b82b1` on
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
