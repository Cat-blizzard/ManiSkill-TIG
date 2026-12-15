<!-- Lists the tests and evidence required before advertising vision support. -->

# Acceptance checklist

A checked item requires observed evidence. External renderer documentation alone
does not qualify an integration.

## R3 · Integrated Linux component

- [x] Construct PickCube and NewtonSource inside a fresh single-commit export.
      Verify the explicit historical combination separately.
- [x] Recover both calibrated 640 × 480 grids, reject invalid inversions and
      measure a plane at the sensor corners on Newton CPU and the reference renderer.
- [x] Reject invalid poses on the Gymnasium path, including RGB-only views.
      Check action bounds before control and prevent a retry after a failed draw.
- [x] Compare camera poses, world points and wrist video to live PickCube
      state through three actions, a same-time reset and restore, and a rebuild.
- [x] Exercise failed shutdown, stale camera reads and resource ownership
      under repeated CPU rebuilds on both renderers.

See the [R3 run and limits](R3.zh-CN.md) for measured configurations. The
earlier release checklists below retain their original scope.

## Initial implementation

- [x] Audit construction, native limitations, MS3 conventions and official plans.
- [x] Read-only visual export, static and moving world membership, lifetime and state-only imports.
- [x] Camera frames, known projections, GL matrix, distortion and inverse rays.
- [x] Headless RGB, axial depth, labels, cloud and independent recording view.
- [x] Numerical measurement on a known solid and a real task.
- [x] First frame, one and multiple worlds, partial reset, restore and wrist motion.
- [x] Compare paired state, reward, flags, actions and elapsed counters.
- [x] Demonstrate vertex updates without moving a rigid root and mark scope.
- [x] Device-resident images, separate device selection, isolated worlds and graph checks.
- [x] Measure throughput, memory and end-to-end latency at stated resolutions.
- [x] Gymnasium observation_space and a real visual policy update.
- [x] Export reproducible PNG, raw arrays and a coloured PLY.
- [x] Test integration against the current main-thread revision without merging.
- [x] Document limitations, optional dependencies and proposed integration points.

## Phase 2 · Linux integration

Each check refers to a measured combination in [the version matrix](PHASE2.zh-CN.md).
The [QA guide](QA.zh-CN.md) gives independent commands and optional dependencies.

- [x] Read committed poses at construction, full and subset reset, after a
      control action or explicit physics tick, direct same-time writes,
      restore, rebuild, close and reopen. Compare the entire unchanged row.
- [x] Exercise failed creation, draw, rebinding and close. Test interrupted
      solve rejection and recovery on the newer integration with that guard.
- [x] Exercise both supported solvers on CPU and CUDA. Run both CPU renderers.
      Recover calibration, recording and labels after a fresh scene bind.
- [x] Verify Panda and table source trees, effective visual versus collision
      roles, UV/material/texture bindings, repeated and multi-part instances,
      link and class metadata, explicit label tables and appearance replay.
- [x] Check analytic depth, range, clipping, occlusion, pixel centres,
      invalid values, world and camera points, world shifts, CV/GL frames,
      moving mount and live box intersections for each measured renderer.
- [x] Verify five recorded experiments plus the two-backend offline inspector.
      Match frames and checkpoints by digest and compare exported PLY data.
- [x] Retain 24 configurations, transfer attribution, raw controls, reference
      lifetimes, bounded repeated rebuilds and the state-only import control.
- [x] Perform RGB and RGB-D policy updates, real timeout and success probes,
      partial reset, evaluation, reload, fixed-action replay and video decode.
- [x] Identify adapter, core, asset and deferred work with compatibility
      implications and verification proposals. Supply offline QA artifacts.

The following remain outside the acceptance claim.

- [ ] Consistent Steel admission of the converted Panda USD across process
      initialization orders. See [the unresolved finding](USD-ORDER.zh-CN.md).
- [ ] Persistent solver-interruption detection on pinned core `75836858`.
- [ ] Device-only actions and feedback, bit-identical CUDA rollouts across
      resets, arbitrary-length stability, multi-GPU and variable topology.
- [ ] A converged policy, full-platform regression or approval to merge.
