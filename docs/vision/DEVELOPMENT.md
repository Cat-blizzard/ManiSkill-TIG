<!-- Tracks the decisions, tests and limitations of the independent vision branch. -->

# Development log

Dates follow Asia/Shanghai. The private experiment root is `ms4-work/ms4-vision-runs`.
Logs named below are relative to that directory. Reproduction steps and a compact
copy of final results belong in the source tree. Do not check in machine-specific
environments or generated images.

## 2026-12-12 · Audit

* The local development tip was 6a595cf7. The Linux server initially had 5ec6f7fb.
  Verified and imported the seven missing commits as objects and created a
  separate worktree at 6a595cf7. The Linux main-thread branch subsequently
  advanced to 2fd9715 on its own. No main-thread checkout was changed.
* The test runner hides CUDA during CPU work and uses private Warp, temporary,
  import and tool cache directories. Baseline and standalone camera probes ran
  without a display. See `logs/baseline.log` and `logs/probe.log`.
* Found independent world IDs, duplicated shape names and a global floor. The
  top-down probe partly occluded the cube with the wrist, so a colour patch
  or a centroid alone cannot serve as ground truth. Use ray intersections and
  explicit segmentation in subsequent tests.
* The [audit](AUDIT.md) records prior art and dependencies. The optional entry
  point keeps the public state factory independent of vision.

## 2026-12-12 · 1. Scene and sensor contracts

The Newton source reads only visible shapes, exports each distinct mesh once
and reads packed body and shape poses at each capture. Static actors require one
private shape-index lookup at bind time. The source weakly references the model
so that a closed scene cannot be kept alive by an observer. An ordinary
`mani_skill.envs` import in a fresh interpreter left vision unloaded.

Linux CPU, `logs/01_scene_fix.cpu` and `logs/01_scene_fix.types` recorded 3 tests
passing, clean Ruff and no production Pyright errors. Two PickCube worlds had 27
visible shapes, 14 named IDs and distinct wrist rows. This checks binding, state
readback and closure. Render device selection belongs to the renderer milestone.

## 2026-12-12 · 2. Camera calibration

Calibrated integer pixel centres, xyz/xyzw mount composition, CV/GL conversion,
off-centre GL projection and a lens protocol with five-coefficient Brown–Conrady
distortion. A non-invertible iterative lens or a request for a single linear
projection of a distorted image raises.

`logs/02_camera.cpu` and `logs/02_camera.types` report 8 passes, clean lint and
types. OpenCV 5.0 projected 512 points (seed 2026) independently. Max differences
in pixels were 4.97e-13 (pinhole) and 4.83e-13 (distorted). Max inverse errors
were 7.02e-16 m and 2.26e-13 m respectively. These are CPU float64 calibration
checks. Rendered pixels are a separate test.

## 2026-12-12 · 3. Headless sensor outputs

The renderer builds an independent visual-only Newton model with no solver or
physical bodies. A Warp kernel composes live shapes before the BVH refit. Pixel
rays are normalized for Newton. Axial depth determines validity for every channel,
including RGB. The NumPy oracle uses non-unit rays and double-precision slab,
quadratic and plane intersections with flat colours. Unsupported mesh inputs fail.

`logs/03_geometry_fixed.cpu` recorded 14 CPU passes. The 141 × 96 images cover
two unequal worlds with a common floor, an oblique box, a sphere and occlusion.
All labels agreed. Interior pixels (excluding a one-pixel silhouette band)
gave the following maxima against float32 reference outputs.

| Camera | Samples | Depth m | XYZ m | Reprojection px |
| --- | ---: | ---: | ---: | ---: |
| Off-centre pinhole | 26,303 | 2.3842e-6 | 2.2899e-6 | 2.3210e-5 |
| Distorted | 26,309 | 2.6823e-6 | 2.6167e-6 | 2.4088e-5 |

The locked Ruff version caught a default-construction warning missed by the
local version. Fixed and reran formatting, lint, production types and tests.
Warp kernels use the same restricted type-checking convention as the existing
Newton kernels because their scalar indexing is supplied by the Warp compiler.
`logs/03_render_probe.cpu` also records a two-camera PickCube smoke test.

## 2026-12-12 · 4. Timing, restoration and moving vertices

An initial static-subset test failed because Newton inferred a gap in its world
indices when only worlds 0 and 2 contained local visuals. The private renderer
now creates a shapeless anchor in an otherwise empty row. No physical shape was
added. Retested a moved static landmark without advancing time.

`logs/04_sync_all.cpu` reported 21 CPU passes. Covered constructor/reset parity,
explicit equal per-world seeds, wrist transforms against the public hand link,
single ticks, reset of [2,0], full snapshot restore and exact unchanged images.
The episode timeline passed on Newton MuJoCo Warp and Steel. The separate MuJoCo
Warp test compared snapshot buffers before and after capture, four action steps
with and without rendering, their rewards, flags and info and the next random reset.

`artifacts/geometry-cpu.json` used seed 42, three worlds, 320 × 240 and two views
at steps 0 and 3. Across 14,415 visible cube interior pixels, max errors were
3.142e-7 m in axial depth, 4.382e-7 m in world XYZ and 1.030e-4 px in reprojection.
The camera transforms came from public poses. This test excludes a one-pixel
silhouette band and does not assume the wrist never occludes the object.

The separate surface fixture exercised three and four vertices in different
worlds with and without a shared floor. A single displaced vertex changed depth
and shading, left the other world untouched and restored exactly on replay.
One display surface per world is supported by the prototype because Newton 1.8
uses a common triangle mask ID. The rigid MS4 source rejects particle models.
A production deformable adapter still needs explicit solver-to-display binding.

## 2026-12-12 · 5. CUDA and throughput

Checked utilization, power state, memory and compute processes before GPU use.
Only one device was exposed. `logs/05_graph.gpu` recorded 6 passes covering
cross-device transfer in both directions, CUDA DLPack aliasing, graph/eager
pixel equality through restore, both physics graph settings, replacement input
buffers and an every-row isolation check at 128 worlds. Graph replay attaches
the current simulation timestamp on the host. Subsets still execute eagerly.

The [measurements](RESULTS.md) cover 1–1024 worlds, build and first-frame
times, camera throughput, control latency, CPU downloads, allocator counters
and per-process memory. Reusing a homogeneous visual template removed repeated
mesh reductions. The CPU checks after the change passed (21 tests), including
heterogeneous and empty-local-world cases. Pyright and Ruff cover the vision
module, benchmarks and tests. GPU timing does not include policy training.
Multiple physical GPUs, GPU deformable meshes and captured shape changes remain
outside the validated set.

## 2026-12-12 · 6. Visual tasks, recording and policy updates

Added an optional environment wrapper with native batched NumPy or Warp output,
plus an unregistered single-world Gymnasium adapter. The recording camera owns
a separate lazy renderer. Rebuilds replace the binding. The wrapper consumes
neither the state observation nor hidden goal coordinates as policy inputs.

`logs/06_regression.cpu` recorded 29 passes and the four expected Gymnasium
warnings described in [results](RESULTS.md). `logs/06_regression.gpu` recorded
7 passes including owned graph-backed image batches, partial reset, replay and
recording. Ruff and Pyright passed across code, tests, examples and benchmarks.
The initial test used a zero action outside the original absolute joint limits.
It now uses their midpoint, preserving the task's control contract.

`artifacts/training_v2/` contains weights, held features and both three-update
reports. `artifacts/pickcube_v2/` contains the three calibrated views, ID maps,
coloured point clouds and a 48-frame recording. An initial narrow wrist preview
cropped the cube. The export alone widens this view and adds an overview. The
policy cameras, geometry benchmark and task remain unchanged.

## 2026-12-12 · Isolation check and geometry import hardening

At `715bfb37` a clean overlay on `c68f8388` passed 7 GPU tests.
Without private extras, the CPU set (vision, envs, sim, agents) passed 408,
skipped 5 and xfailed 1 existing heterogeneous-actor case. With the Gymnasium
extra in the same process, 413 passed but the lazy-import test failed. On a
clean copy of `c68f8388` with no vision files, running the agent case alone
passed and combining it with `tests/envs/test_gymnasium.py` reproduced that
failure. The test masks only the parent module after `gymnasium.spaces` is
already cached. Keep the optional-extra run separate from the isolation suite.
See `logs/06_main_{single,joint}.cpu` and `logs/06_compat*`.

Move ownership and validation of triangle buffers to the backend-neutral mesh
descriptor. Reject out-of-range indices, inconsistent attributes, invalid
scales, nonfinite colours and incompatible pose streams before launching device
code. `logs/07_inputs.cpu` has 30 vision and 3 native Gymnasium passes. Static
checks were clean.

## 2026-12-12 · 7. Independent OpenGL renderer

A display-free CPU probe found libOSMesa with OpenGL 4.5 and eight draw
buffers. Added explicit `renderer="osmesa"` through the same calibration,
frame, environment and CLI interfaces. Private FBOs store colour, forward
depth and integer IDs. Linear depth writes keep a near-invalid occluder from
revealing geometry behind it. Decoded mesh textures use the same V-axis
convention in both paths. Unsupported features fail at construction.

`logs/07_integrated.cpu` contains 34 visual and 3 native Gymnasium passes
including an off-axis pose, odd widths, four labelled texture corners, a
foreground inside the sensor minimum, partial resets, snapshot restoration
and alternating recording contexts. Pyright and Ruff passed. The headless
software benchmark, three-camera export and known-box report are recorded in
[results](RESULTS.md). The software path currently supports pinhole cameras
and opaque boxes, planes and meshes with CPU readback.

`logs/07_integrated.gpu` recorded nine passes. Two new CUDA cases moved packed
surface vertices across unequal topologies with and without a shared floor.
They verify device display synchronization in eager mode. A real deformable
physics binding, topology changes during capture and surface graph replay
remain outside this evidence.

## 2026-12-12 · 8. Rebuilding the sensor rig

An initial 120-cycle OSMesa experiment showed 126 more tracked Python objects
per iteration. Allocation traces identified the client-pointer cache of
PyOpenGL. The renderer now calls the raw attribute binding for GPU-style buffer
offsets. These offsets do not point to client memory. A regression test checks
the cache across four fresh contexts. In the repeated 120-cycle run, every
sample from cycle 10 through 120 reported 1,050,119 Python objects, and the
process RSS was unchanged at 803,500 KiB from cycle 40 through 120. These
counts include the physics process. Compare `logs/07_gl_long.cpu` and
`logs/07_gl_long_fixed.cpu`. This is a bounded trial.

Add a three-substep schedule (240 Hz physics, 80 Hz control) with both CPU
solvers. Test the configured clock, live link transform, detached step images,
recording, reconfiguration and snapshot restore. `logs/08_clock.cpu` reports
12 passes in the synchronization and OSMesa files. Static checks passed.

## 2026-12-12 · 9. Appearance and noise extension

A colour override identifies one world and one visible rigid instance. Both
renderers compile the changed description without editing physics or source
buffers. The example seeds a private light sampler and applies repeatable RGB
noise to a detached array keyed by world, episode and step. It leaves captured
observations and video clean. This simple Gaussian example has no hardware
noise calibration. Changing colours or lights requires rebinding the renderer.

`logs/09_examples.cpu` reports 40 passes with the optional Gymnasium and
OSMesa paths enabled. In `artifacts/random-newton.json` and
`artifacts/random-osmesa.json`, the two worlds share an initial state. Red
and blue cube means differed as requested. Depth, labels, cloud and state
matched the original exactly, and a second capture from the unmodified
renderer reproduced its initial RGB. Static checks passed.

## 2026-12-13 · 10. Curved primitives and branch compatibility

The NumPy oracle now solves finite cylinder walls, circular caps and spherical
caps independently. `logs/10_round2.cpu` records 100% label agreement from
all three views. The [results](RESULTS.md) include the separate round-solid
counts. No renderer geometry or solver behavior was changed by this extension.

Clean overlays on the advancing development branch used separate source
directories. The `3f00ca31` overlay with `d4636778` passed 418 native CPU
checks and 64 optional checks. The `1b48a58b` overlay with `77949c29`
passed 424 native CPU checks (5 skips, 1 expected failure, 63 deselections),
67 checks with private Gymnasium and 9 CUDA checks. Test sets overlap.
Both overlays exercised the immutable clock and new simulator factory.
The latter also checked shared geometry and scene-index validation. Logs are
under `08_compat_*`, `09_compat_*` and `09_compat_retry.gpu`. The GPU guard
aborted a busy run before launching Python. Retried after three idle readings.

The no-cache Linux formatter identified a long function-local SciPy import
that passed on the newer local Ruff. Shortening the import fixed it for
both versions and the strict type checker. The four CPU Python snippets in
the usage guide were executed directly from Markdown in `logs/10_docs.cpu`.

## 2026-12-13 · Delivery verification

Code revision `8d73938f` passed 41 vision CPU tests with the Gymnasium and
OSMesa extras, 10 CUDA tests and all five executable Python examples in the
usage guide. All 27 Python files passed no-cache Ruff checks, formatting and
Pyright. Repeated camera exports, the CPU geometry report and the training
weights matched the earlier runs. The verified exports are in
`artifacts/verified-8d73938f/`. The GPU recording decoded to 48 frames at
60 Hz. See `logs/10_final.cpu`, `10_actual.gpu`, `10_docs.*` and `10_final.types`.

Independent source overlay on `1b48a58b` passed 425 tests in the base process
(5 skips, 1 existing expected failure), 68 tests in the Gymnasium process and
10 CUDA tests. During handoff the main branch moved to `31d901be`.
A fresh overlay on that commit passed all 69 selected CPU tests in vision,
runtime configuration and Newton capacity plus the 10 separate GPU vision
tests. These sets overlap. See `logs/10_compat*` and
`logs/11_handoff_31d.{cpu,gpu}`. No public task, solver, dependencies or
main-thread checkout were changed. The [handoff](DELIVERY.zh-CN.md)
summarizes measured scope and unsupported capabilities.

## Phase 2 · 2026-12-13 · pinned integration baseline and lifetime

- Compared the three requested refs in both repositories. The core diff from
  `31d901be` to `75836858` is validation documentation only. Clean archives of
  core, the optional asset module plus tests, and vision formed a joint copy.
  Original suite on CPU with Gymnasium and OSMesa passed 41, deselected 10.
- Added live model checks, all-resource cleanup and a generation counter that
  tracks binding changes only. Direct construction now transfers ownership on
  entry even on validation failures. A failed policy draw invalidates display
  resources and preserves the already committed step. Retry with `capture()`.
- During fault injection, replacing the entire SensorCamera class also removed
  its configuration type. The corrected test fails its constructor after the
  display model is created. CPU lifecycle and synchronization tests then passed
  17, deselected 2. Strict Pyright passed. Logs under `phase2/logs/` include
  `v1-cpu.log`, `lifecycle-1.log` (fixture error) and `lifecycle-2.log`.
- [Interface inventory](INTERFACES.md) lists remaining dependencies and proposals.
  Kept physical integration, task semantics, configuration and asset code intact.

## Phase 2 · 2026-12-13 · asset integration and stable segmentation

- Added a pinned archive assembler, an opt-in visual part manifest, appearance
  replay and an end-to-end checked PickCube recording. No asset-manager import
  occurs during normal visual use. The live Newton adapter maps compiler-order
  records to scoped parts. Reserved IDs survive topology changes in one wrapper.
- CPU joint tests passed the repeated OBJ/MTL texture case, role checks, changed
  texture rejection, recorder and wrapper ownership, appearance replay, rejection
  of mixed-run frames and changed actor sets. A first Newton MJ record and a
  second Steel OSMesa record each verified seven dual-view samples across two
  bindings. The Panda's finger file supplies two distinct link labels.
- Shared RTX 5090, existing device 1 lock, three prelaunch readings at 0% and
  527 MiB including an idle resident context. The lifecycle and GPU test group
  passed 9 tests, 10 deselected. See `phase2/logs/cuda-lifecycle-1.log`.
- [Asset workflow and interpretation](ASSETS.md) describes this evidence.

## Phase 2 · 2026-12-13 · analytic calibration

- Independent screen rectangles, camera-space lifting, GL/CV pose checks,
  translated and rotated worlds, exact clipping limits, and live PickCube
  measurements on both solvers passed on CPU, CUDA and OSMesa. The CPU
  camera and calibration group passed 7, deselected 1. GPU clip tests and
  both CUDA solver measurements completed under the existing idle-device gate.
- [Geometry report](GEOMETRY.md) and [measurements](phase2-geometry.json)
  retain the results. Logs in `phase2/artifacts/calibration.SiH8cma8`.
- The clean archive at `9c3d1ba6` also passed 52 joint tests across vision,
  asset integration and asset recording. Do not add overlapping group counts.

## Phase 2 · 2026-12-13 · lease ownership and resource probes

- The optional asset session in `dd8488bf` keeps the native task if wrapper
  creation fails. Added `close_on_init_error=False` for this explicit handoff.
  Constructor and session tests passed in the separate overlay. Direct wrapping
  still owns initialization failure by default.
- Added a guarded bounded matrix, activity counters, a repeated capture/rebuild
  probe and a separate weak-reference diagnostic. The first sweep used CPU
  Newton and OSMesa, then a shared RTX 5090 at 1, 16, 64, 128 and 256 worlds.
  A fresh Warp cache on CPU required 63 compiled modules and 96.31 s process
  wall time in the single-world run. Raw results live in
  `phase2/artifacts/bench-v2`. Measure steady runs separately.
- Both 250-step CPU runs completed six rebuilds. Replaced camera, recording,
  display and texture objects expired promptly. Old native simulation objects
  survived temporarily even in the no-camera control. Explicit collection
  cleared the observed weak references. A separate glibc diagnostic returned
  additional pages. No forced collection or trim in production code.

## Phase 2 · 2026-12-13 · bounded training

- Added opt-in borrowed Warp observations, a stream-checked Torch bridge and
  a small online pixel actor-critic. The CPU RGB-D trial with four worlds ran
  256 transitions, four updates, real staggered timeouts and checkpoint replay.
  The two deterministic action sequences agreed exactly. A separate fixed-seed
  terminal probe exercised success and a single-row reset.
- A Torch-enabled interpreter is optional. The default interpreter remains
  unchanged. The initial CPU Torch group passed 4 tests, 2 GPU tests deselected.
  Added action-space and artifact checks for the final archive rerun.
- Keep the native action transfer and host reward/flag interface visible.
  This exercise measures the data path. It does not establish task convergence.

## Phase 2 · 2026-12-13 · forward integration check

- Read the new integrated core at `e2f6a1cf` and asset extensions at
  `e5f78bb0` without changing either checkout. Added capability checks for the
  read boundary and static actor IDs, optional clock delegation, graph status
  and recording-time clock checks. Preserved the pinned compatibility path.
- Added explicit Git archive exclusions for integrated sources. The isolated
  test confirms component replacement, no stale files, refusal to overwrite
  and exclusion of unrelated uncommitted changes. Pinned lifecycle and
  recorder group passed 15, skipped 2 optional session cases. Strict Pyright
  passed. These counts precede the joint forward run.

## Phase 2 · 2026-12-13 · combined verification and offline inspection

- The extra archive at `64214150`, integration `e2f6a1cf`, assets
  `e5f78bb0` passed 122 CPU tests across vision, integration, optional
  sessions, material inputs and parts. One optional module skipped, 17 GPU
  cases deselected. A fresh recording verified all seven native-clock events.
- The optional Torch interpreter separately passed two CUDA tests on
  `ab0cfeaf`, including pointer aliases, the negative stream case, updates,
  real timeouts, checkpoint reload and decoding every evaluation frame.
- Packed all 42 frame/camera/world combinations into an offline inspector.
  Linux byte comparison and rejection of a foreign recording passed. Sampled
  browser readings against the original tensors matched within display rounding.

## Phase 2 · 2026-12-13 · transfer audit

- Five Nsight Systems repeats with nine disjoint host ranges each. The borrowed
  policy draw, normalization and forward pass had no attributed host transfers
  or named synchronize calls. The native host action required a stream sync.
  The step itself issued 12 D2H operations per repeat. The separate image
  download accounted for exactly 458,752 bytes per repeat at 16 × 64² RGB-D.
  The trace does not expose all CUDA graph internals or every kind of blocking.
- The trace parser includes positive controls for byte volume and explicit
  synchronization. Offline SQL and matrix tests passed. Strict Pyright passed.
  Only the summary is distributed. The local capture remains in
  `phase2/artifacts/bench-v2/events.nsys-rep`.

## Phase 2 · 2026-12-13 · reproducibility controls

- Runtime candidate `22f64512` passed 120 pinned CPU tests. Two lease
  checks and the optional Torch module ran separately. The newer integrated
  archive (`e1d83c83`, `e12c6855`) passed 173 CPU tests and 13 GPU tests in
  its integration, lifecycle and device group. The pinned vision-only GPU
  selection passed 13, plus two tests in the separate Torch environment.
  Both CPU geometry files were identical to the earlier reports.
- CPU-only state control, fresh processes with and without vision files, all
  produced the same digest. An unpinned timing outlier prompted a repeat on
  a single initially idle logical CPU. No optional image packages were loaded.
- Observations motivating two additional benchmarks. In 1,500 steps the GPU
  process stayed at 760 MiB, while eight consecutive rebuilds reached 952 MiB.
  Repeated mean-policy rollout differed by up to 4.64e-6 on CUDA. Added
  a matched no-camera GPU reference probe and fixed-action checkpoint audit.
  Initial CPU replay, damaged checkpoint rejection and strict Pyright passed.
  The runtime and training source are unchanged since `22f64512`.

## Phase 2 · 2026-12-13 · handoff checks

- `6c615fd5` fixed-action replay checked all three training runs. Inputs
  repeated at identical physics state and inference repeated on identical
  tensors were bitwise equal. Across CUDA rollouts, the same mean policy
  showed differences below 4.64e-6. Both updated GPU learning tests passed.
- The matched 16-world rebuild probe found the same approximately 25.39 MiB
  per old native model with and without cameras before cyclic collection.
  Prior camera owners were already gone. No change to shared GC or simulation.
- CPU integration `14a5eb7c` plus assets `e1a2dcb6` passed 82 selected cases.
  Four real-tick failure injections also passed. The dedicated 3.12 process
  with the leased session and Torch passed all 67 selected vision CPU tests.
  Assets `ed01a11d` passed 71 targeted tests and a fresh verification.
- `f00f0399` turns interruption recovery into an explicit integration probe.
  A first attempt called the zero-argument native control interval with an
  extra argument. Corrected before commit. Four CPU cases exercised the
  actual solve, uncached read rejection, restoration, reconfiguration and
  independent movie output. At integration `5c12f2e4`, ten selected core and
  camera interruption checks passed, including the broader native read guard.
- The pinned setup and run sections of the QA guide were executed in a
  fresh directory. Its 120 CPU passes and two calibration reports reproduced
  the main run. The seven captures of each solver/renderer pairing contained
  112 arrays identical to the earlier process. The recording IDs were distinct.
  Scripts, field names and per-event hashes are in `probes/fresh_check.*`.
- The sample package includes two primary and three forward recordings.
  A separate NumPy/OpenCV verifier checked every valid point, the embedded
  identities and restored rows, four preview PLY files, three checkpoints
  by digest and 72 decoded evaluation frames. The browser readback comparison
  covered all 84 main views. Matrix reduction reconstructed 24 configurations
  and 2,502 latency samples, byte-identical to the checked-in CSV.

## Phase 2 · 2026-12-13 · known USD integration failure

A filtered USD run produced one failure although the earlier full selection
passed. Running the asset integration file with no vision source reproduced
it. An isolated rejection probe passed. The same test after a USD parse
failed. A 22-process comparison across the pinned and forward stacks linked
the discrepancy to whether the USD stage was opened before Newton loaded.
All 17 collision records either received a zero-valued margin or omitted it.
No asset or solver code changed. See the [reproduction](USD-ORDER.zh-CN.md).

`a72b9591` added a regression for high-level imports. The standalone test
passed with both existing Python interpreters in three source contexts.
Pinned acceptance then passed 121 CPU tests, with Torch and two lease cases
skipped in that interpreter. Static checks covered 48 Python files.

## Phase 2 · 2026-12-13 · resume from these revisions

- Pinned core and asset tests use `75836858` and `61362a95`. The
  integration rehearsal additionally uses `5c12f2e4`, `759d3a86` and
  `f00f0399`. No public files were changed. For both
  `14a5eb7c / ed01a11d` and the latter rehearsal, Python 3.12 with Torch
  passed 212, skipping five USD cases, and Python 3.13 with USD passed 214,
  skipping one Torch module. Retain the separate filtered failure above.
- Lab root `ms4-work/ms4-vision-runs/phase2`. Inspect
  `archives/a72b95913285/VISION_SOURCES.json` for the final pinned code
  and `archives/f00f03997ccf-handoff/VISION_SOURCES.json` for the additional
  integration run. Build new archives for further work. Save each new
  recording in a fresh directory and include both the asset and frame digests.
- The public review items are the distinction between schema defaults and
  authored values, native model lifetime across rebuilds, stable part
  correspondence and optional device actions. No upstream submission or
  other branch integration was performed. See the [handoff](PHASE2.zh-CN.md)
  and [reproduction guide](QA.zh-CN.md).

### Independent handoff verification

A connection closed after the first 3.13 handoff log had its test summary.
The identical selection was run again in a fresh process, saving its exit
status with the result. The repeat passed 214 cases, skipped the optional
Torch module, deselected 21 GPU cases and exited 0. The USD order sensitivity
remains a separate open finding. The no-assets CPU selection with optional
extras hidden reproduced the earlier 71 passes and 14 optional skips.

The first handoff at `c367fcef` was mirrored under
`phase2/delivery-c367fcef8720`. All five extracted recordings verified against
the respective real asset trees in the original source archives. Linux and
Windows regenerated the performance CSV and the USD order summary identically.
Recovery from a bare repository containing only the shallow phase-one
baseline reproduced the same Git tree. The current bundle and ZIP file
digests are listed next to the delivery files in `SHA256SUMS.txt`.

### Cross-check at integration `8799ed43`

No change in the integrated runtime or the two integration subtrees used by
the preceding checks. The source comparison against `abcf45a5` found seven
jointly edited files. Documented what each side needs to retain without a
merge. Using the asset handoff and Vision `c367fcef`, eight targeted CPU
tests passed. Four separate instrumentation runs of the integrated recording
example counted task and native scene closes. A failed camera constructor
caused two task close calls and one scene release. Simulating the example
retaining failure ownership gave exactly one call at each level. See
[the narrow caller change](INTEGRATION.md#integration-handoff-at-8799ed43).

### CUDA interruption and recovery

The final `5c12f2e4 / 759d3a86 / f00f0399` CUDA selection passed all
23 cases in 75.63 seconds using the optional Torch interpreter. The guard
deferred execution during contention. Once locked, physical GPU 0 reported
0% and 545 MiB three times. The 23 names include native
interruption recovery on both solvers. Inspection of the collected names
showed that supplying a parent test directory and a nonstandard file in
that directory together omitted the latter. The QA commands now use a
separate invocation for camera interruptions on both CPU and GPU.

After separating the probe, a fresh collection confirmed the same ordered
23 GPU names for the main group and two disjoint camera cases. CPU collection
gave 217 in the main group and four distinct camera cases before runtime
skips. Both named CUDA camera cases passed in 12.32 seconds under the device
lock. Their verbose log is `logs/interrupt-cuda.log`. The host exception was
injected after a real native graph launch. Both paths blocked all four
readers and reproduced every image after snapshot recovery and rebuild.

## 2026-12-16 · R3 component verification

The public integrated baseline is `5c8284c3`. The
[R3 report](R3.zh-CN.md) records each test-first change, commands, measured
errors, independent Linux archives and remaining limits. The
[measurement summary](r3-measurements.json) identifies the tested objects.

- Reproduced the incompatible default export, a silent asset test skip,
  inverse lens failure and unreported invalid poses in Gymnasium.
- Made the default export resolve one commit. Kept explicit mixed revisions
  for historical comparisons. Constructed NewtonSource inside a fresh package.
- Checked finite coordinates, convergence and injectivity on the recovered
  ray disk. Verified real camera corners and both 640 × 480 residual grids.
- Preserved the native optical sentinels and strict action bounds. Prevented
  an interrupted Gymnasium step from authorizing another action.
- Compared live hand mounts with both cameras and point clouds at ten
  boundaries on CPU and CUDA. Exercised failed teardown of two live rigs.
- Tracked retired resources on the integrated baseline and in a separate
  archive containing Core `74ced355`. The remaining 488 bytes per rebuild
  before collection appeared both with and without cameras on the test GPU.

Evidence for this round is under `results/ms4-vision-r3-20261216`. The
measured code is `30193cd4`. Training, platform-wide regression and an
integration merge remain outside this component run.
