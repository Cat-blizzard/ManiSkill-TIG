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
