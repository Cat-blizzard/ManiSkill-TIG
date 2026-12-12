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
