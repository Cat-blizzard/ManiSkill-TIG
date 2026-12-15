<!-- Fix the scope and decision rules before inspecting R3 outcomes. -->

# R3 QA plan and decision rules

Base commit `5c8284c37463d1395c735dcede100c0eebc04188` has the same tree as
the local R2 handoff. Use separate Linux results for each attempt. Retain failed
attempts, raw receipts, exact inputs and the Git IDs for the runner and target.
Do not edit previous results. The baseline remains a record of open findings.

1. **R2-03**. Reproduce worsening within a failing check and the unbounded
   stiff-limit explanation. Test old, new, mixed and corrupt reports. Reassess
   the archived R2 quick and full inputs without running new physics suites.
2. **R2-02/06 and QA-05/06**. Exercise the real Linux dependencies, strict
   receipt accounting and worktree and export paths. Inject an abort in a
   private child. Add short cross-module coverage to fast. Keep CI manual,
   read-only and CPU-only. Check isolated wheel installs and optional tests.
3. **R2-05 and QA-08**. Inject a stale image and pose. Check calibrated camera
   transforms against the physics link and compare the complete C/D timeline.
   First run A–D on CPU. Use the protocol below only on a locked joint candidate.
4. **R2-15/16**. Check the integrated tests against an import failure and a
   cache rewrite. Preserve missing coverage until the owners' changes are
   available. Report untested privilege or platform combinations.

## Physics comparison contract

Preserve the header, selection, checks, measurements and existing diff keys.
Append optional `metrics` to each scored check. Emit all scored observations,
including passes. Within a check the key is `(case, metric)`. Include the
backend and world count in the case identifier where relevant. Compare only
matching units, thresholds and directions. Each observation records:

| Field | Meaning |
|---|---|
| `case`, `metric`, `unit` | Nonempty stable identifiers and one physical unit |
| `value`, `threshold` | Finite JSON numbers in the same unit |
| `direction` | `max` for an upper bound or `min` for a lower bound |
| `unsettled` | True only for an unsettled upper-bound settling time with null value |
| `explained_by` | Explanation of this specific violation, empty otherwise |

The regression margin is **zero**. The physical thresholds do not change.
For each matched failing observation, a strictly greater positive excess is a
regression. A new failure is a regression even if another case recovers.
Count violations and report maximum finite excess separately for each metric
and unit. Keep unsettled counts separate. Finite to unsettled is worse.
Missing or inconsistent evidence cannot establish improvement. Do not parse
Markdown or detail strings. Read legacy limit observations from the raw rows
and cross-check newly emitted metrics against those rows. List checks without
enough comparable evidence separately.

An explanation is scoped to a previously explained failing case and metric.
A generic cause does not explain a new violation. Unknown historical numbers
remain unknown. Use the R2 quick and full reports as immutable inputs.

## QA-08 predeclared same-card comparison

The estimand is the effect of enabling asset recording, vision or both on the
short PickCube trace. A is state only, B adds assets, C adds vision, D adds
both. Use one exact integrated commit, interpreter, physical GPU UUID, driver,
probe, seeds (2800 and 45), action stream (seed 36), solver settings and clock.
Save the physical card readback on every invocation. Acquire the shared lock
and check idleness before each job. A busy card leaves an incomplete block.
Never substitute another GPU, reuse a different revision or discard a failed
trial. Resume only unstarted jobs on the same card. Retain all attempts.

Use four balanced blocks of four independent processes in this fixed order.

| Block | Order |
|---|---|
| 1 | A B D C |
| 2 | B C A D |
| 3 | C D B A |
| 4 | D A C B |

Each mode occurs once per position. Each ordered pair occurs once as adjacent
jobs. Use AB, AC, AD, BD and CD contrasts. Preserve each mode's two ordinary
reset trials as nested controls. Do not count a restore or a rebuild as an
independent trial. Report each block and the pooled ranges for eight ordinary
trials per mode, plus separate restore and rebuild excursions. No adaptive
stopping based on outcomes. Partial blocks provide diagnostics only.

Missing boundaries, invalid images, lagged poses and mismatched discrete
events or clocks fail. Keep CPU comparisons exact. Keep existing calibration
and geometry checks. Record CUDA continuous differences, within-mode ranges,
range gaps and paired deltas separately from contract failures. Review
unexplained numerical differences without inferring causation or equivalence.
This sample is descriptive. It establishes no new numerical tolerance.
