<!-- Documents the QA starting point, risks and acceptance plan. -->

# MS4 independent QA audit · 2026-12-13

This register records the original failures. See the [independent R2
verdict](R2-ACCEPTANCE.zh-CN.md) and [integration decisions](../ms4-validation/joint-r2.zh-CN.md)
for the fixes, evidence and outstanding checks.

The Linux and workstation checkouts initially agree. No QA branch or integration
branch was present locally. The QA checkout starts at the core commit. The diff
from the tested code adds only `docs/ms4-validation`. The other two tips are
additive relative to their common ancestor. Replacing core with either tip
would roll back subsequent solver and validation work.

| Input | Git commit |
|---|---|
| Core | `75836858103141831531d8afb41df695d1e749a7` |
| Tested production code | `31d901be7654a64c8213a9bb6f3e347608b0681e` |
| Fork point | `6a595cf7ccd0f50500bfd7a7dec791bdb22b82b1` |
| Assets | `61362a95e965c4ee87d7ddb5190ef964b4d9ab88` |
| Vision | `abcf45a594769a29a1dd887e49390dbc622032e3` |

Read [core results](../ms4-validation/README.md), [benchmark commands](../../benchmarks/README.md),
[migration guide](../../maniskill_3_to_maniskill_4_migration.md) and the
Linux foundation archive's HANDOFF, REPORT and TRAINING. The core uses Python
3.13.5. Torch and Gymnasium historically ran separately under 3.12.11.
An isolated offline frozen sync with Newton and Gymnasium succeeded on 3.13.5.
Keep MS3 in the reference interpreter. Hide CUDA on CPU. Before each CUDA
job acquire the shared device lock, check memory and utilization, and expose
one physical device. Do not write results into the foundation archive.

## Coverage matrix and development plan

63 core pytest modules span agents (5), environments (9), examples (2),
parity (23) and simulation (24). Test counts depend on parametrization and
optional packages. Collect by node ID and retain skipped and deselected items.

| Level | Existing evidence | First acceptance target and remaining scope |
|---|---|---|
| L0 | Hatchling, lock, source imports, USD absence in a fresh interpreter | Audit wheel bytes, dependencies, import origin and installed example outside checkout. Python 3.11 and independent resolver versions need a CI matrix. |
| L1 | BoxSpec, registered agents, robot and controller mappings, MJCF/URDF/USD, invalid inputs, factory and configuration tests | Fix optional import isolation. Exercise both collection orders. Track skipped modules and unexpected passes. |
| L2 | Empty/PickCube, reset RNG, snapshot, invalid writes, capacity, contact, MJW and experimental Steel | Include the unmarked CUDA case. Check compiled clocks, partial reset isolation and reconfiguration. Heterogeneous worlds remain unsupported. |
| L3 | Separate asset and vision suites only | Pin additive archives A–D. Verify recorded resources, fixed and wrist views, all channels, state, replay and close. Repeat on integration when available. |
| L4 | Reference manifest, impact, frozen task commands, report comparison | Preserve 68 quick checks, tolerances and unresolved rows. Require complete comparable evidence. Recheck full and long Push/Pull/Stack motions separately. |
| L5 | Solver throughput, capacity and speed probes | Collect same-device timings and memory with occupancy. Sample repeated lifecycles. Short runs cannot establish long-term leak freedom. |
| L6 | Packaged demo, native Gymnasium checker, PPO and MS3 adapters | Execute documented CPU CLI, tiny training tests and replay. Separate ever-success from endpoint success. Repeated policy hashes do not add training seeds. |

Stage 1 fixes test selection and isolation. Stage 2 adds fast, standard and
full profiles with explicit prerequisites, raw logs and a clean install check.
Stage 3 runs the pinned matrix with same-configuration controls. Stage 4
tests the report logic against injected faults, records acceptance and
delivers a manual Linux CI proposal. Leave all production changes to review.

## Findings at entry

- **QA-01 · high, false failure.** With Gymnasium 1.3, the node below passed
  alone. Both joint collection orders failed (1 failed, 3 passed, 2 warnings
  each). Module-level `pytest.importorskip` populates `gymnasium.spaces`.
  Masking the parent alone leaves `importlib.import_module` a cached child.
  Mask both with scoped monkeypatch and verify conversion after restoration.

  ```sh
  t=tests/agents/test_agent_core.py::test_box_spec_converts_to_gymnasium_lazily
  g=tests/envs/test_gymnasium.py
  python -m pytest -q "$t"
  python -m pytest -q "$t" "$g"
  python -m pytest -q "$g" "$t"
  ```

- **QA-02 · high, missing selection.** The CUDA parameter of
  `test_multi_axis_joint_tracks_per_axis_targets` lacks `gpu_sim`. Core
  ran it explicitly. Mark only that parameter and compare node sets.
- **QA-03 · high, false physical evidence.** Linux synthetic input to
  `benchmarks.scenes.limit.metrics` returns rebound 0 with a NaN and 0.6
  when that NaN is replaced by zero. Both return overshoot 0 and settle
  0.008333 s. The Python maximum clips the NaN from the velocity minimum.
  Core should reject non-finite raw positions and velocities in all worlds
  before aggregation and preserve infinity as the valid unsettled output.
  This demonstrates an input validation gap. No historical run is known
  to contain this input.

  ```python
  import numpy as np
  from benchmarks.scenes.limit import metrics
  for sample in (np.nan, 0.):
      print(metrics(np.r_[0., np.full(480, .1)],
                    np.r_[.5, sample, -.3, np.zeros(478)], .5))
  ```

- **QA-04 · high, comparison scope.** A partial `--only impact` report
  still says quick. Two identically incomplete reports can compare cleanly.
  A verdict alone cannot detect greater overshoot within an existing miss,
  or exchanged successes between seeds. Keep raw measurements, versions,
  capacity flag, task fingerprints and missing checks visible. The last
  quick run had 27 passes, 22 misses (5 unexplained), 19 observations.
  Historical full retained 27 unexplained misses and a CUDA capture error
  906 in speed profiling. A separate rerun does not complete that run.
- **QA-05 · medium, packaging and CI.** Both existing workflows publish.
  Nightly references absent `setup.py`. Release builds under 3.9 despite
  package support starting at 3.11. Neither tests the installed wheel.
  The root README labels legacy commands MS3. Use its MS4 guide instead.
- **QA-06 · medium, suite hygiene.** Menagerie is deselected by default.
  Gymnasium skips during collection, Torch skips at call time. GPU tests
  can skip en masse on a CPU host. The sole strict xfail is limited to
  NotImplementedError for heterogeneous replication. Preserve it and
  investigate XPASS. Keep both unbounded Gymnasium Box warnings visible.
  Registry tests clean up on the happy path and Torch tests set process RNG
  state. Prefer scoped restoration on exceptions and fixed seeds for new
  probes. Neither risk alone demonstrates another order-dependent failure.
