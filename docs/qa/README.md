<!-- Explains how to reproduce and interpret independent MS4 QA runs on Linux. -->

# MS4 Linux quality checks

Use the [coverage matrix and risk register](AUDIT.md) for scope. See the
[first acceptance record](HANDOFF.zh-CN.md),
[R2 tool verification](R2-STAGE1.zh-CN.md),
[R2 joint acceptance](R2-ACCEPTANCE.zh-CN.md),
[R3 CPU verification](R3-CPU.zh-CN.md) and
[R3 joint acceptance](R3-JOINT.zh-CN.md) for measured outcomes.
The [integration review](../ms4-validation/joint-r2.zh-CN.md) separately covers
the main Linux suite, solver measurements and release decision. The QA
R3 branch starts from the public R2 integration tree. The independent QA
runner can check another commit by exporting it into temporary directories.

## Profiles

Run from the QA checkout. Choose a new output directory outside it for each run.
The CPU profiles hide CUDA. The dev group supplies pytest and USD. Keep
Gymnasium installed so a single pytest invocation imports the real wrapper
and exercises the missing-package simulation together.

On Ubuntu 24.04 the CPU profiles need the headless stack used by
[manual CI](../../.github/workflows/ms4-qa.yml). Install system packages
when provisioning a private runner. On a shared host, use an existing
provisioned environment or a separate container. Keep the CPU smoke strict.

```bash
# Private Ubuntu runner setup
sudo apt-get update
sudo apt-get install -y --no-install-recommends libgl1 libglib2.0-0t64 libosmesa6 libosmesa6-dev strace
strace -qq -o /dev/null python -c 'pass'
export PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1
```

```bash
uv sync --frozen --extra newton --extra gymnasium
source .venv/bin/activate
work=$(mktemp -d)
python -m tools.qa.run fast --out "$work/fast"
```

| Profile | Checks | Additional requirements |
|---|---|---|
| fast | API, isolation, snapshots, impact and metric gates, QA faults, real file reads, camera calibration and recorded PickCube on both CPU solvers | Linux, Git, locked development environment, OSMesa and strace |
| standard | CPU pytest except Menagerie, PPO and Gymnasium, base and extras wheel installs with example, L5 CPU samples and historical inputs | uv, CPU Torch in the active interpreter or a separate PPO environment |
| full | Standard plus Menagerie, CUDA, both module suites, four archives on both devices, CPU/CUDA events and all 68 quick comparisons | Pinned Git objects, shared GPU locks, reference data and MS3 interpreter, OSMesa and PyOpenGL for optional software rendering |
| integration | Focused combined-module tests and four feature modes on **one** integration commit | Target Git object and CPU prerequisites including Torch. Add a shared lock and an eligible GPU for the default two-device selection. |

The full QA profile has a bounded first-round scope. It checks the original
additive branch pins and requires matching production files. Use
`integration --revision` for R2 and later merged trees. The separate
[`benchmarks.report --suite full`](../../benchmarks/README.md), large PPO
runs, multi-GPU determinism and an extended soak require a separate resource
window. The QA profile never records or replaces a PhysX reference.

```bash
# With Torch in the active environment
uv pip install --python .venv/bin/python torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m tools.qa.run standard --out "$work/standard"
# With the optional interpreter and its own support directories
python -m tools.qa.run standard --out "$work/standard-separate" \
  --ppo-python "$PPO_PYTHON" --ppo-path "$PPO_SUPPORT"
```

The runner sets the checkout first in PYTHONPATH for PPO. Support paths
must match that interpreter's Python version. The PPO tests execute tiny
CPU updates, evaluation and episode boundary checks. They do not estimate
policy quality. The Gymnasium wrapper runs in both environments, so do not
add the two pass counts to estimate unique coverage.

For a read-only environment with Gymnasium installed outside site-packages,
pass `--optional-dir /path/to/optional` to a profile. It appends only that
directory to the source root for pytest on the main interpreter. Keep the
separate PPO interpreter's support modules in `--ppo-path`.

Read `report.json` for the launcher, each `*.pytest.json` for the test
interpreter and `wheel.json` for the isolated installs. Each records its own
`executable`, `python_path` and `packages`. For duplicate distribution names,
the version follows `importlib.metadata.version` and `duplicate_packages` lists
the candidates in discovery order with their installation roots. A distribution
name need not match an import name. Check `loaded_modules` for the actual files
of ordinary top-level modules loaded at capture time. The collector does not
force optional or lazy imports. The stage's `pythonpath` is the path passed to
the child before interpreter startup. Raw receipts can include local paths.

The default wheel mode resolves from the wheel metadata in each new venv.
`--locked-deps` first syncs only the corresponding base or extras dependencies
with `--frozen --no-install-project --no-dev`. This supports offline caches
missing resolver metadata and has narrower coverage. In both modes the tool
checks every tracked package member, rejects extra or duplicate entries, runs
`uv pip check` and uses isolated interpreters outside the checkout. Set
`UV_OFFLINE=1` only with an appropriate cache. A cache miss is an incomplete
install check. Keep that log even after a successful retry.

## Full run on a shared machine

Use the project's shared device lock directory. Choose the physical index
after checking load. The runner fails a stage immediately if the lock is held,
memory use reaches 1,100 MiB or utilization reaches 20%. It repeats these
checks before each GPU job. The lock coordinates project processes only.
CUDA inside the child sees logical device 0. Do not run raw CUDA probes
outside this reservation mechanism on the shared server.

```bash
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
# Supply absolute paths and the actual shared lock directory.
python -m tools.qa.run full --out "$work/full" \
  --gpu "$GPU" --lock-dir "$LOCK_DIR" --baseline "$ARCHIVE/quickClose.json" \
  --ms3-python "$MS3_PYTHON" --ppo-python "$PPO_PYTHON" --ppo-path "$PPO_SUPPORT"
```

Configure MS3 asset lookup before a live run. The MS3 subprocess changes
working directories, so a relative interpreter path can fail. To use a
separately captured quick run from this candidate, replace
`--ms3-python "$MS3_PYTHON"` with `--candidate "$CURRENT/quick.json"`. The
runner checks Git identity and production inputs, and records the imported
path. Keep its original logs. For a standalone comparison run the following.

```bash
python -m tools.qa.physics --baseline "$ARCHIVE/quickClose.json" \
  --candidate "$CURRENT/quick.json" --out "$work/physics-comparison.json"
```

The reviewed 31d901be JSON has a pinned SHA-256. Partial reports and an
identical copy of that file cannot serve as a new check. The comparator
reuses the upstream status comparison, then checks details and raw replay
measurements, including per-seed outcomes. Clean embedded commit IDs that
match their respective headers are listed separately as provenance changes.
New reports use the benchmark module selection manifest. The QA comparator
retains newly introduced measurements in `added_measurements`. The four
quick limit records must each describe a full 481-sample trace and consistently
distinguish settled times from an unsettled null. Historical inputs that predate
this section remain readable. No historical value is inferred for a new metric.
Other measurement changes request review. A no-new-regressions verdict leaves
all persistent tolerance violations open. With no report inputs the command
checks only the historical table, reference manifest and tolerances.

For a direct scored comparison, use two complete reports from the same
suite and conditions. The [R3 plan](R3-PLAN.md) defines the metric fields,
zero deterioration margin and explanation scope.

```bash
python -m benchmarks.compare_reports "$BASELINE" "$CANDIDATE" --out "$work/diff.json"
```

An increased excess within an existing violation fails even with a smaller
aggregate maximum. Missing scores and new violations fail. A changed unit,
direction or threshold invalidates the comparison. The diff includes
`metric_summary`, `resolved_metrics` and `unassessed`. Old checks with no
baseline scores keep their status checks only. Review them separately.
Raw R2 limit rows can supply scores. Their original files remain unchanged.
Exit codes are 0 for no detected regression, 1 for regressions and 2 for
invalid inputs. A zero exit does not clear historical misses.

## Check an integration commit

Run from QA with the target commit available locally. Fetch the object into
the isolated QA repository if necessary. Use the actual project lock.

```bash
rev=$(git rev-parse --verify "$CANDIDATE_SHA^{commit}")
# CPU only. This writes the distinct profile integration-cpu.
python -m tools.qa.run integration --revision "$rev" --cpu-only --out "$work/integration-cpu"
# Both devices. Use only when the shared GPU is available to this run.
python -m tools.qa.run integration --revision "$rev" --gpu "$GPU" \
  --lock-dir "$LOCK_DIR" --out "$work/integration"
```

All four directories contain the same committed code. A uses native state,
B enables asset recording, C enables vision and D enables both. The script
reads the public observation clock when present. It checks module tests,
integration tests, environment tests, agent core, control step and multi-axis
joint tests on the exported sources. No local integration edits enter the checkout.
If the revision already includes a QA probe, `sources.json` records its digest
as `integrated_probe_sha256` alongside the actual `probe_sha256`. The runner
installs the same probe in each temporary copy. It also stages the pytest
receipt plugin and its package helper in the copy used for module tests.
A visual rebind must advance
`binding_generation` from 1 to 2 while preserving all other runtime settings.
The original and rebuilt readbacks are retained in `runtime.json`.
For a direct check of the user example on that revision run
`python -m examples.integration.pickcube --out "$work/recording"` from the
integration source root with CUDA hidden.

## Reproduce a CPU integration finding

The [audit](AUDIT.md) gives full commit IDs. The checkout needs all three
objects. The exporter checks the common parent and rejects overlapping or
non-additive paths. Each source gets the same QA probe. No Git branch is
switched. Source commits, additive file lists and the probe digest live in
`sources.json`. The runner discards temporary exports after retaining evidence.

```bash
# Add --revision "$rev" to check four modes of one integrated revision.
python -m tools.qa.exports --out "$work/src"
export CUDA_VISIBLE_DEVICES=""
mkdir "$work/cpu"
status=0
for case in A B C D; do
  (cd "$work/src/$case" && PYTHONPATH="$PWD" python tools/qa/pickcube.py \
    run "$case" --device cpu --out "$work/cpu/$case") || status=1
done
python tools/qa/pickcube.py compare --device cpu --out "$work/cpu" || status=1
test "$status" -eq 0
```

The probe uses Panda joint deltas in two worlds at 240/60 Hz. Seed 2800 starts
in success, seed 45 starts outside the goal. Actions come from seed 36.
A selected reset follows the first action. The other world reaches the time
limit on action three. Each run checks runtime bindings, rigid and joint state,
reward, success, termination, truncation, clocks, snapshot restoration,
rebuild and closure. B and D record and verify resources. C and D also check
front and wrist RGB, depth, segmentation and world XYZ. If the public
unprojection API rejects a pose, the probe records the raw matrix, checks
the points independently using rays and axial depth, and still fails.

Each `frames.npz` has axes for replay, boundary and world before the image
dimensions. Use `runtime.json` for their names. The boundaries are initial,
step 1, partial reset, step 2 and step 3. The first step and partial reset
share a clock. The archive includes both reported and expected optical
transforms plus the live Panda hand pose. The expected wrist uses the
physical link and the configured mount. The front camera stays fixed.
`comparison.json` retains C/D digests and changed scalar counts by world.
Reset-only archives cannot establish full coverage. Keep them as historical
evidence. Re-run the probe for the complete comparison.

CPU repeat and cross-combination deltas must be zero. CUDA repeats from two
ordinary resets define observed ranges for each continuous coordinate.
Restoration and reconstruction are evaluated separately. Disjoint ranges
or excursions request review. Two controls cannot establish statistical
equivalence. The standalone comparator returns 2 for review and 1 for a
failed contract. A camera error still fails when the trajectory is unchanged
or under review. Events, clocks and initial states remain
strict within one device. Across CPU and CUDA, `devices.json` checks event
flags and clocks exactly and reports continuous differences at each boundary
of each replay. State index 18 is the grasp bit and has its own discrete
check. `semantic_status`, `numeric_status` and `frame_status` distinguish
contract failures from continuous drift.

The follow-up probe at `199e29af` checks each archive independently against
the fixed PickCube-v1 state contract. It reconstructs both displacement
vectors, success and normalized dense reward after each action. Use the same
host arithmetic and NumPy environment for recording and verification. A
difference between valid CUDA rewards remains a numerical observation.
An incorrect reward for a run's own state fails, even if all four cases
agree. The image check uses the two contiguous groups of Newton bodies.
A pixel change with identical body poses in that world fails, even if the
other world moved. When the corresponding scene moved, changed pixels
require review. The frozen R3 experiment used `8cce7aea`. Keep the original
outputs and compare disposable copies when reviewing older archives.

## QA-08 balanced blocks

Follow the [predeclared orders](R3-PLAN.md) on one locked revision. This is
a separate, short PickCube experiment. It includes no training or large
benchmark suite. Use a clean QA checkout. The CPU command rehearses the
sequence in 16 processes. Run the CUDA command only after allocation.

```bash
python -m tools.qa.blocks --device cpu --revision "$rev" --out "$work/blocks-cpu"
python -m tools.qa.blocks --device cuda --revision "$rev" --gpu "$GPU" \
  --lock-dir "$LOCK_DIR" --out "$work/blocks-cuda"
```

Each CUDA launch takes the shared lock, rechecks telemetry and selects the
pinned physical UUID. Keep `plan.json`, `card.json`, all `trial.json` files
and block comparisons. Exit 3 denotes an unstarted job blocked by a resource
or device check. To resume after the cause clears, repeat the same command
with `--resume`. Never replace a failed job. Changes to source, device or
interpreter, interrupted jobs and missing evidence prevent pooling.

`summary.json` reports four ordinary CPU observations or eight CUDA resets
per case. The five paired contrasts are AB, AC, AD, BD and CD. For each
coordinate, report the maximum within-case span, counts outside the reset
range for restore and rebuild, paired absolute maxima by block, maximum
absolute mean difference and positive range gaps. Each replay is a nested
observation. A varied continuous CUDA field yields descriptive review.
The sample provides neither a release tolerance nor a causal estimate.

## Reporting and automation

- Exit zero means the selected scope completed with no blocking finding.
  Read `report.md`, `report.json`, individual `*.pytest.json` receipts, stage
  logs and per-case `runtime.json`. Collection skips, undeclared xfails,
  XPASS, empty or incomplete selections and missing hardware require attention.
  The sole reviewed strict xfail is heterogeneous actor replication.
  A missing interpreter or unavailable GPU blocks launch. Once started,
  a signal, timeout or malformed or absent pytest receipt fails that stage.
  The optional `--pytest-timeout SECONDS` applies per pytest process.
  Review selected, deselected, missing, duplicate, overlapping and unexpected
  node IDs. The runner keeps local HTTP fixtures on loopback.
- Pass `--previous /absolute/path/to/report.json` to compare the same profile.
  A disappeared node is missing, never fixed. Use warning counts and actual
  warning messages together. Native solver output remains in individual logs.
- L5 samples two worlds and eight synchronized steps per lifetime. Increase
  `--cycles` for a longer reserved run. The first lifetime warms up the process.
  Compare rates and post-close RSS, descriptor and process VRAM deltas only for
  matching workloads. Shared graphics devices invalidate performance deltas.
  Sampled maxima may miss peaks. Small drift alone does not establish a leak.
- [Linux CI](../../.github/workflows/ms4-qa.yml) is manual and CPU-only.
  It proposes Python 3.11–3.13 with fast and standard selections. No publishing,
  scheduled triggers or server credentials are involved. Review fast on proposed
  changes, standard before integration and full on a reserved Linux host.
  Retain original failures, retries, Git IDs, raw manifests and timings.

Preserve the pinned matrix as historical evidence when testing newer
integration commits. Review new input IDs before adding any new baseline.
Release assessment belongs to Core.
