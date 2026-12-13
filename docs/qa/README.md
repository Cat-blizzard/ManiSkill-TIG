<!-- Explains how to reproduce and interpret independent MS4 QA runs on Linux. -->

# MS4 Linux quality checks

Use the [coverage matrix and risk register](AUDIT.md) for scope. See the
[first acceptance record](HANDOFF.zh-CN.md),
[R2 tool verification](R2-STAGE1.zh-CN.md) and
[R2 joint acceptance](R2-ACCEPTANCE.zh-CN.md) for measured outcomes.
The [integration review](../ms4-validation/joint-r2.zh-CN.md) separately covers
the main Linux suite, solver measurements and release decision. The QA
branch carries tests and tools. Its Git history excludes the two development
branches.

## Profiles

Run from the QA checkout. Choose a new output directory outside it for each run.
The CPU profiles hide CUDA. The dev group supplies pytest and USD. Keep
Gymnasium installed so a single pytest invocation imports the real wrapper
and exercises the missing-package simulation together.

```bash
uv sync --frozen --extra newton --extra gymnasium
source .venv/bin/activate
work=$(mktemp -d)
python -m tools.qa.run fast --out "$work/fast"
```

| Profile | Checks | Additional requirements |
|---|---|---|
| fast | L1–L2 API and isolation, snapshots, impact and manifest tests, QA fault injection, historical inputs | Linux, Git, locked development environment |
| standard | CPU pytest except Menagerie, PPO and Gymnasium, base and extras wheel installs with example, L5 CPU samples and historical inputs | uv, CPU Torch in the active interpreter or a separate PPO environment |
| full | Standard plus Menagerie, CUDA, both module suites, four archives on both devices, CPU/CUDA events and all 68 quick comparisons | Pinned Git objects, shared GPU locks, reference data and MS3 interpreter, OSMesa and PyOpenGL for optional software rendering |
| integration | Focused combined-module tests and four feature modes on **one** integration commit | An integration Git object, the shared lock and one eligible GPU. No MS3 or training environment required. |

The full QA profile has a bounded first-round scope. The separate
[`benchmarks.report --suite full`](../../benchmarks/README.md), large PPO
runs, multi-GPU determinism and an extended soak require a separate resource
window. The QA profile never records or replaces a PhysX reference.

```bash
# With Torch in the active environment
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

## Check an integration commit

Run from QA with the target commit available locally. Fetch the object into
the isolated QA repository if necessary. Use the actual project lock.

```bash
rev=47d8bdeb092b4b1fae62244156fbf27c45807ef3
git fetch /path/to/ms4-integration "$rev"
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

CPU repeat and cross-combination deltas must be zero. CUDA repeats from two
ordinary resets define observed ranges for each continuous coordinate.
Restoration and reconstruction are evaluated separately. Disjoint ranges
or excursions request review. Two controls cannot establish statistical
equivalence. The standalone comparator returns 2 for review and 1 for a
failed contract. A camera error still fails when the trajectory is unchanged
or under review. Events, clocks and initial states remain
strict within one device. Across CPU and CUDA, `devices.json` checks event
flags and clocks exactly and reports continuous differences at each boundary.

## Reporting and automation

- Exit zero means the selected scope completed with no blocking finding.
  Read `report.md`, `report.json`, individual `*.pytest.json` receipts, stage
  logs and per-case `runtime.json`. Collection skips, undeclared xfails,
  XPASS, empty or incomplete selections and missing hardware require attention.
  The sole reviewed strict xfail is heterogeneous actor replication.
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
