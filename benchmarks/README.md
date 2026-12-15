# MS4 consistency and speed benchmarks

These scripts compare ManiSkill 4 (Newton, MuJoCo Warp) with ManiSkill 3.0.1 (SAPIEN,
PhysX CPU and GPU) and write one Markdown report.

## Run

From the repository root, in the MS4 environment:

```
python -m benchmarks.report --suite quick            # about 10 minutes, for every PR
python -m benchmarks.report --suite full             # everything
python -m benchmarks.report --suite quick --gpu 2    # pick the physical GPU
```

The report goes to `../ms4-work/reports/parity-<commit>.md` if that folder exists, else
to `./parity-<commit>.md`; `--out` overrides it. A JSON file with the same name holds
the summary table.

The report exits nonzero on execution errors, including Newton capacity overflow.
An ordinary result beyond a physics tolerance is listed as `exceeds`.
The report enables capacity checks by default. To measure their overhead, compare
matched runs with and without `--no-capacity-check`. The simulation exposes
`NewtonSimConfig.contacts_per_world` and `NewtonSimConfig.constraint_rows_per_world`.
Leave the constraint budget unset to use Newton's estimate. An overflow error reports
the effective budgets and the first affected physics step. The contact budget is
shared across worlds. Constraint rows are tracked by world and can also be used
by joints, limits, and other constraints. Newton 1.8.0 reports internal mesh contact
reduction buffer overflow through its own warning. Its overflow observable covers
the rigid contact pool and solver workspaces.

```sh
python -m benchmarks.capacity_overhead --gpu 3 --num-envs 256 --seed 2026 \
    --out benchmark_results/m2-capacity-overhead.json
```

In the T2 test with 256 worlds on an RTX 5090 at 240/60 Hz, eager stepping took
21.207 ms per control step with checks disabled and 21.806 ms with a read at
each timing group. CUDA Graph replay took 1.842 ms with group-boundary reads
and 1.935 ms with reads at each control step. Timing groups were repeated when
the shared GPU showed other compute. The graph runs with checks off and on had
overlapping measurements.

## Default behavior to review before merging

Commit `1dc0520` changed four defaults that affect comparisons with earlier MS4 runs.

- Collision shapes without a material now use friction 0.3, matching MS3's default.
  The M2 task replay already provided that material explicitly.
- Dynamic actors use their authored mass, center of mass, and inertia when those
  are provided. Shape-derived mass properties remain the fallback.
- `set_scene_idxs([0]).build_static()` builds in world 0. Use
  `build_shared_static()` for a single ground or other static object shared across
  all worlds.
- Undriven, effort-driven, and zero-gain axes without authored limit settings use
  MuJoCo's native mass-normalized limit. Axes with an active PD drive use the
  existing Newton force-space gain conversion. An authored limit response takes
  precedence. The difference between these two paths is a known limitation, and
  native limits still exceeded the 2 mm drawer criterion in M2.

The USD importer preserves authored limit stiffness and damping in SI units.
On Newton 1.8.0 it warns when the force-space conversion can change the transient
response or falls back to a native limit because only one gain is positive.
An authored MuJoCo `solreflimit` takes precedence. The upstream
[joint limit issue #5787](https://github.com/newton-physics/newton/issues/5787)
tracks the conversion. The contact issue covers a separate path that accepts
force-space gains. The stock contact uses native solver parameters. The CPU probe
records the actual parameters and measures a one-contact drop on the two paths.
[Contact issue #5762](https://github.com/newton-physics/newton/issues/5762)

```sh
python -m benchmarks.contact_response_probe --out benchmark_results/m2/contact-response.json
```

With Newton 1.8.0 and MuJoCo Warp 3.17.0, the elliptic force-space probe
requested damping ratio 1.1 and measured 0.247 at 1000 Hz. The sphere rebounded
8.41 mm, then settled 4.97 mm into the plane, close to the 4.91 mm static
prediction. The stock MS4 probe at 240 Hz used `solref=(0.02, 1)` and recorded
no rebound. The probes verify their respective parameter paths at their stated
frequencies.

## Sections

| Section | Module | Suites | What it compares |
|---|---|---|---|
| Layer 1: compiled model | `layers/compile_parity.py` | quick, full | Bodies, shapes, joints and drives of the Panda, xArm6, SO100, the generated drawer cabinet and one actor per shape kind, in the world frame, against PhysX |
| M1 three-way tracking | `layers/m1_tracking.py` | quick, full | M1's joint target sequences replayed by MS4 (CPU, GPU) and PhysX (CPU, GPU); every number of M1 report 3.3 recomputed. Full adds the no-force-limit and zero-damping variants, and the MS4 GPU with 1 and 1024 worlds against the MS4 CPU (M1's flag: 0.01 rad, 1 mm) |
| M1 drawer | `layers/m1_drawer.py` | quick, full | ±10 N on the generated drawer, MS4 at 1 and 1024 worlds. Historical M1 values, current replay regression, and the 2 mm overshoot criterion |
| M1 force limit | `layers/m1_force_limit.py` | quick, full | Effective drive force of a slider under a force limit; M1 report 3.5 |
| Layer 2: basic scenes | `layers/basic.py` | quick (part), full | A cube in free fall against the exact semi-implicit Euler solution; a cube at rest; a cube on slopes of 15 to 45 deg against Coulomb friction; stacks of 3 and 5 cubes; and how each engine combines two friction coefficients. MS4 on the CPU and the GPU (1 and 1024 worlds), PhysX CPU and GPU |
| Layer 2: joint limit impact | `layers/limit.py` | quick (part), full | A link of 0.1, 1 or 10 kg on a prismatic joint hitting its limit at 0.1 to 1 m/s: overshoot, settling time, rebound. MS4 with the native MuJoCo limit and with explicit ke 1e5 and kd = 2√(ke m), PhysX CPU and GPU |
| Layer 2: grasp | `layers/grasp.py` | quick (0.2 kg, finger sets A and B, CPU), full | The Panda picks up a 4 cm cube of 0.05 to 1 kg, lifts, shakes, lowers and releases it, replaying joint targets planned by ManiSkill 3's motion planner: push while closing, finger gap, penetration, slip, whether the cube drops, where it ends. MS4 with four finger settings (as now; armature 0.1; also limit solimp dmax 0.99; pad friction 1.15) on the CPU and the GPU (1 and 1024 worlds), PhysX CPU and GPU. Full also counts how often the cube drops over 5 runs with its start moved by 1e-6 m (and, on a GPU, 5 runs as planned): the flip rate |
| Layer 2: contact detection per physics step | `layers/contact_frequency.py` | full | Contacts detected once per control step (MS4's default) or before every physics step (`NewtonSimConfig.collide_every_substep`): the cube at rest, the stack of 5, the 35 and 45 deg slopes and the grasp (0.2 and 1 kg, finger sets A and B) on the MS4 CPU next to PhysX CPU, and the GPU time of a control step for T1-T3. Recorded only |
| Layer 3: task replays | `layers/tasks.py` | quick, full | ManiSkill 3's motion planning solutions of PickCube, PushCube, PullCube and StackCube (Panda, `pd_joint_pos`, seeds 0-49, 100/20 and 240/60 Hz), recorded on PhysX CPU, then replayed open loop in the framework's scene on PhysX CPU and GPU and the MS4 CPU and GPU (one world per seed) and judged by one rewrite of the success checks: success rates against PhysX CPU's (G6: 5 points), agreement per seed, object position differences, the same after holding each start for 0.5 s, flip rates (start moved by 1e-6 m; on a GPU also repeated, shuffled across worlds and, on MS4, 20 copies of each seed) and seed classes (agree, chaos, physics). MS4 CPU with grasp finger set B as well. Quick: 5 seeds per task at 100/20 Hz, MS4 CPU |
| Layer 4: determinism | `layers/determinism.py` | quick (D3, part), full | Whether MS4 and PhysX reproduce their own runs bit for bit: same process, another process, reference world 0/5/15, N = 1/16/256/1024, identical worlds, CUDA graph on and off, a second GPU, warp CPU; PhysX CPU with and without enhanced determinism. Else the largest difference at control steps 1, 10, 60, 180 |
| Speed | `layers/throughput.py` | quick (T2, MS4 with its graph only, N = 1/1024/4096), full | `env.step` of MS4 (Newton, CUDA graph) and ManiSkill 3 PhysX GPU on the same GPU, scenes T1-T3 with 1 to 4096 worlds at 240/60 Hz; the ratio MS4/PhysX against the 70 % target, and MS4's time split into collision detection, physics steps and the rest, synchronized with the graph off, and as the GPU's time of each part run as a graph of its own |

In layer 1 a value over its tolerance is explained only by an entry of
`KNOWN_DIFFERENCES`, whose condition must hold for it (exact values, or the property
the reason states). `tests/parity/test_compile_parity.py` pins which known differences
occur in which scene and how often; entries marked as MS4 defects are left unfixed for
a decision.

The M1 tracking and force sections compare the reruns with M1's printed digits
(`common/digits.py`). The tracking report also flags arm differences over 0.01 rad
and finger differences over 1 mm against PhysX CPU. M1's joint target sequences are stored in
`reference/ms3-3.0.1/tracking/seq_*.npz`, not regenerated. Numbers that the report
printed wrongly are listed in `m1_tracking.KNOWN` with the reason and what holds
instead; `tests/parity/test_tracking_parity.py` checks them. MS4's spread over the 16
worlds changes from run to run, so `m1_tracking.RECORDED` shows it next to M1's number
without comparing it.

The drawer uses MuJoCo's native limit (solref 0.02 s, damping ratio 1). The table keeps
the original M1 results beside the current MS4 expectations. At 60 Hz control samples
the ±10 N replay overshoots by 3.82 mm on opening and 3.60 mm on closing (M1: 24.8
and 24.7 mm). Both still exceed the independent 2 mm impact criterion. The physical
impact rig samples every 240 Hz step and also measures rebound and settling time.

At 240 Hz physics and 60 Hz control, sampling each physics step gives drawer peaks
of 4.011 mm opening and 3.743 mm closing with the native limit. Testing a time
constant of two physics steps and damping ratio 1.5 reduced these to 1.997 mm
and 1.853 mm. At 120 Hz they reached 4.204 and 3.795 mm. On the frictionless
0.1/1/10 kg impact rig, that candidate passed the 2 mm criterion on six of nine
240 Hz cases, with peak rebound 11.1% of impact speed. None of the nine stayed
within 1 mm and 1 cm/s by 0.2 s. The PhysX CPU reference met all three criteria
on all nine cases.

Layer 2 (`scenes/basic.py`, `scenes/limit.py`) builds its scenes with explicit materials
and masses, so neither engine's defaults enter; PhysX's default body damping is set to
0. The grasp (`scenes/grasp.py`) keeps the Panda as it is and PhysX's default damping:
it measures what a ManiSkill user gets. Its joint targets are planned once on PhysX CPU
with ManiSkill 3's mplib planner, which runs in its own environment
(`ms3-plan-env`, numpy < 2), and stored as `reference/ms3-3.0.1/grasp/plan.npz`; every
side replays them. Its tolerances (`tolerances.py`, each with its source) come from the thresholds of
the ManiSkill tasks the scenes stand for and were fixed before the first run. A number
over its tolerance on an MS4 column is explained only by an entry of `basic.KNOWN` (or,
for the limits, the reasons in `limit.py`); `tests/parity/test_basic_scenes.py` and
`tests/parity/test_limit_impact.py` check the metrics and that the explained differences
still occur as stated.

The incline check uses the projected cube footprint to identify side, uphill, and
underside exits. It keeps the existing tilt and acceleration windows. A normal
downhill departure ends exit classification. The 35° lateral-throw regression
passes the original 1.43° tilt and 5% acceleration thresholds (0.616° and 0.150%
in the measured run) and exceeds the side-exit criterion.

Layer 3 (`scenes/tasks.py`) records ManiSkill 3's own motion planning solutions
(`mani_skill.examples.motionplanning.panda.solutions`) of four tasks once per seed on
PhysX CPU, in the planning environment, at ManiSkill 3's default 100/20 Hz and at
MS4's 240/60 Hz: the start state, every action, success after every step and the
objects' poses every 5 steps, in `reference/ms3-3.0.1/tasks/`. Every side replays
them open loop in a scene built after ManiSkill 3's (`replay_scene`: the table as a
kinematic box, the cubes, the Panda at its place; the goal is only a point), from the
recorded start, and the same code judges them all (`ms3/task_success.py`, numpy only,
imported on both sides): the success checks of ManiSkill 3.0.1's `evaluate`, with
`is_grasping` from the finger contact forces (MS4: MuJoCo Warp's contact forces of the
last physics step). PhysX CPU's replay must reproduce the recording within 1e-6 m.
Each live worker hashes the solution archive it reads and writes that SHA-256 into
its output. The report verifies each worker's digest against the selected plan.
Historical PhysX outputs without a digest are labelled unverified. Their manifest
entries identify the plans shipped with them, so replacing a plan requires fresh
PhysX replays.
Open-loop replays are sensitive to the start, so a seed judged otherwise than on PhysX
CPU counts as chaos if it flips on its own on either side, and as a physics difference
if both sides are stable. The MS4 replays run in worker processes
(`common/workers.py`), eight CPU ones at once. `tests/parity/test_tasks.py` checks the
recordings, the stored replays, the success rewrite against ManiSkill 3's own outcome,
and the comparisons.

The StackCube limit diagnostic replays identical recorded inputs and changes only
the two Panda finger limit responses. It records joint limit rows, loaded
contacts, and motion of cube A relative to the tool center point at every physics
step. In the stock 240/60 Hz profile, seed 0 lost bilateral load at step 650 and
reached 2 mm of relative motion at step 661 under both limit settings. Neither
finger had an active limit row between the loaded lift and the loss of load.
Seed 4 succeeded in both runs. The diagnostic uses eager stepping for readback.

```sh
CUDA_VISIBLE_DEVICES=3 python -m benchmarks.scenes.stackcube_limits \
    --profile stock-240 --device cuda:0 --seeds 0 4 \
    --out benchmark_results/m2-stack/reproduce
```

### Newton integrator selection

Pass the integrator in the simulation configuration when creating a task.

```python
from mani_skill.envs import make
from mani_skill.sim.newton.sim import NewtonSimConfig

env = make(
    "PickCube-v1",
    sim_config=NewtonSimConfig(viewer_backend="viser", integrator="discrete"),
)
```

The default is `implicitfast`. The configuration accepts the MuJoCo Warp integrator
names `euler`, `rk4`, `implicit`, `implicitfast`, and `discrete`.

### Physically constrained task replays

Generate new absolute Panda commands from the archived starts and evaluate the same frozen
commands with each integrator. The source recordings and standard task evaluator remain
available for the archived replay. StackCube preserves the recorded approach and grasp,
lowers the carried cube until the lower cube supplies stable support, and then opens.
PushCube aligns the push to the cube side from the URDF collision geometry and checks the
finger-to-table clearance of each command.

```sh
python -m benchmarks.scenes.stackcube_motion --out benchmark_results/stack-motion
python -m benchmarks.scenes.pushcube_motion --output benchmark_results/push-motion.npz
python -m benchmarks.scenes.physical_replay \
    --commands benchmark_results/stack-motion/actions.npz \
    --include-original --output benchmark_results/stack-motion/paired.json
python -m benchmarks.scenes.physical_replay \
    --commands benchmark_results/push-motion.npz \
    --include-original --output benchmark_results/push-motion-paired.json
```

Both generators accept `--seeds` for an ordered subset. Replay uses 240 Hz physics and
60 Hz control and collision refresh. Both generation and replay verify the recording
against the task's 240/60 Hz SHA-256 in `reference/ms3-3.0.1/MANIFEST.json`. The command
bundle also records the source hash, ordered seed selection and clock. Keep the generated
commands and JSON report separate from each other and the input files.

To use a separate initial-state fixture, pass the same `--source` during generation and
replay. Keep the fixture's `manifest.json` alongside the NPZ. For example, a PushCube
fixture derived from the 240/60 Hz recording uses the following layout.

```json
{
  "pushcube": {
    "template_sha256": "<SHA-256 of tasks/pushcube_240hz.npz>",
    "fixture_sha256": "<SHA-256 of the fixture NPZ>",
    "seeds": [6, 8, 12]
  }
}
```

Use `stackcube` and its matching template for StackCube. Store the full seed order in
the manifest before applying any `--seeds` subset. Existing holdout manifests containing
these fields work unchanged.

Layer 4 (`scenes/determinism.py`) has three scenes: D3, the Panda tracking M1's S3
targets with a cube held at its fingers, which close at 0.2 s (S3 itself keeps the
gripper open); D1, an undriven Panda swinging from a fixed root with no contact; D2,
an undriven Panda on the ground collapsing onto three stacked cubes. World 0 holds the
reference start; the other worlds start from states perturbed with their own seed.
Every MS4 run is a worker process; `--second-gpu` names the GPU for the cross-GPU rows
(left out without it). Rows are bitwise or not, with no pass line;
`tests/parity/test_determinism_bounds.py` checks the comparison code.

On an RTX 5090 with Newton 1.8.0, MuJoCo Warp 3.17.0 and Warp 1.19.0, D3
diverged at the first control step in each of five comparisons over 180 steps with
16 worlds (same process, fresh process, reference world 5, reference world 15 and
identical worlds). Setting `CollisionPipeline(deterministic=True)` gave the same
five first-divergence steps. After collision detection, Newton's conversion kernel
allocates rows in MuJoCo Warp's contact buffer using an atomic counter. Setting
the GPU solver's `deterministic` argument to
`wp.DeterministicMode.RUN_TO_RUN` raised `WarpDeterminismError` during kernel
compilation because `update_dof_force_properties_kernel` combines direct writes
and atomic updates on `dof_damping`.

Setting MuJoCo Warp's own determinism flags and sorting Newton contacts were also
tested together for D3 on the same GPU. The first unequal control steps were 16
for same-process repeat, 16 and 2 for reference worlds 5 and 15, and 1 for the
batch of 16 identical worlds. All four comparisons covered 180 control steps.

The speed scenes (`scenes/throughput.py`) are laid out as ManiSkill 3's PickCube: T1,
the Panda alone following sines; T2, the hand circling above a cube on a table; T3, the
closed gripper pressing on a stack of three cubes and sweeping across it. Each
measurement runs in its own process: 50 warm-up control steps, then 5 groups of 200,
the GPU synchronized around each group, the median group reported. A group that finds
another program computing on the GPU is measured again and counted. Without
`--ms3-python` the PhysX columns come from `reference/ms3-3.0.1/throughput.json`, and
only if it was recorded on the same GPU model.

## Fixed surfaces and Panda tabletop contacts

The full `contact_frequency` section includes an experimental response for a cube
sliding on a fixed slope. Set both `collide_every_substep=True` and
`correct_static_surface_slip=True` in `NewtonSimConfig` to reproduce it. A registered
environment accepts this configuration through `make(..., sim_config=cfg)`.
The correction acts on three-row elliptic contacts between a movable box and a
world-attached box or plane.
It changes the normal acceleration reference as tangential slip develops. A kinematic
table has its own moving body and uses the ordinary solver response.
The correction fades to zero as penetration increases from one to two contact
impedance widths. It also switches off when normal speed exceeds the speed of a
free fall over the box's shortest half-extent. The oblique impact regressions at
240 Hz compare both maximum penetration and peak upward speed with the stock
solver for a box dropped at 1 m/s down and 1 or 4 m/s across.

The full `tasks` section also replays the four Panda tasks on the GPU with a separate
table configuration. The table box has priority 1, solref (0.018, 1) and solimp
(0.9997, 0.9997, 0.001, 0.5, 2). Contacts are refreshed every physics step and both
finger joints use armature 0.1 kg. This variant allows 60 Newton iterations and
20 line-search iterations. The stock run uses 30 and 10. Higher priority selects the table's friction
for contacts involving that box. Contacts between fingertips and movable cubes keep
their own material parameters. The worker uses the same recording and success check
as the stock run. See the per-seed comparisons at both 240/60 Hz and 100/20 Hz.

## Layout

| Path | What |
|---|---|
| `report.py` | Command entry point |
| `tolerances.py` | Every tolerance and where it comes from |
| `common/` | Record serialization, run information, timing, worker processes |
| `scenes/` | Scene definitions, written once with MS4 builders |
| `layers/` | MS4 runs and comparisons, one module per report section |
| `ms3/` | The ManiSkill 3 side; runs inside a ManiSkill 3 environment |
| `reference/ms3-3.0.1/` | Stored ManiSkill 3 results and `MANIFEST.json` |
| `ms3-env/` | `pyproject.toml` and `uv.lock` of the ManiSkill 3 environment |
| `ms3-plan-env/` | The same for ManiSkill 3's motion planning (numpy < 2) |

## The ManiSkill 3 side

ManiSkill 3 and ManiSkill 4 are both the package `mani_skill`, so they cannot share an
environment. A scene (`scenes/env.py`) is exported as JSON (`common/records_io.py`);
`ms3/run.py TASK SPEC OUT` rebuilds it in SAPIEN (`ms3/parity_env.py`), runs one task
and writes the result to a file. `common/ms3.py` starts it in its own interpreter, with
the report's temporary folder as working directory, so ManiSkill 4 is never on its path.
Robots and URDF files are loaded on both sides by each version's own loader. One process
runs one PhysX backend: PhysX GPU can only be enabled before any other PhysX use.

Without `--ms3-python` the report reads the stored results in `reference/ms3-3.0.1`. To
run the ManiSkill 3 side live, or to record new reference data:

```
cd benchmarks/ms3-env && uv sync --frozen          # once
export MS_ASSET_DIR=/path/to/ms3-assets            # ManiSkill 3 downloads robots here
python -m benchmarks.report --suite full \
    --ms3-python benchmarks/ms3-env/.venv/bin/python --record-ms3
```

To plan the grasp and record the task solutions anew as well, add `--ms3-plan-python
benchmarks/ms3-plan-env/.venv/bin/python` (set up the same way); without it the stored
plan is replayed.

`--record-ms3` rewrites the reference files it produces and their entries in
`MANIFEST.json`: sha256, size, date, MS4 commit, GPU and command line (paths left out).
The manifest also holds the ManiSkill 3 package versions and the sha256 of
`ms3-env/uv.lock`, which `tests/parity/test_reference_manifest.py` checks. Commit
reference data changes on their own, with the reason in the message.


## First impact and force readback

```sh
python -m benchmarks.report --suite quick --only impact --out /tmp/ms4-impact.md
python -m benchmarks.report --suite full --only impact --out /tmp/ms4-impact-full.md
```

Drop a 64 g, 40 mm box from 6 mm clearance at 1.2 m/s onto a kinematic
table. The control interval is 1/60 s. Quick compares `implicitfast` and
`discrete` at 240 Hz, each with both contact refresh schedules. Full adds
480 and 960 Hz. The same compiled model and initial state are replayed
with a separately constructed Newton collision pipeline and solver.
The JSON companion includes the effective simulation settings and
per-tick signed gap, vertical velocity, contact candidate count and
momentum-based support impulse under `measurements`.

A pass checks free flight, support, direct Newton agreement and the force
reported for the last tick. Inspect the signed gap separately to assess
physical penetration. A contact candidate can carry zero impulse.
See [the development guide](../maniskill_3_to_maniskill_4_migration.md)
for the different APIs used by task environments and frozen replays.

## Fixed PickCube commands

Freeze inputs before changing collision timing or the integrator. A policy
will otherwise change its actions when the state changes. Save a single
uninterrupted prefix from `PickCube-v1` using `obs_mode="state"` and
`control_mode="pd_joint_delta_pos"`. Start at reset, with all bodies at
rest. Do not include an automatic reset, a live policy, or a partial reset
in the replay. For example, with a freshly built environment and a list of
batched normalized actions, record the drive readback after each step.

```python
from hashlib import sha256
from pathlib import Path
import numpy as np

def capture(env, actions, path: Path):
    first, _ = env.reset(seed=20000)
    states, commands, targets = [first.copy()], [], []
    for a in actions:
        commands.append(np.array(a, dtype=np.float32, copy=True))
        obs, _, terminated, truncated, _ = env.step(commands[-1])
        states.append(obs.copy())
        targets.append(env.agent.robot.get_drive_targets().numpy().copy())
        if (terminated | truncated).any():
            break
    with path.open("xb") as f:
        np.savez_compressed(f, obs=np.stack(states), action=np.stack(commands),
                            target=np.stack(targets))
    return sha256(path.read_bytes()).hexdigest()
```

Record the returned checksum with the run. `obs`, `action` and `target` are
float32 arrays with shapes `(T+1,N,42)`, `(T,N,8)` and `(T,N,9)`. The loader
checks the bytes, bounds and Panda controller equations before building a
scene. The archive represents a reset state and subsequent commands. A
mid-episode observation cannot reconstruct body velocities or solver history.

```sh
python -m benchmarks.replay_commands commands.npz --sha256 "$TRACE_SHA256" \
    --device cpu --mode target --execution direct --refresh --out /tmp/fixed-1
python -m benchmarks.replay_commands commands.npz --sha256 "$TRACE_SHA256" \
    --device cpu --mode target --execution eager --refresh --out /tmp/fixed-2
```

Use a fresh output path per condition. `target` fixes the nine drive targets.
`delta` fixes eight normalized actions and recomputes the targets from the
current joints. `direct` uses Newton on the bound model and bypasses the MS4
stepping loop. `eager` and `graph` use the public step and report only control
boundaries. Graph mode requires an active CUDA graph. Compare a common set
of tick indices. A per-tick minimum may be lower than every control sample.
Control runs at 60 Hz. Vary `--sim-freq` (default 240), `--integrator`
(default `discrete` for this tool), `--refresh` (off by default), `--worlds`
or `--steps` explicitly. The tool runs the prefix open loop without resets,
independently of the replayed success flags.

`result.json` includes runtime configuration, model and initial state hashes,
command hashes, measured drive hash and minimum vertical clearance while
`abs(x), abs(y) < 0.2 m`. In `samples.npz`, `drive` has a control-step axis.
The remaining arrays share the one-based `tick` axis. `gap` is the signed
clearance of the oriented cube above the table plane. `finger_gap` is the
largest separating-axis gap per collision box, minimized across boxes on
each finger. `finger_table_gap` measures each finger against the table plane.
Negative gaps indicate overlap. `relative` is the cube center in the TCP
frame. `velocity` contains world linear and angular velocities. `forces`
acts on the cube, ordered by table, left finger and right finger. In the
same order, `normal_impulse` sums active elliptic normal rows times the tick
duration, `rows` counts those contacts and `solver_dist` stores their minimum
input distance (+infinity for no row). Solver inputs precede the measured
post-step poses. Lengths are in meters, forces in newtons, impulses in N s.

## Check for new regressions

Keep a reviewed, complete JSON report and run the same suite against the
candidate, on the same device with the same dependencies and reference
inputs. Use the JSON companions written by `benchmarks.report`.

```sh
python -m benchmarks.report --suite quick --gpu 0 --save-work private-quick \
    --out candidate.md
python -m benchmarks.compare_reports baseline.json candidate.json --out changes.json
```

Match the baseline's MS3 mode and other options. The example uses stored
MS3 data. With `--ms3-python`, use the same live interpreter on both sides.
`--save-work` requires a new directory and keeps worker inputs and outputs
even if a later step fails. MS4 determinism runs are under
`private-quick/determinism/`. Full runs keep the collision frequency tests
in a separate `contact_frequency/` subdirectory so the later throughput
measurements retain different timings. Reports and raw files can contain local paths
and machine identifiers. Keep them private until reviewed. Without the
option the temporary report workspace is removed on exit.

A saved task worker JSON does not capture the parent process environment.
For a full comparison use `benchmarks.report` again. When debugging a single
MS4 task worker, explicitly restore the device visibility and
`MANISKILL_NEWTON_CHECK_CAPACITY` from the original run. The report sets
this variable to `1` by default and to `0` with `--no-capacity-check`.
Use a fresh output path. In the resulting NPZ, check each entry of
`runtime_groups_json` against the original, including
`runtime.simulation.compiled.capacity_check` and the step counts in
`runtime.simulation.iteration_flags_since_compile`. A missing flag history
cannot establish a count of zero warnings.

The Markdown heading identifies a partial run and lists the selected modules.
The JSON `selection` maps those modules to the section titles in `checks`.
The suite comparator rejects a partial selection even if both inputs used
the same `--only` filter. A legacy baseline must cover the expected number
of distinct sections. Its original selection and any samples discarded
before aggregation cannot be recovered. Use a reviewed hash for old inputs.

The comparison exits 1 for a missing row, execution error, new tolerance
violation, removed tolerance or lost explanation on a persistent violation.
When both reports have scores it also checks each case and metric. A newly
failing metric, a larger excess on an existing violation or a missing
baseline metric in the candidate fails the comparison. An improvement
elsewhere cannot offset that failure. A transition from finite settling
time to unsettled counts as deterioration. Units, thresholds and directions
must agree.
It exits 2 for malformed or incompatible reports, including duplicate check
names within a section, different suites, different reference MANIFEST
hashes, a missing measurement from an otherwise successful run, non-finite
JSON values or a baseline with execution errors. Reports without the `suite`
field need a separately verified baseline. No baseline is updated in place.

Inspect `metric_summary`, `resolved_metrics`, `persistent_violations` and
`unassessed` even after exit 0. The comparator can recover scores from
some historical raw measurements. Missing historical scores leave only
the status check. A new passing metric also appears in `unassessed` until
it has a baseline. Throughput and other `recorded` rows have no pass
criterion. The JSON diff includes input SHA-256 hashes and commit metadata.
Inspect `raw_measurement_changes` for added and changed runs. The list
includes changes to embedded commit IDs. Review per-seed and per-task
results before revising any default.

The joint limit experiment validates positions and velocities in every
world before summarizing world zero. Invalid samples make the section fail
and the report process exit 1. A finite trace that never settles has
`settled=false` and `settle_s=null`. Each run records validated world and
sample counts, overshoot, rebound, retreat and the available position spread.

See the [R3 integration report](../docs/ms4-validation/joint-r3.zh-CN.md)
for the paired measurements and the limits of the historical comparison.

## Normal load and support geometry

The full suite includes a standalone Newton pressure test. The file also
runs outside the repository without importing ManiSkill or loading assets.

```sh
python -m benchmarks.report --suite full --only loaded_box --out /tmp/pressure.md
python benchmarks/loaded_box.py --support corner --loads 50 --hz 240 \
    --integrators discrete --out /tmp/one-corner.json
```

A 64 g box starts on a face, edge or corner over the center of a level
kinematic table. The load acts vertically through its center of mass.
Each sample includes a post-step pose, vertical speed, clearance and load
alongside the contact inputs and normal force from that solve. Normal force
is comparable to the vertical momentum balance on the top face when the
normals are vertical. Check `min_abs_normal_z` and the footprint first.
A negative height after leaving the test area cannot measure penetration.
After the center crosses below the surface, inspect the trace for loss of
support. A time average over a tumble or escape has no static interpretation.

The alert triggers at 10 mm of overlap (a quarter of the box's side), on
center crossing, or if the circumscribed sphere leaves the table footprint.
All alerts are preserved after rebound. `--guided` uses a vertical slider,
which also changes the solver's translational inverse weight. `--mujoco-contacts`
selects MuJoCo Warp collision detection. Keep these results separate from
free motion with Newton collision detection. The probes and their explicit
`--ke`, `--kd`, `--iterations` and `--ls-iterations` flags do not change task defaults.

For equal active normal loads at rest, beyond the impedance width in the
positive `solref` format, the predicted depth per row is
`force * invweight * (1 - dmax) * (timeconst * dampratio)**2`.
This follows from the normal regularizer and reference acceleration in
MuJoCo Warp 3.17 (`_src/constraint.py`). The static test uses the compiled
inverse weight, contact count, `solref` and `solimp`. The derivation does
not apply to moving, wedged or friction-limited contacts. See the
[MuJoCo solver parameters](https://mujoco.readthedocs.io/en/stable/modeling.html#solver-parameters).

## Task replay provenance

The standard task replay workers use a separate `NewtonSimConfig` per environment.
Each worker checks the compiled integrator after the first reset. Stack
command generation uses `discrete`. Frozen command scoring creates one
environment per integrator, with the same scene and absolute commands.
`benchmarks.scenes.physical_replay` includes the environment readback under
`runs.<integrator>.<label>.runtime`. The numerical `compiled_integrator` field
remains available for readers of earlier results.

In the report JSON, `measurements["Layer 3: task replays"]` gives the input
fingerprint, seed order, per-run outcomes and MS4 runtime groups by task,
clock and side. Separate groups preserve the actual number of worlds in
each worker. The copies run carries a world-to-seed index vector. MS3 and
historical worker archives have no MS4 runtime groups. A `ParityEnv` with
`env_id=null` is a replay scene. Only registered IDs are available through
`mani_skill.envs.make`.


## Comparing Newton solvers

`benchmarks.solver_probe` constructs the same free cube and table or
sliding jaws directly in Newton. Each condition gets a new model. The
runner checks model, initial state, commands and first collision fingerprints
before accepting a pair. For independent reruns use fresh output directories.

```sh
python -m benchmarks.solver_probe --device cpu --out /tmp/paired-240
python -m benchmarks.solver_probe --device cpu --hz 480 --cases corner pinch \
    --masses 0.064 0.35 --pull 0 12 --out /tmp/paired-480
python -m benchmarks.solver_probe --device cpu --cases pinch --matched-mu 1.15 \
    --out /tmp/equal-materials
```

The initial impact uses a downward velocity. The loaded cases add a
vertical force at the COM, with the cube resting on a face or balanced on
a corner. The latter can tip. The pinch rig fixes the wrist and commands
two opposing slider drives. It ramps off gravity support, then adds a pull.
The 5 mm slip and 40 mm drop thresholds refer to vertical displacement from
the start of this rig. The separate 10 mm screen uses cube/table overlap.
Use the raw NPZ files to compare forces and geometry before and after the
first divergence. Equal initial candidates do not imply equal contact
responses after motion starts. Newton Steel and MuJoCo Warp use different
drives, material mixing, limits and free-body damping.

Use the [StackCube onset probe](../docs/ms4-validation/stackcube-onset.md)
to compare one physics tick from identical Panda states, targets and collision
witnesses. This probe forks the solve at a fixed event in the original fixture.

```sh
python -m benchmarks.stackcube_onset --seeds 1 10 --out onset.json
```

The [carry diagnostic](../docs/ms4-validation/stackcube-onset.md#two-ways-to-lose-support-before-opening)
replays the original batch on CPU, with no solver overrides. It records the
first lift, largest vertical force residual, lateral velocity change, last
bilateral load and height before opening. Omit `--seeds` for all 50 worlds.

```sh
python -m benchmarks.stackcube_carry --seeds 1 3 10 --out carry.json
python -m benchmarks.stackcube_carry --integrator discrete --out discrete.json
```

For task commands, `python -m benchmarks.scenes.physical_replay` accepts
`--include-steel`. Its additional `runs.steel` entries use
`integrator_name="symplectic_euler"` and `compiled_integrator=null` since
there is no MuJoCo enum. Pass `--include-steel --steel-rows 512` for
recordings that exceed 256 articulated rows. When calling `tasks.run_ms4`
directly, use a `SteelSimConfig` matching the recording clock and adequate
row budgets. Runtime metadata covers the whole replay group.
The MuJoCo finger presets and stiff table overrides are unavailable on this path.

Use `--ordered-contacts` on CUDA to request ordered collision generation
for all solvers. The probe hashes both the raw candidate order and the
multiset of complete witness rows, including duplicate contacts. A change
in order still rejects the pair. The rejected NPZ preserves the initial
contact arrays for inspection. This option leaves solver ordering unchanged.

For MuJoCo Warp, `--mj-solver-tolerance` and `--mj-line-search-iterations`
apply to the selected MuJoCo integrators. The probe refuses a silent
tolerance clamp. It logs the actual termination settings, solver flags and
iteration counts, and checks capacity on every tick. Compare the vertical
force on the cube with `constraint_z_n` from the free joint. The
`vertical_residual_n` trace subtracts the force inferred from momentum
and known external loads. `solver_residual_n` measures constraint plus
smooth force minus mass times acceleration. These are fixture-specific
checks. A solver can end an iteration without setting a limit flag even
when the residual matters for a small body.

For a frozen PickCube input, add `--solver steel` to
`python -m benchmarks.replay_commands` and omit `--integrator`. Set
`--steel-rows 512` for the high-load replay and inspect the reported
articulated row watermark. Optional
`--deterministic-solve` requests both contact sorting and row ordering.
`--steel-angular-damping 0` and `--disable-steel-velocity-limits` are
separate ablations. On Steel, `rows` counts contacts carrying positive
normal force. `normal_impulse` is the projected last-tick force times the
timestep. In `direct` mode, `solver_dist` is the minimum separation of
loaded collision witnesses transformed with the input body poses and
margins. Missing pairs have infinite separation. At public control boundaries
the pre-tick witnesses are unavailable, so the Steel field is NaN.
Use `gap` for the post-step geometric box/table measurement in all modes.

### Same-card performance

Run each setting as a separate process. Pick an idle GPU and use the same
physical device for every comparison. With 50 warm-up steps and five
groups of 200 synchronized control steps, the CLI uses the same fixed
motions as the T1–T3 suite. It checks capacity after warm-up and every
group, outside the timing windows.

```sh
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.solver_throughput --gpu 0 \
    --scene T3 --num-envs 1024 --solver mj_warp --integrator discrete \
    --out /tmp/t3-discrete.json
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.solver_throughput --gpu 0 \
    --scene T3 --num-envs 1024 --solver steel --steel-rows 512 \
    --out /tmp/t3-steel.json
```

`--collide-every-substep` changes collision timing. `--eager` disables
graph replay. Compare `commands_sha256` before interpreting timing.
`simulated_seconds_per_s` sums the simulated duration over all worlds.
Memory and contact counts are samples at group boundaries, which can miss
transient peaks. Check the complete runtime record and solver warnings.

With `--solver mj_warp`, the optional `--iteration-warnings summary`
replaces per-hit iteration messages with a final count from the device
monitor. The report includes the affected world-steps and first hit for
each limit under `runtime.simulation.iteration_flags_since_compile`.
Workspace overflow still raises. Compare timings under the same warning
setting because device printing adds overhead in contact-heavy workloads.
