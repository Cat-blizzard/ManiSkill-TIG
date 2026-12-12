# Why a closing Panda gripper can lose a StackCube load

On the archived StackCube approach driven by MuJoCo Warp `implicitfast`,
**all 100 finger–cube pairs had active constraints and zero net pair force**
at one specific closing event. With the same inputs the `discrete` probe
produced a median of 10.56 N per finger. Switching the approach to `discrete`
changed both outcomes. The approach state and the integration scheme both
matter.

These are Linux measurements with Newton 1.8.0, MuJoCo and MuJoCo Warp
3.17.0 and Warp 1.19.0. StackCube here is a recorded benchmark scene.
Only [the replay](../../benchmarks/scenes/physical_replay.py) supplies this
task. For the registered PickCube task see the [integration guide](integration.md).

## Reproduce the paired tick

Run from the repository root in the Newton environment. Each output path
must be new. Use `--seeds 1 10` for a short check. Omitting the option
uses the original 50-world batch. Changing the roster can change the result.

```bash
work=$(mktemp -d)
for driver in implicitfast discrete
do
  python -m benchmarks.stackcube_onset --device cpu --approach "$driver" \
    --out "$work/cpu-$driver.json"
  python -m benchmarks.stackcube_onset --device cuda:0 --approach "$driver" \
    --out "$work/gpu-$driver.json"
done
```

The [probe](../../benchmarks/stackcube_onset.py) uses the archive with SHA-256
`9f7d41edc5cf951e4884dae9687ceea1b5f029af7eb5c1996dcf529c290a563d`.
It was introduced and measured at `e1d83c83`. No change to a task,
solver default, controller, reward or benchmark tolerance is required.

1. Replay the original `pd_joint_pos` commands at 240 Hz physics and
   60 Hz control. Find the first normalized gripper command of −1 in each
   world. Both finger drive targets are −0.010 m. Allow four complete
   control intervals to pass, or 16 physics ticks.
2. At the start of the fifth such interval, generate Newton contacts once.
   For each of the 33 distinct boundaries, give two independent solvers
   the same full batch of positions, velocities, targets and contacts.
   Zero `qacc_warmstart` for both probes. The live approach continues from
   its own state and history.
3. Check that the inputs survive each probe. Compare the converted contacts
   as whole rows including world, geometry IDs, signed distance, point,
   frame, margin, dimension, friction and solver parameters. Sorting rows
   preserves duplicates. The multisets matched at every boundary. On CPU
   the original order also matched at 33/33 boundaries per approach. On the
   tested RTX 5090 it matched at 0/33. CPU gives the stronger control.
4. Read `samples` in seed order. Count geometric witnesses, constraints
   with a valid address, and the norm of the **net force on each finger**
   from cube A, in world axes and newtons. A negative distance, an active
   constraint and a nonzero force are three separate observations.

For example, this reads the complete CPU result for one approach.

```bash
python - "$work/cpu-implicitfast.json" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

report = json.loads(Path(sys.argv[1]).read_text())
for engine in report["forks"]:
    def field(key):
        return np.asarray([s[engine + "/" + key] for s in report["samples"]])

    force = np.linalg.norm(field("force_on_finger_world_N"), axis=-1)
    print(engine, "active", (field("active_count") > 0).sum(),
          "zero force", (force == 0).sum(), "median N", np.median(force))
PY
```

## Same input, different response

Each cell below describes 50 worlds and 100 fingers. All fingers had active
constraints with penetrating witnesses. The velocity columns are CPU
medians in m/s. Negative velocity closes the Panda fingers. The
[per-device table](stackcube-onset.csv) includes the input order check,
depths, flags and velocity diagnostics.

| Approach | One-tick probe | Zero forces CPU / GPU | Median N CPU / GPU | Before | After |
| --- | --- | ---: | ---: | ---: | ---: |
| implicitfast | implicitfast | 100 / 100 | 0 / 0 | −0.2644 | −0.2534 |
| implicitfast | discrete | 0 / 0 | 10.5566 / 10.5566 | −0.2644 | −0.1474 |
| discrete | implicitfast | 0 / 0 | 17.4490 / 17.4490 | −0.1007 | −0.0993 |
| discrete | discrete | 0 / 0 | 21.7565 / 21.7565 | −0.1007 | −0.0571 |

With the first approach, the median maximum penetration per finger was
4.66 mm. Thirteen CPU worlds and twelve GPU worlds hit the line-search
limit with the `implicitfast` probe. Every remaining finger (74 CPU, 76
GPU) still had zero net pair force. No outer iteration limit or capacity
overflow occurred in this one-tick comparison.

In a separate CPU control, the 50 closing states were assembled into one
batch with common relative time. Increasing outer iterations from 30 to 100
left the 13 line-search flags unchanged. Increasing line-search iterations
from 10 to 60 cleared all 13. All 100 forces stayed zero and the largest
change in final finger velocity was 4.18 × 10⁻⁷ m/s or less. Removing these
warnings alone does not restore the missing support.

### Which acceleration predicts motion?

For the first approach, `v + dt * qacc_smooth` had a CPU median of
+0.0531 m/s with `implicitfast` and −0.2436 m/s with `discrete`.
This is a diagnostic estimate before constraints. Both probes actually
ended with all fingers still moving inward. Using the solver's constrained
`qacc` instead, the median of `(v_next - v) / (dt * qacc)` was 0.03465
and 1.00000 respectively.

In the installed MuJoCo Warp 3.17.0, `mujoco_warp/_src/forward.py` applies
a velocity-derivative correction in `implicit` after the constraint solve.
The `discrete` path accounts for its effective dynamics during the solve.
Consequently a reader cannot use the reported `qacc` alone as the velocity
increment for a strongly damped joint under `implicitfast`.

A separate one-tick CPU check used the [two-jaw fixture](../../benchmarks/solver_probe.py).
Each 15 g slider was 0.5 mm into a gravity-compensated 64 g cube and moving
inward at 0.30 m/s. Its 1,000 N/m spring at a +30 mm target offset and
100 N·s/m damping produced zero net actuator force. For the left jaw,
`implicitfast` gave 0.4873 N of contact and an inward speed of 0.2953 m/s.
Setting both offset and damping to zero kept the actuator force, contact
and reported acceleration (−32.49 m/s²) fixed. The final speed changed to
0.1646 m/s. The ratio of velocity changes agrees with the scalar factor
`m / (m + dt * damping)` of 0.03475. The original damped `discrete` probe
gave 8.6929 N and 0.2077 m/s. The scalar calculation applies to the isolated
slider. Panda has coupled dynamics.

## How often does the load reach the release point?

Use the final physics tick **before** the first explicit opening command.
Call the load low when the cube centre is at or below 30 mm. Count a lift
when the grasp test passes and the centre reaches at least 40 mm. Count a
cycle if, after first bilateral contact and by the last detected grasp,
both joint coordinates dip below 5 mm and later both exceed 15 mm. Joint
coordinates are in the robot's convention. They do not measure physical
pad separation.

| CPU run, 50 recordings each | Lifted | Grasp at release boundary | Low | At least one cycle |
| --- | ---: | ---: | ---: | ---: |
| implicitfast, 60 Hz collision updates | 49 | 25 | 24 | 47 |
| implicitfast, 240 Hz collision updates | 45 | 29 | 17 | 47 |
| discrete, 60 Hz collision updates | 50 | 50 | 0 | 0 |
| discrete, 240 Hz collision updates | 50 | 50 | 0 | 0 |

The integrated CPU run at `5c12f2e4` reproduced all original arrays of the
60 Hz traces, including forces, drive targets, velocities and success flags.
Experimental Steel with 512 articulation rows also lifted 50, retained 50
grasps, had zero low loads and showed zero cycles in this replay. Steel
has its own drive, integration and material rules.

At 60 Hz with `implicitfast`, 23 of 24 low loads had previously been
lifted. Seed 10 never met the lift criterion. Cycling occurred in 22 of
the 24 low traces and 25 of the 26 others, so it cannot by itself identify
a drop. Refreshing contacts every tick removed 14 low cases, introduced
7 and left 10 unchanged. The original [release and settling
results](README.md#stackcube-at-24060-hz) score later events separately.

## Two ways to lose support before opening

The [carry diagnostic](../../benchmarks/stackcube_carry.py) at `b3a6b5a6`
replays the archived plans on CPU. It samples every completed physics tick
without adding collision updates. It stops scoring each world immediately
before its first explicit release. It uses the actual mass on the compiled
body. For independent calculations below we used its nominal 0.064 kg.

```bash
work=$(mktemp -d)
python -m benchmarks.stackcube_carry --out "$work/stock.json"
python -m benchmarks.stackcube_carry --integrator discrete --out "$work/discrete.json"
python -m benchmarks.stackcube_carry --refresh --out "$work/every-tick.json"
```

For a shorter run add `--seeds 1 3 10`. The [50-world table](stackcube-carry.csv)
reports observed events on the full `implicitfast` batch. Tick 1 means the
first completed substep. Blank cells indicate an absent event. Use
`before_open`, `last_grasp` and `last_bilateral` separately. The
[archived grasp test](../../benchmarks/ms3/task_success.py) requires
at least 0.5 N per finger and a force direction within 85° of each
finger's opening direction. Bilateral load checks just the two force norms.

### A large lateral velocity change

After lift and through the last closed command, select the first tick
with a horizontal velocity change greater than 1 m/s. Exclude ticks
where the norm of the combined table and cube B force reaches 10⁻⁵ N
on either side of the tick. This exploratory threshold helps locate
frames. It has no role in the task score.

- At 60 Hz collision refresh, 20 of 49 lifted trajectories had such an
  event. Thirteen of them were low at the release boundary and seven
  were not. Thresholds of 0.5 and 2 m/s identified 22 and 18 trajectories
  respectively. The 50 `discrete` and 50 Steel trajectories each had zero
  events at 1 m/s.
- In all 20 first events the preceding tick met the full grasp condition.
  Exactly one finger now carried force. The unloaded side still had
  geometric witnesses, with no active constraint. The other finger had
  active contact. No iteration-limit flags were set. The median lateral
  force from the two fingers on the cube was 43.66 N. The largest norm
  of the lateral force discrepancy against `mass * Δv / dt` was 0.128 N
  or less.
- For example, seed 1 had balanced force norms of about 35.7 N on each
  finger at tick 760. At 761 the norms were 0 and 43.98 N while both
  targets remained −10 mm. The horizontal velocity changed by 2.86 m/s
  in one tick. An angled or asymmetric contact can eject a load rapidly
  even while the closing command is unchanged.

The [matched one-tick experiments](stackcube-jumps.csv) hold each selected
state and command fixed. The original solver replay matched both finger
forces and the recorded velocity. For a given contact input the converted
rows matched in order across probes. `cold` clears acceleration history
for both integrators. `refresh` regenerates candidates for that tick only.
The CSV numbers the left finger 0 and right finger 1.

| Trial at the same 20 events | Median horizontal Δv (m/s) | Above 1 m/s |
| --- | ---: | ---: |
| Original history and collision inputs | 2.842 | 20 |
| Cold implicitfast | 2.842 | 20 |
| Cold discrete | 0.285 | 0 |
| Fresh candidates, original solver and history | 2.842 | 19 |

When the **entire approach** refreshed contacts every tick, 11 of 45
lifted worlds had an event. Eight of these were low before opening. The
same one-sided pattern appeared in all 11. Switching the cold response
from `implicitfast` to `discrete` changed median horizontal Δv from 2.792
to 0.286 m/s. In this group, regenerating contacts once more left all
11 events above 1 m/s. The one-tick comparisons isolate response at the
observed state. They do not establish that changing one tick saves the
rest of a trajectory.

### The remaining low trajectories

Of the 23 lifted loads that were low at 60 Hz, ten had no such large
lateral change. In eight (3, 17, 35, 37, 40, 41, 45, 48), forces on
both fingers remained above the magnitude criterion for another 18–29
consecutive ticks **after** the final grasp. The direction condition
failed first. At the last bilateral tick both force angles exceeded
120° and the fingers exerted a net downward force on the cube in each
of these eight. In seven of them even the integrated finger impulse
over that interval was downward. In seed 17 the integrated vertical
impulse from the fingers was positive. In seeds 26 and 29 the cube
was already descending at about 1.49 and 0.29 m/s at the last grasp.
Do not infer a single loss mechanism from the grasp flag alone.

## Where the vertical force discrepancy occurs

At `5c12f2e4` a CPU trace sampled **each physics tick**, including the
three ticks that reuse the control interval's collision candidates. From
the first grasped lift to the last detected grasp before opening, keep ticks
where the norm of the combined table and cube B force on cube A is below
10⁻⁵ N. This selects different time windows per trajectory. Seed 10
contributes no `implicitfast` samples. The table counts world-ticks,
which are correlated within a trajectory.

The 64 g cube has its centre of mass at the body origin. Let `F` be the
world-space vertical force on cube A computed from the table and cube B
pairs **minus** both forces on the fingers from A. Take the post-tick
velocity and forces from the same tick. The signed residual in newtons is

```text
R = 0.064 * (240 * (vz_after - vz_before) + 9.81) - F
```

| Integrator | Ticks | Median abs. R (N) | 99th percentile (N) | Maximum (N) | Above 0.1 N | Of those without flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| implicitfast | 15,715 | 0.0000552 | 0.4892 | 1.4896 | 1,063 | 1,057 |
| discrete | 24,249 | 0.0000341 | 0.000752 | 3.3770 | 5 | 1 |

On the free body's vertical translation DOF, `F` agreed with
`qfrc_constraint` to within 0.000050 N for both integrators. Replacing
the velocity difference by `qacc` changed the mass-scaled result by less
than 0.000005 N. The smooth force differed from gravity by less than
0.000001 N. The large discrepancy is already present in
`mass * qacc - qfrc_constraint - qfrc_smooth`. Reading contact pairs at the
wrong time or reversing a force cannot explain these measurements.

### Isolate the stopping rule

Choose each contributing world's largest absolute R once. Keep its actual
pre-solve state, drive inputs, acceleration history and collision data.
Do not regenerate contacts on an intermediate tick. On the full batch,
a separate solver with the original settings reproduced the recorded
vertical velocity, acceleration, forces, iteration count and flags exactly.
Only the trial solver's stopping conditions change. The converted contact
rows matched in order and the live trajectory was unchanged.

The [99 selected ticks](stackcube-balance.csv) report both the signed
pair residual and `mass * Δvz / dt - qfrc_constraint - qfrc_smooth` for
each trial. Basic measurements use 30 outer iterations, 10 line-search
iterations, solver tolerance 10⁻⁶ and line-search tolerance 0.01. Flags
512 and 1024 mean an outer or a line-search iteration limit respectively.
The following medians and maxima use the absolute trial residual in newtons.
These deliberately selected peaks describe sensitivity at the same tick.
They are unsuitable for estimating how often a typical frame fails.

| Probe | implicitfast median / max | discrete median / max | Worlds with a limit flag, implicitfast / discrete |
| --- | ---: | ---: | ---: |
| `stock` | 0.71137 / 1.48956 | 0.001017 / 3.37703 | 2 / 3 |
| `outer90` | 0.71137 / 1.48956 | 0.001017 / 3.37703 | 2 / 3 |
| `search60` | 0.70750 / 1.48956 | 0.001017 / 3.37580 | 0 / 0 |
| `tol8` | 0.000042 / 0.03255 | 0.000967 / 0.00407 | 5 / 3 |
| `tight90` | 0.000042 / 0.03255 | 0.000929 / 0.00519 | 0 / 0 |

`outer90` and `search60` change one limit. `tol7`, `tol8` and `tol9`
change only the solver tolerance to 10⁻⁷, 10⁻⁸ and 10⁻⁹ respectively.
`tight90` combines 90 outer iterations, 60 line-search iterations and
10⁻⁸. The lower tolerances are **diagnostic interventions on disposable
Warp models after import**. MuJoCo Warp 3.17.0 clamps these requests during
the ordinary import path. MS4 verifies the actual arrays and rejects a
mismatch. These probes do not propose a user setting or a new default.

The stopping rule affects the vertical force balance at the measured peaks.
It does not explain every gripping outcome. Of the 49 lifted
`implicitfast` trajectories, 21/23 low and 25/26 other trajectories
crossed 0.1 N. At the earlier closing event, even a separate 10⁻⁸ probe
still gave 100 zero forces on the `implicitfast` approach and no zeros
with `discrete`. The `implicitfast` line-search flags rose from 13 to 26.

For a separate whole-trajectory check, changing just that experimental
tolerance through the entire `implicitfast` run reduced ticks over 0.1 N
from 1,063/15,715 to 23/15,641. The worst residual increased to 2.38 N.
Low cases fell from 24 to 23, with 19 unchanged, five recovered and four
new. The cycle count stayed at 47. Under `discrete` one of 24,249 ticks
exceeded 0.1 N and no load was low. This control uses the same initial
states, commands and targets. As soon as the trajectories deviate, the
later collision inputs may differ too.

## Reconstructing a carry and restoring a snapshot

The [continuation table](stackcube-continuation.csv) reports a different
control. Import the body and joint states, velocities and drive targets
from each world at 16 or 60 ticks after closure. Align the worlds by that
relative time, with unchanged remaining commands. Sample at 60 Hz through
the last closed command. A cold run clears the acceleration history. A warm
run imports `qacc_warmstart` from the same solver. The import bypasses
the full snapshot API.

| Approach → continuation, cold | Low after 16-tick cut | Low after 60-tick cut |
| --- | ---: | ---: |
| implicitfast → implicitfast | 26 | 22 |
| implicitfast → discrete | 0 | 0 |
| discrete → implicitfast | 0 | 0 |
| discrete → discrete | 0 | 0 |

The `implicitfast` approach alone did not force a drop. The
`implicitfast` continuation alone did not force one either. With its own
history restored at tick 16, the low set matched the original 24 world
IDs and the first control matched exactly. Twelve trajectories subsequently
exceeded 1 mm of positional error along at least one axis. The largest
error reached 68.58 mm. At tick 60 there were 23 low cases, with one new
and two recovered. Twelve exceeded 1 mm and the maximum reached 195.48 mm.
Warm `discrete` continuations stayed below 0.05 mm. Blank errors in the
table indicate a solver switch.

For a separate control at `14a5eb7c`, capture the **whole** simulation at
control 148, keep the original 50-world roster and common time, run to 360,
restore on the same CPU model and replay. For both MuJoCo Warp integrators
all 213 sampled boundaries matched both the first pass and the reference
exactly for joint positions, targets, pair forces, cube A pose and linear
and angular velocities. This verifies that particular same-model replay.
A regrouped state import, a GPU replay and a portable checkpoint each need
their own evidence.
