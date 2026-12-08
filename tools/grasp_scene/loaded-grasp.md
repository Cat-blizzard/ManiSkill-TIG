# Loaded Panda finger-armature decision

Evaluate armatures 0 and 0.1 on the same Newton model, with MS3 PhysX as a
reference. Use the existing 240 Hz physics, 60 Hz control, contact cadence,
friction, PD gains, geometry and solver settings. Replay the original, hashed
steady and moving plans without replanning for each object.

The positive cases cross 32, 64 and 128 g with five initial cube poses:
centred, ±6 mm along the finger closing axis, centred at 30° yaw, and
+6 mm at 30° yaw. The negative control is a 64 g cube placed 100 mm away
along the closing axis. Store mass and spawn pose from the running engine.

## Decision rule

Promote the candidate only if it consistently reduces finger-pad overlap
across pose and load, and preserves pickup, transport and release on cases
the baseline handles. A newly dropped object or a false pickup on the miss
control is a regression. Examine exceptions individually, including each
backend's approach pose and the PhysX reference.

Report peak three-dimensional pad overlap during closure and during hold,
horizontal cube displacement during closure, cube-to-TCP drift in translation
and rotation during carrying, and the final position after release. Flag
paired increases larger than 1 mm in closing displacement, carrying drift or
landing error for review. The 1 mm value is an engineering review threshold
for this 40 mm cube. Report counts for the tested deterministic cases.

## Reproduce

Run from the fixture directory using the existing validated scene and frozen
plans. Each backend writes a separate trace per case and plan. The comparison
checks the plan, control readbacks, actual solver armatures, cube mass and
spawn pose before evaluating contact geometry.

```sh
results=../../benchmark_results/grasp-scene
"$MS3_PYTHON" grasp_cases.py ms3 --plans "$results/replay" --output "$results/loaded"
"$MS4_PYTHON" grasp_cases.py ms4 --plans "$results/replay" --output "$results/loaded"
"$MS4_PYTHON" grasp_cases.py ms4a --plans "$results/replay" --output "$results/loaded"
"$MS4_PYTHON" compare_cases.py "$results/loaded" --plans "$results/replay" --fixture "$results/ms3.json"
```

Use `measurements.csv` to inspect each case and `decision.json` to inspect
paired changes and cases flagged for review.

## Decision

Use `armature=0.1` for the two Panda finger joints on Newton. Keep an explicit
zero override in the benchmark to reproduce the M1 baseline. The following
numbers are medians over the 30 positive CPU cases unless expressed as counts.

| Metric | MS3 PhysX | Newton, 0 | Newton, 0.1 |
| --- | ---: | ---: | ---: |
| Carried and released | 30/30 | 27/30 | 30/30 |
| Peak pad overlap during closure | 0.42 mm | 13.70 mm | 4.91 mm |
| Peak pad overlap during hold | 0.42 mm | 6.75 mm | 3.36 mm |
| Peak relative translation during carry | <0.001 mm | 1.40 mm | 1.40 mm |
| False lifts on intentional misses | 0/2 | 0/2 | 0/2 |

All 30 pairs showed smaller closure overlap. The old baseline lost three
objects during moving closure and subsequent transport: a 128 g cube at each
of the ±6 mm offsets, and a 64 g cube at +6 mm. The candidate carried and
released each one. Independent CPU replays reproduced the three losses:
the 128 g objects dropped back onto the table, and the 64 g object left
the tabletop. The 64 g, −6 mm moving case triggered the 1 mm review
threshold: maximum horizontal cube displacement during closure increased
from 15.20 to 16.46 mm (PhysX 15.55 mm). Both runs carried and released it.
The candidate's worst closure overlap remained 8.84 mm.

Two loaded GPU spot checks confirmed lower closure overlap: 13.70 to 4.30 mm
for the centred 64 g steady grasp and 12.35 to 4.49 mm for the 128 g,
30°/+6 mm moving grasp. Both configurations carried and released the cube in
both tests. GPU fixed-target tracking in 1 and 1024 worlds remained below
the existing 1e−3 tolerance. Both Newton configurations produced line-search
iteration-limit warnings. The tests cover this gripper, 40 mm rigid cubes
and the current 240 Hz physics / 60 Hz position controller.

The normal Panda construction path sets the inertia on the two joint records
before Newton compiles the model. On CPU its unoverridden loaded trajectories
matched the experimental explicit 0.1 setting at every recorded frame in the
two spot checks. On GPU the largest cube position difference between those
implementations was 0.203 mm. Both retained the measured grasp outcomes.
