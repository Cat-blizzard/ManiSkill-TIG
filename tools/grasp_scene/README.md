# Panda pre-grasp scene comparison

The three runs load the same collision scene from `scene.json` and hold the open
Panda still while the cube settles. The scene is a standalone headless fixture
for comparing MS3 PhysX CPU with MS4 Newton MJWarp CPU. Both Newton runs use
the same Panda. The benchmark compares the original M1 finger armature of 0
with 0.1, the Newton Panda default selected in the loaded-grasp comparison.

The static tabletop spans 0.72 × 0.60 m with its top at world z = 0. The
40 mm cube has density 1000 kg/m³, giving a mass of 64 g. Its bottom starts
2 mm above the table. The Panda root is at (−0.615, 0, 0) m. The nine joint
positions give a downward-facing TCP at (0, 0, 0.10) m, with both fingers
open to their 0.04 m joint limits. The expected resting cube centre is about
80 mm along the TCP's positive z-axis. Each run takes 60 control steps at
60 Hz with 240 Hz physics. Distances use metres and poses use
`[x, y, z, qx, qy, qz, qw]`.

## Reproduce

Run from this directory. Use the MS3 3.0.1 reference environment for PhysX
and the MS4 `m1/finish` environment with the Newton 1.8 dependencies for MJWarp.
Each Python interpreter should import its own installed ManiSkill package.

```sh
results=../../benchmark_results/grasp-scene
mkdir -p "$results"
"$MS3_PYTHON" ms3.py --output "$results/ms3.json"
"$MS4_PYTHON" ms4.py --finger-armature 0 --output "$results/ms4.json"
"$MS4_PYTHON" ms4.py --finger-armature 0.1 --output "$results/ms4-armature.json"
"$MS4_PYTHON" check.py "$results"
```

Each JSON result contains the loaded cube mass, collision geometry and materials,
robot base and joint armatures, and initial and settled poses. The checker compares
all four collision boxes on each finger in link-local coordinates. It also checks
that the cube rests within 0.5 mm per axis of its target, with final speed below
1 mm/s, and compares the full settled cube pose in the TCP frame with the PhysX
reference (0.5 mm per axis and 0.01 rad). These tolerances apply to this
pre-grasp fixture.

The two engines use their native contact models. PhysX applies separate static
and dynamic friction and supports Panda's 0.1 m friction patch radius setting.
The MS4 Newton adapter maps static friction to a single coefficient and ignores
the patch-radius settings. Equal shape coefficients therefore establish common
material inputs. Loaded grasp dynamics require their own measurement.

## Verified on the M1 finish revision

The following measurements were taken on CPU with MS3 3.0.1 and MS4 at
`3d00ca1`. The TCP remained 100 mm above the tabletop in all three runs.

| Backend | Finger armature | Settled cube centre above tabletop | Cube centre along TCP z |
| --- | ---: | ---: | ---: |
| MS3 PhysX | 0 | 20.000 mm | 80.000 mm |
| MS4 Newton | 0 | 19.892 mm | 80.108 mm |
| MS4 Newton | 0.1 | 19.892 mm | 80.108 mm |

## Replay the paired grasps

Generate both plans once from the MS3 Panda's forward kinematics and reuse the
same NPZ files for all three runs. Each plan stores 627 commands at 60 Hz.
Each command contains seven absolute arm joint targets in radians and the
primary finger target in metres. At command index `i`, the input is applied at
`i/60` seconds and the resulting state is sampled at `(i+1)/60` seconds.
State zero follows the common one-second settling period.

```sh
replay_dir="$results/replay"
"$MS3_PYTHON" plan_grasp.py --output-dir "$replay_dir"
for mode in steady moving; do
    plan="$replay_dir/$mode.npz"
    "$MS3_PYTHON" replay_ms3.py --plan "$plan" --output "$replay_dir/ms3-$mode.npz"
    "$MS4_PYTHON" replay_ms4.py --plan "$plan" --finger-armature 0 --output "$replay_dir/ms4-$mode.npz"
    "$MS4_PYTHON" replay_ms4.py --plan "$plan" --finger-armature 0.1 --output "$replay_dir/ms4a-$mode.npz"
done
"$MS3_PYTHON" replay_ms3.py --plan "$replay_dir/steady.npz" --output "$replay_dir/ms3-steady-repeat.npz"
"$MS4_PYTHON" compare_replays.py "$replay_dir" --fixture "$results/ms3.json"
```

The steady grasp pauses for one second above the cube at grasp height.
The moving grasp commands 24 mm of horizontal TCP travel during the same
0.45-second finger closure. Both then lift, hold, transfer, lower, release
and retreat. Every trace records the plan hash, drive-target readbacks, arm
and finger positions, cube pose, TCP pose and both finger link poses.

`summary.json` reports the sampled maximum pad–cube overlap using the two
oriented collision boxes, the largest horizontal cube displacement during
closure and the maximum change of cube position in the TCP frame during
hold and transfer. The pre-contact comparison uses the last common sample
before any finger box comes within a projected 2 mm of the cube or PhysX
reports a finger–cube force above 0.01 N. The cube counts as carried
when its centre stays at least 50 mm above its initial height throughout hold
and transfer. Release requires a separated gripper and a final cube centre
within 2 mm of its settled height.

On the M1 finish CPU runs, all six combinations carried and released the cube.
Peak pad–cube overlap during closure was 0.36 / 13.70 / 4.30 mm for the steady
grasp and 0.36 / 13.49 / 3.98 mm for the moving grasp, in PhysX / Newton /
Newton with finger armature 0.1 order. Newton's relative drift during hold and
transfer was about 1.19 mm for steady and 1.40 mm for moving with either
armature. All four Newton runs produced line-search iteration-limit warnings
at the existing solver settings. These measurements cover one centred cube
pose, two control sequences and one CPU environment per run.

The [loaded-grasp comparison](loaded-grasp.md) extends these trajectories to
different masses and initial poses to evaluate the Panda finger default.
