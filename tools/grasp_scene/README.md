# Panda pre-grasp scene comparison

The three runs load the same collision scene from `scene.json` and hold the open
Panda still while the cube settles. The scene is a standalone headless fixture
for comparing MS3 PhysX CPU with MS4 Newton MJWarp CPU. Both Newton runs use
the same Panda. The candidate run sets the two finger joint armatures to 0.1
for that instance.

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
"$MS4_PYTHON" ms4.py --output "$results/ms4.json"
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
