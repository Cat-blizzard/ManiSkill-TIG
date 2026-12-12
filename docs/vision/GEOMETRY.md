<!-- Report controlled rays, live poses and independently derived projection errors. -->

# Phase 2 camera acceptance

The [raw measurements](phase2-geometry.json) use the joint CPU or single-GPU
Linux source archive, core `75836858`. Each backend is compared against geometry
and independently derived projection equations. No renderer is the oracle
for another. Use `python -m benchmarks.vision.calibration --out NEW.json`.
Select `--renderer osmesa` with the Mesa environment or `--device cuda:0`
under the shared device lock. The command also runs both PickCube solvers.

## Controlled first surfaces

The fixture projects five overlapping triangle panels onto a 127 × 94 sensor
with unequal focal lengths (105.25, 99.5), off-axis centre (60.25, 48.375) and
closed depth interval [0.25, 1.8] m. Pixel (0, 0) is the top-left pixel centre.
It computes coverage from specified continuous rectangle edges and visibility
from the smallest positive z. Edges avoid exact rasterization ties. Three poses
include metre-scale world shifts, a quarter turn and a tilted camera on a
translated mount. World geometry and camera parents are transformed separately.

Every implementation matched all 35,814 label samples. Per world the 8,208
valid rays include 6,024 with Euclidean range beyond the far plane, up to
0.395 m longer than axial depth. The 3,730 invalid pixels include 1,342 misses,
1,330 hits beyond the far plane and 1,058 occluders just inside the blind zone.
All requested channels were zero on invalid pixels. A separate centre-ray probe
exercises both exact clipping limits and offsets of ±1 mm.

| Backend | Max z µm | Max world XYZ µm | Max camera XYZ µm | Max reprojection px | Max z variation between offsets µm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Newton CPU | 1.045 | 1.198 | 1.191 | 0.000096 | 1.073 |
| Newton CUDA | 0.926 | 1.162 | 1.103 | 0.000094 | 1.073 |
| OSMesa CPU | 0.258 | 0.532 | 0.298 | 0.000072 | 0.239 |

## Live PickCube

Use seed 42 in three worlds, 320 × 240 front and wrist views after reset
and after three commanded control intervals. From public cube and hand poses,
form a world ray per interior pixel and intersect the oriented cube slabs.
Exclude one pixel at the observed silhouette. The panel fixture separately
checks coverage. Transform the returned world point to the expected optical
frame and apply focal lengths and principal point directly. Independently lift
the reported forward depth with `CameraFrame.camera_points_numpy()`. It requires
a depth channel and explicitly transfers it on CUDA. The native pointcloud
channel stays in world coordinates. CV uses right, down, forward. GL uses
right, up, backward. Validate both the matrix convention and the live mount.

| Implementation | Solver | Interior pixels | z µm | World µm | Camera µm | Reprojection px |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Newton CPU | MJ Warp | 14,415 | 0.315 | 0.439 | 0.341 | 0.000103 |
| Newton CPU | Steel | 14,462 | 0.568 | 0.715 | 0.578 | 0.000120 |
| Newton CUDA | MJ Warp | 14,415 | 1.541 | 1.818 | 1.605 | 0.000164 |
| Newton CUDA | Steel | 14,462 | 1.541 | 1.818 | 1.605 | 0.000126 |
| OSMesa | MJ Warp | 14,416 | 0.348 | 0.356 | 0.356 | 0.000007 |
| OSMesa | Steel | 14,462 | 5.343 | 5.360 | 5.360 | 0.000007 |

Entries round the maxima upward. The largest depth residual occurred in the
Steel OSMesa front camera after movement. Its mean was 0.046 µm in that view.
Maximum pose matrix difference was below 1.54e-6. All cases met the predeclared
100 µm z, 200 µm position and 0.001 px gates. These results measure numerical
agreement for these synthetic scenes. Camera-plane intersections, exact
silhouette ties, arbitrary scene scales, sensor noise and real calibration
accuracy are outside this claim.

## Candidate rerun

At `22f64512` both complete CPU JSON files matched the earlier files byte
for byte. On a second RTX 5090, the controlled panel results, live reset
measurements, pixel counts and aggregate maxima agreed. Some per-camera
statistics after three CUDA control steps differed in their low digits.
The evidence archive includes the rerun as `calibration/cuda.json`. Keep
the original and the independent repeat separate. A fixed policy and seed
do not guarantee a bitwise replay of the underlying simulation.
