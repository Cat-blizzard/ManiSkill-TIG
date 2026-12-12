<!-- Interprets the camera, timing and resource measurements preserved in measurements.json. -->

# Linux results

The [numeric reports](measurements.json) include three geometry runs and 18 timing
records. These are experiment results on one shared Linux host, with a single
lightly occupied RTX 5090 selected before launching each GPU process. Conditions
can change between samples. Nothing here predicts another renderer's speed.

## Accuracy

The geometry program constructs three actual PickCube worlds with seed 42. It
uses their cube half-size and poses, the public hand link and a calibrated wrist
mount. It checks the reset frame and the frame after three 0.55 relative actions.
For each segmented cube pixel at least one pixel from a silhouette it computes
the first intersection of a ray with the oriented box. All errors are maxima.
The fixed and wrist cameras both use 320 × 240. Occluded pixels do not contribute.

| Physics and image backend | Axial depth (m) | Euclidean XYZ (m) | Pixel coordinate (px) |
| --- | ---: | ---: | ---: |
| CPU / Newton CPU | 3.142e-7 | 4.382e-7 | 1.030e-4 |
| CUDA / Newton CUDA | 1.541e-6 | 1.818e-6 | 1.638e-4 |
| CPU / OSMesa | 3.473e-7 | 3.560e-7 | 6.064e-6 |

The complete analytic mask comparison is separate. It covers occlusion, lens
distortion and heterogeneous primitives with a shared plane. See the
[log](DEVELOPMENT.md) for projection and mask results. On another two-world test
with 100 × 76 images, CPU and CUDA rendering of the **same poses** agreed on all
instance labels on both cameras. The 99th percentile depth difference on matching
labels was at most 3.58e-7 m. This does not imply equal CPU and GPU physics.

An additional analytic fixture checked a cylinder, a capsule and a finite
plane from axial, lateral and oblique directions. At 119 × 101 on CPU, all
labels matched the reference. Across 11,491 interior pixels the maximum
absolute axial error was 2.742e-6 m and Euclidean XYZ error was 2.743e-6 m.
CUDA matched all labels in the same three views. Its maximum axial and XYZ
errors were 2.862e-6 m and 3.110e-6 m respectively.

## Timing and memory

The table uses 128 × 96 RGB-D with textures, no shadows, one front camera, one
control step per sample, default PickCube reward and state computation, and
borrowed Warp arrays. Native CUDA control graphs are on for the GPU rows.
Visual replay is opt-in. Four warm-up steps precede 30 GPU samples (24 for CPU).
Each sample includes device synchronization. Images/s uses the arithmetic mean
render time. Latency columns use batch medians. CPU rows predate template reuse.
Timing excludes scene build, JIT compilation and first frame. The JSON separates
those costs, with disk caches of varying warmth. The host column includes
capture and an explicit copy of the image channels to NumPy.

| Device | Worlds | Visual graph | Images/s | Capture ms | Step + capture ms | To host ms | GPU MiB before → warm |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 1 | off | 111 | 9.02 | 27.24 | 9.06 | — |
| CPU | 8 | off | 121 | 65.70 | 95.09 | 65.38 | — |
| CUDA | 1 | off | 2,406 | 0.38 | 3.06 | 0.46 | 630 → 680 |
| CUDA | 1 | on | 5,077 | 0.19 | 2.78 | 0.25 | 630 → 680 |
| CUDA | 16 | on | 50,601 | 0.31 | 3.20 | 0.55 | 662 → 712 |
| CUDA | 64 | off | 88,446 | 0.68 | 3.64 | 1.26 | 662 → 744 |
| CUDA | 64 | on | 130,413 | 0.49 | 3.38 | 1.04 | 662 → 744 |
| CUDA | 256 | on | 137,983 | 1.85 | 5.14 | 3.60 | 790 → 872 |
| CUDA | 1024 | off | 135,143 | 7.54 | 12.24 | 64.24 | 1206 → 1416 |
| CUDA | 1024 | on | 139,255 | 7.36 | 12.00 | 64.56 | 1206 → 1416 |

At 64 worlds with both cameras and all four channels, visual graph replay
measured 145,305 camera images/s and 3.81 ms median step plus capture. There
are 128 images per batch. This is a different workload from the table. A
64-world RGB-D run with owned copies instead of borrowed buffers measured
128,612 images/s. The latter uses a different allocation strategy.

GPU memory comes from this process's `nvidia-smi` reading after native warm-up
and again after renderer warm-up. This includes the driver, physics, compiled
code and allocator reservations. The difference is not a peak allocation
measurement. The Warp pool high-water mark was about 801 MiB for 1024 worlds
including physics. Eight repetitions of graph setup, capture, double close,
garbage collection and synchronization at 16 worlds returned Warp's used pool
counter to the same 35,604,035-byte baseline after each iteration.

The 1024-world binding initially took 23.39 s. A CPU profile showed repeated
mesh radius reductions in Newton's shape builder. Replicating one identical
geometry template reduced the observed GPU setup to 0.30 s in the eager test.
Each world retains its own pose and instance rows. Different geometry, appearance
or dynamic surfaces take the general compilation path.

## Interpretation

Device captures leave images resident and can be shared through DLPack. Rendering
poses on a different device stages transforms and synchronizes transfers. At the
largest tested resolution/batch combination here, copying RGB-D to the host can
dominate camera latency. The native task itself still computes NumPy state and
reward. These results cover **sensor capture and stepping**, excluding a policy
network, data augmentation and optimizer updates.

For the disabled path, an interleaved baseline/vision/vision/baseline trial used
fresh Python processes, three CPU worlds, 6 warm-up steps and 6 blocks of 20
steps per process. Median ms/step by process were 21.00, 21.36, 21.59 and
21.03. The small timing difference is subject to shared-host variation.
No vision code, Gymnasium, Torch, OpenCV, pyglet, Viser, OVRTX or SAPIEN was
imported by those state-only processes. The state execution files were unchanged.

## Second renderer

Mesa 23.2.1 llvmpipe (one rendering thread, LLVM 15.0.7, GLSL 4.50)
rasterized the same triangle meshes, box and plane in a separate process
without a display or CUDA. In one reset at 160 × 120 across three identical
sets of input poses, its label agreement with Newton CPU was 99.9913%
(front) and 99.9983% (wrist). For matching IDs, the 99th percentile absolute
depth difference was 7.15e-7 and 3.28e-7 m respectively. Mesh edges and
different lighting algorithms prevent a general pixel equality guarantee.

At 128 × 96, 4 warm-ups and 24 synchronized RGB-D samples with textures and
no shadows, OSMesa produced owned host images. One world measured 44.2
images/s with 22.50 ms median capture, 41.58 ms step plus capture. Four
worlds measured 46.5 images/s, 85.27 ms and 110.12 ms respectively. The
single-world process RSS rose from 616 to 784 MiB after initialization.
These measurements cover Python, assets, the physical and visual scenes
and software graphics allocations in one process. No GPU memory is needed
for this CPU-only experiment. Use Newton CUDA for batched training.

## Policy input and recording

The single-world Gymnasium checker ran on both RGB and RGB-D with the fixed
and wrist views. Its action-space recommendation refers to the task's absolute
Panda limits. Its other warning concerns the missing global registration. The
adapter leaves both intact. Tests check the video shape explicitly.

The minimal NumPy policy received **only** the front camera at 64 × 48. Each
run used 4 CPU worlds, seed 42 and 3 updates with 8 steps each. The mean of
each 8 × 8 cell produced 144 features for RGB and 192 for RGB-D. The largest
absolute changes in deterministic action on the original images were 0.112873
and 0.076820 respectively. Both runs had finite nonzero gradients. This checks
the observation, action, reward and update loop. It does not measure grasp
success or convergence. The current goal is task data without a visible target
marker, so this image-only policy also lacks goal information.

The 640 × 480 GPU export has 247,319 valid front points, 307,200 wrist points
and 149,808 overview points at reset. The export uses a wider wrist lens
(1.52 rad vertical FOV) than the accuracy experiment (1.14 rad). All 704,327
PLY records matched their corresponding raw XYZ, RGB and instance values
exactly. Reprojection of all valid points through the saved extrinsics and K
had a maximum coordinate error of 4.49e-4 px. This is a file consistency test,
separate from the independent geometric ground truth above. A decoder read
all 48 640 × 480 frames of the 60 Hz recording.
