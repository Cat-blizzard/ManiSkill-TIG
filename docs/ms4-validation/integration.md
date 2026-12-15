# Record and replay a PickCube segment on Linux

The [runnable example](../../examples/integration/pickcube.py) binds an
[asset recorder](../assets/README.md) and a front and wrist
[camera rig](../vision/README.md) to one native `PickCube-v1` task.
It records the first observation after a reset, runs a command, saves an
episode snapshot, and runs a second command. It then resets selected worlds,
restores the snapshot, and replays the same second command.

The [joint validation report](joint-r2.zh-CN.md) lists the tested versions,
asset evidence, camera checks and limits on GPU reproducibility.

## Run from the repository root

Use a fresh output directory for each run. The example needs the Newton
extra and no window, Gymnasium or PyTorch. The example code lives in the
checkout. The package contains the supporting APIs and built-in assets.

```bash
uv sync --frozen --extra newton
source .venv/bin/activate
work=$(mktemp -d)
python -m examples.integration.pickcube --out "$work/cpu"
python -m mani_skill.asset_manager verify "$work/cpu/assets.json" --strict-framework
```

On a CUDA machine, use a visible CUDA ordinal. The second command exercises
experimental Steel with its own fixed integration scheme.

```bash
python -m examples.integration.pickcube --out "$work/gpu" --worlds 3 \
  --physics-backend newton.mj_warp:cuda:0 --discrete --camera-graph
python -m examples.integration.pickcube --out "$work/steel" --worlds 3 \
  --physics-backend newton.steel:cuda:0 --camera-graph
```

The **example** explicitly selects CPU, three worlds, seed 7 and
`pd_joint_delta_pos` by default. The **native task** still defaults to one
CUDA world, `pd_joint_pos`, MuJoCo Warp `implicitfast`, 240 Hz physics,
60 Hz control and a 50-step horizon. The two cameras use 96 × 72 pixels.
The commands exercise the interfaces and have no training objective.

## Read the artifact

Use the presence of `run.json` as the completion marker. The index is written
last. Retain the whole directory. Every event has its own array file and
digest, even if its clock matches another event.

| File or field | Meaning |
| --- | --- |
| `assets.json` | Panda and table versions, dependency graph, per-file digests, XML reads, declared geometry inputs, framework and solver identity |
| `run.json → asset_manifest_sha256` | The manifest's own canonical digest. The verifier also checks the referenced files offline. |
| `runtime.requested`, `runtime.simulation.compiled` | Arguments and actual simulation settings including solver, integrator, device and physics graph |
| `runtime.vision` | Actual camera backend, pose and render devices, requested channels, calibration, labels and visual graph status after sampling |
| `events[*].clock` | Local scene generation, completed physics ticks, simulation seconds and per-world episode counters |
| `*.npz` | Native state, images and matrices. Action events also carry the action, reward, success, termination and truncation. |

The default example produces these clocks. The second and fifth rows
refer to the same saved state. The third and sixth rows test continuation.

| Event | Physics ticks | Episode counters | Interpretation |
| --- | ---: | --- | --- |
| `initial` | 0 | 0, 0, 0 | First sample after the explicit seed |
| `checkpoint` | 4 | 1, 1, 1 | State used to create the in-memory snapshot |
| `next` | 8 | 2, 2, 2 | First execution of the second command |
| `reset_selected` | 8 | 0, 2, 0 | Reset worlds 2 and 0 with a new seed |
| `restored` | 4 | 1, 1, 1 | Restore all worlds on the same model |
| `replayed` | 8 | 2, 2, 2 | Second execution of the same command |

Verify a manifest against the same installation that produced it. A source
checkout records its Git revision and dirty flag. An installed wheel can
report both as null. This difference changes the manifest digest even when
the asset trees and observations agree. Keep the wheel digest alongside the
recording when comparing installations.

The snapshot belongs to the live environment. The files contain observations
and replay inputs. They cannot restore arbitrary solver history in a different
process. Recreate the task using the recorded configuration, assets, seed
and commands. The following check reads the local recording produced above.

```bash
python - "$work/cpu" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
run = json.loads((root / "run.json").read_text())
assets = json.loads((root / "assets.json").read_text())
assert run["asset_manifest_sha256"] == assets["manifest_sha256"]
for event in run["events"]:
    path = root / event["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == event["sha256"]
print(run["runtime"]["simulation"]["compiled"])
print(run["runtime"]["vision"]["labels"])
with np.load(root / "checkpoint.npz") as before, np.load(root / "restored.npz") as after:
    for key in after:
        np.testing.assert_array_equal(before[key], after[key], err_msg=key)
with np.load(root / "next.npz") as first, np.load(root / "replayed.npz") as replay:
    np.testing.assert_array_equal(first["action"], replay["action"])
    print("Maximum state difference", np.max(np.abs(first["state"] - replay["state"])))
    print("Front camera RGB batch", first["front_rgb"].shape)
PY
```

The state includes task information. A policy using `VisionEnv.step()` sees
only `sensor_data`. The example deliberately steps the native state task and
calls `view.capture(copy=False)` once at each boundary so the saved matrices
and images come from the same capture. Consume borrowed buffers before any
other capture, step, reset, restore or close. The example makes host copies.

- For each of `front` and `wrist` the channels are `rgb`, `depth`,
  `segmentation` and `pointcloud`. The world dimension remains present at
  `--worlds 1`. Depth is forward optical z in metres. The organized cloud
  contains world XYZ in metres. Zero depth or zero instance ID marks a miss.
  For an invalid optical pose Newton returns a non-finite pose, depth and
  point cloud, instance ID −1 and zero RGB. RGB alone cannot diagnose this.
  Check the pose on device or call `frame.parameters()` on the host.
- Each view also carries `intrinsic_cv`, `extrinsic_cv` (world to optical)
  and `cam2world_gl` (GL camera to world). Read the instance labels for that
  particular scene. The labels are independent of the asset catalog IDs.
- `runtime.obs_mode` describes the native task. The outer mode is
  `runtime.vision.obs_mode`. A camera CUDA graph can be requested before it
  is captured. Compare `visual_cuda_graph_requested` with
  `visual_cuda_graph_captured`. The native viewer can remain inactive.
- The table entry identifies the visual GLB. Task code builds the collision
  box, ground, goal and cube. The manifest verifies file-backed resources
  across construction. It does not attest every renderer upload or freeze
  procedural geometry. Retain the source revision and task configuration.

## Lifecycle and extension boundaries

1. Wrap construction of the raw task in `AssetRecorder.build_environment`.
   For this adapter the physics and render scene share one Newton simulation.
   Verification errors after construction close the task. Bind cameras only
   after the model and initial episode are ready.
2. By default `VisionEnv` closes the task even if construction fails. This
   example passes `close_on_init_error=False` because the surrounding block
   handles failures during both camera creation and binding. On success the
   wrapper closes the camera resources and task. A low-level
   `NewtonSource` only borrows the model. Use the same current Warp stream
   for stepping and capture, or explicitly sequence the streams.
3. Read `get_observation_clock()` between steps. A manual physics tick
   advances simulation time independently of task actions. A pose write can
   change a frame without advancing any clock. Never use time or generation
   alone as an image cache key. `scene_generation` starts at one and changes
   on rebuild. It has no meaning across environment instances.
4. Local resets resample the full visual batch. A supported episode restore
   rewinds task and physics state together. Re-render the restored frame.
   Subsequent GPU trajectories can differ. After an interrupted solve, use
   a saved snapshot or `reset(reconfigure=True)` before sampling again.
   Capacity checks are separate and can raise after the solver has advanced.
   Discard affected transitions. A reset rejected by the capacity preflight
   leaves the scene, clocks and random streams unchanged. Exit the deferred
   check scope before resetting affected Steel worlds. Restoring a snapshot
   alone preserves evidence of lost contacts. If the same workload exceeds
   the budget, create a new environment with adequate capacity. MuJoCo Warp
   accumulates errors until the next compilation. A failed GPU context can
   require a process restart.
5. After a rebuild, renew asset evidence and read new label and mount maps.
   Existing camera bindings and episode snapshots from the old model are
   invalid. For a fixed-asset experiment, put the rebuild inside the same
   recorder's construction callback and return the native task. The
   [composition test](../../tests/integration/test_component_isolation.py)
   checks that the pinned manifest still matches.

For a compiled scene, read `task.scene.physics_sim.get_geometry_sources()`
at an observation boundary. Match instance, optional link, role and part
within that scene. The frozen records retain world membership and declared
inputs even if a builder is reused. Follow [asset evidence](../assets/api.md#probe-diagnostics)
for verified file reads. A record can produce multiple native shapes.
Refresh the mapping after a rebuild.

The common clock exposes no Newton arrays. Static shape indices, pose
buffers and solver history remain backend-specific. Qualification here covers
homogeneous rigid scenes. A new sensor with history needs its own per-world
reset and rollback tests. Deformable state, topology changes and coupled
solvers need explicit state ownership, time ordering and force sampling
contracts before these results can apply to them.

Read the [integration measurements](integration-results.md), the
[StackCube diagnostic](stackcube-onset.md) and the
[native runtime contract](../../maniskill_3_to_maniskill_4_migration.md)
before comparing policies or treating a replay as deterministic.
