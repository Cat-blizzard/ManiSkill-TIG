<!-- Connect actual compiled visuals to the optional MS4 asset recorder. -->

# Asset recorder and visual evidence

Use the integration archive described in [the phase 2 plan](PLAN.md). The
asset manager stays optional. This example calls its public registry, inspection,
acquisition, recorder and offline verification APIs, and never edits a catalog.

```bash
export MS_ASSET_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
python -m examples.vision.asset_run --out /tmp/example-vision-a
python -m examples.vision.asset_run --verify --out /tmp/example-vision-a
python -m examples.vision.asset_run --out /tmp/example-vision-b \
  --replay /tmp/example-vision-a/binding-1.json
PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1 \
  python -m examples.vision.asset_run --out /tmp/example-vision-sw \
  --solver steel --renderer osmesa
```

Choose new directories for each recording. `--verify` checks an existing directory.
`--replay` restores the effective appearance. Use the same seed to reproduce
the task initialization too. Look at `timeline.png` for a selected world.
Analyze the arrays, not preview colours, for numerical work.

## Path through the system

1. Inspect the Panda and table closure. Bind exact refs to the two preflight
   tree hashes. `AssetRecorder.build_environment` calls the unmodified
   PickCube factory. Failure of post-validation closes the newly created task.
2. Hand that live task to `VisionEnv` once. Its constructor owns cleanup,
   including failure to validate the cameras. No raw-env context around it.
   The live model has already decoded embedded textures. Vision copies those
   buffers and observes the retained visual records without reopening models.
3. Save `assets-1.json` with the recorder and validate it offline. Join only
   observed visual builder paths under exact, acquired roots. No absolute
   loader paths are serialized in the per-part evidence. Store both source
   file digests and decoded mesh attributes in `binding-1.json`.
4. Sample construction, reset, control, one deliberate manual tick, snapshot
   restoration, partial reset and rebuild. The manual tick is the tested
   operation. No tick is used for synchronization. After a successful rebuild,
   call `observe_environment` and write a second binding. The recorder's
   deduplicated uses describe a set. The visual timeline supplies chronology.
5. Each compressed frame contains a JSON stamp, the world clocks, sampled
   object and wrist poses, RGB, depth, link/actor segmentation, world points
   and CV/GL calibration. The stamp contains the run UUID, capture ordinal,
   binding generation, asset manifest checksum and binding file checksum.
   The run index checks the frame bytes. The offline verifier compares
   actual input files, runtime solver, label table, clocks, reset semantics,
   restored images and unchanged rows. Checksums detect accidental mixing
   and corruption. They provide no authentication of a malicious producer.

## Identity and material semantics

| Scope | Example | Meaning |
| --- | --- | --- |
| Asset | `panda@sha256-…` | File tree from the recorder. Different instances may use one tree. |
| Instance | world 2, `panda` | One occurrence. World -1 denotes a shared object. |
| Link | `panda_leftfinger` | Part of an articulated actor. Both fingers use the same source GLB. |
| Part | local ordinal and optional name | Visual builder record on an actor/link. Several parts can share one segmentation value. |
| Semantic class | `robot_link` | Explicit application annotation. Missing annotations remain null. |
| Segmentation | `panda/panda_leftfinger` → positive int32 | The world is an image batch index. Corresponding replicas use the same label. Zero is invalid. |

The original dense, sorted label table is retained on first bind. Later binds
in the same wrapper preserve previous IDs, including reservations for absent
owners. A fresh wrapper starts a fresh namespace. Always ship the table.
A packed Newton index is used transiently for gather operations only.

Retained builders supply visual part order in this pinned Newton compiler.
The adapter checks record counts and kinds before export. A GLB can be merged
to a single triangle mesh or atlas. The record describes that compiled part,
with digests of vertices, indices, normals, UVs, decoded texture bytes, the UV
transform and effective colour. Source submesh boundaries, face-level author
materials and original PBR behaviour cannot be inferred from those buffers.
File roles are checked separately even when paths coincide. Procedural cube
and plane geometry has no fabricated asset ID. Keep any future deferred image
reads under an asset lease through decoding and upload.

## Optional lease API

The baseline `61362a95` has the construction-only recorder used above.
A separate compatibility run against `dd8488bf` also exercises a longer lease.
Use the same core and pass `--assets dd8488bf` to the archive assembler.
Run `python -m pytest tests/vision/test_asset_run.py` in that independent copy.

```python
from mani_skill.asset_manager import AssetRecorder
from mani_skill.envs import make
from mani_skill.vision.env import VisionEnv
from mani_skill.vision.pick_cube import pick_cube_cameras

recorder = AssetRecorder(history=True)
with recorder.environment(
    lambda: make("PickCube-v1", physics_backend="newton.mj_warp:cpu", obs_mode="none"),
    "panda", "table",
) as session:
    view = session.bind(lambda raw: VisionEnv(
        raw, pick_cube_cameras(), close_on_init_error=False
    ))
    images, info = session.reset(seed=42)
    view.step(None)
    session.checkpoint()
```

This session retains close responsibility until a wrapper is returned. Only
in this arrangement set `close_on_init_error=False` to release partially built
cameras and leave native cleanup to the session on failure. Send resets through
the session and issue steps on the returned wrapper. A native scene generation
starts at zero. A successful visual bind starts at one and can also advance
during recovery when the native scene is unchanged. Record the two separately.

## Offline inspector

After running both verification commands, pack the two recordings into one
self-contained page. The reader uses only NumPy and the standard library.

```bash
python -m examples.vision.inspect_run /tmp/example-vision-a /tmp/example-vision-sw \
  --out /tmp/vision-inspection.html
```

Use a current browser with `DecompressionStream` on a little-endian system.
Select a recording, camera, world and event. Event 06 resets rows 2 and 0.
Row 1 should have zero pixel changes relative to event 02. Events 05 and
07 should also have zero changes in every row. The counter compares RGB,
world XYZ, axial depth and instance ID at each sensor pixel. The numeric fields
show six decimal places in depth and five in XYZ. The display saturates at
1.3 m for the front camera and 0.4 m for the wrist. Background is depth zero.
The point plot crops to the workspace. Use the original NPZ for calculations.

The reader checks each frame and binding digest and its embedded run metadata.
The asset manager's `--verify` step above separately checks source bytes.
This inspector is specific to the fixed 160 × 120 recording and its two views.
It keeps exact per-pixel values for all seven events in the compressed payload
and has no service or remote resource dependency. Open only trusted output.

## Import-order exception

Separate CPU interpreters exposed an [order-dependent USD result](USD-ORDER.zh-CN.md)
for the converted Panda fixture with Steel. The same asset bytes led to
different effective engine parameters depending on whether a USD stage had
already been opened when Newton loaded. The native PickCube recordings use
the Panda URDF. Do not generalize their support to the converted USD fixture.

## Candidate lineage

On the pinned pair, the two fixed recordings each have 40 visible parts
(one shared plane and 13 per world), 11 distinct decoded mesh descriptions
and 14 positive labels. The observed Panda tree begins `28738736bf46` and the
table tree begins `49eb17cb4b6f`. Use the full hashes in `run.json` for checks.
The Newton MJ run is `d9a7a63e3cc74d89b65ab1f67b6d1772`. The Steel OSMesa
run is `f3ca4289123f4c4ca8dc80ae56c31715` and reuses the saved appearance.
The two experiments have distinct run IDs, frame digests, solver metadata
and binding records. Each has independent resource lineage, even where
the actual source bytes are identical.

In an additional archive with core integration `e1d83c83` and assets
`e12c6855`, the manager's own session, material and visual verification
tests also passed. The manager checks the scoped visual exporter at lease
checkpoints. Rebuilding and confirming identical scoped evidence is covered
by `tests/asset_manager/test_visual.py`. Those optional interfaces are
absent on the pinned asset revision. The core's native clock was recorded
for run `8fe018cb5cf843239e899b8ab4aecf87`. Its tick sequence is
`0, 0, 4, 5, 0, 0, 0`, with generation 2 on the last sample only.

### Additional producer checks

Core `14a5eb7c` and assets `e1a2dcb6` recorded experiment
`b8b431658e7e41069f2be53c9c66f613`. Repeating against assets `ed01a11d`
produced `4e9eecbcafd348dfae77dc2e9313e872`. The latter adds an observation
boundary check during asset capture even without history. In this archive,
71 CPU tests covering sessions, visual records and the application passed.
These include resource pins, multiple world assignments and negative cases
for mismatched mesh or lifecycle evidence. The fresh recording passed both
the recorder-aware verification and the simulator-free sample check.
Its directory in the sample package is `pins/`. The interrupted-solve
camera test is independently documented in the [lifetime report](LIFECYCLE.zh-CN.md).
