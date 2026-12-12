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
