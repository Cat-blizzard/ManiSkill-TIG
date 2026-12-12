# Asset, scene and vision integration review

Read-only references are the TIG core at `75836858`, vision's
[archived integration notes](https://github.com/Cat-blizzard/ManiSkill-TIG/blob/abcf45a594769a29a1dd887e49390dbc622032e3/docs/vision/INTEGRATION.md),
the later local `docs/vision/ASSETS.md` at `22f6451` and the coordinator's
public observation clock at `e1d83c8` and interruption guard at `14a5eb7`. The asset package imports no renderer.
All compositions use independent archives. No change to a factory, scene,
solver or renderer is required for the current synchronous example.

## Join only what the producer can establish

| Identity | Key and lifetime | Example |
| --- | --- | --- |
| Release | Catalog ID, version and tree SHA-256 | One Panda release shared by all worlds. |
| Resource | Release, normalized logical path, file SHA-256 | Left and right fingers can reference one GLB. Content equality alone does not merge paths or licenses. |
| Instance | Session, native scene generation, world, instance name | Two worlds hold separate Panda instances. A shared plane has world -1 in vision. |
| Geometry | Instance, optional link, visual or collision role, local part ordinal | Several visual records may map to one link label. A table collision box has no mesh file. |
| Decoded representation | Producer fingerprint of geometry, indices, normals, UV, image and transform | One compiled mesh can combine several authored primitives. Reuse by content only with matching decode settings. |
| Semantic class | Optional application annotation | `manipulated_object` is supplied by the example. Unknown classes remain null. |
| Segmentation | Owning wrapper's exported label table and binding context | Labels can be shared across replicas. Store the table, including reserved IDs. Never use a packed body index as an asset or category ID. |

For every retained builder part, the native topology reports `worlds` as
`"all"`, `"shared"`, an explicit subset, or null for unavailable scope.
A source list carries zero or more catalog keys under the relevant role.
A path in both collision and visual geometry remains distinct by role.
The visual join rejects ambiguous file attribution. A source-free visual
keeps its actual shape and appearance. No synthetic file ID is invented.
Use a fresh mapping for each native generation. The visual binding counter
may advance independently after recovery. An interrupted solve on the newer coordinator invalidates observation until
snapshot recovery or a full rebuild. A scene clock may be unchanged
after a partial reset. A counter alone cannot identify a frame or resource.

## Native first, then one owner

See the [executable capture](../../examples/assets/_capture_pickcube.py)
and [QA guide](reproduce.md). The application sequence is as follows.

1. Inspect pinned trees and original glTF material definitions in a separate
   preflight recorder. Keep its digest beside the actual run.
2. Build the native task inside `recorder.environment`. Collect the original
   parser hashes, full runtime readback and the builder topology.
3. Call `session.bind` with a factory for VisionEnv. On branches with the
   constructor option use `close_on_init_error=False`. Older wrappers that
   close the native task on **entry** require `owns_on_entry=True`. Check
   the constructor contract of the selected revision. The archived
   `abcf45a5` wrapper adopts on successful return.
4. Issue resets through the session. Step on the current owner. After a
   successful bind or rebuild, pass a synchronous exporter to
   `session.checkpoint(visual=...)`. It receives a detached, generation-scoped
   v1 manifest and the exact leased roots, keyed by `id@version`. Do not
   retain roots after closing.
5. When available the exporter calls the public
   `vision.provenance.visual_manifest(view.visual_scene, appearance, assets=manifest, roots=roots, classes=...)`.
   The producer owns decoded attributes. The asset side checks
   `ms4.vision.parts/v1`, manifest and array fingerprints, mesh roles, world
   coverage, label table, texture binding and builder identities. Missing
   origin support on the archived version leaves `visual_parts` null. Actual
   RGB, depth, segmentation and point cloud arrays can still be compared.
6. Exit the session. The active wrapper closes its resources and native
   task. The asset context releases dependency leases after owner close.
   On a wrapper close exception the session also attempts the native task's
   idempotent close. Publish only after the experiment's success checks.

## Source materials and future resources

`GltfMaterialCache` reads original glTF 2.0 files, explicit image references,
data URIs and embedded images. It exposes encoded image hashes, authored
material factors, core texture slots, UV accessor indices, mesh primitive
assignments and extensions used. The [glTF specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)
defines linear units in metres after node transforms. An additional
URDF, scene or renderer scale must be accounted for separately.

The table source has four primitives, two materials and three encoded images.
A compiled texture atlas need not preserve the source assignments. Panda's
two finger occurrences per world share a GLB. The two-world test observed
four finger occurrences and two link labels, 27 visual parts, 11 distinct
decoded mesh fingerprints and 20 texture bindings. Those are measurements
of the tested build. They cannot determine which texels affected an image.
No roughness value is treated as contact friction, stiffness or density.

Keep encoded and decoded caches separate. The bounded source cache is
explicitly owned by the consumer. Reusing a decoded/device cache would
also require the renderer's decode options, UV transforms, color space,
device and resource lifetime. `texture_bound` only describes the producer's
binding. There is no asset-side renderer, device cache or upload claim.

For assemblies, surfaces, volume meshes and physical parameter files, use
exact asset dependencies and an instance-specific `ResourceScanner` reader.
The [custom dataset test](../../tests/asset_manager/test_run.py) pins a
surface OBJ, MTL, tetrahedral sidecar and JSON parameters. It exercises
migration and actual consumer reads. Unknown leaf types remain opaque.
Represent different backend conversions as separate pinned artifacts with
source revision, units, convention and conversion settings in the producer's
versioned descriptor. This system cannot validate the mathematical validity
of a tetrahedral mesh, material model or solver.

## Minimal interfaces for coordinator review

These are optional proposals. Existing branches require no shared schema
or dependency change.

| Use and current gap | Smallest producer-owned addition | Lifetime, fallback and test |
| --- | --- | --- |
| A loader may use mmap, a warm cache or in-memory bytes. Path observations cannot prove consumption. | An optional per-operation sink giving the requested logical key, file role, access kind, optional digest of bytes delivered and optional byte count. A cached decode carries its original source digest and a reuse flag. | Scope the sink to a successful load transaction and discard failed receipts. Omission keeps today's unknown state. Exercise partial reads, cached decode, duplicate aliases and failed construction. |
| Split physics and rendering or mesh merging can destroy retained builder correspondence. | An optional public part snapshot containing native generation, world scope, instance, link, role, stable local ordinal, source keys and explicit procedural status. Allow optional primitive ranges, material indices, effective unit scale and UV set when preserved. | Publish after successful compilation and refresh on replacement. Missing mapping remains unknown. Test two identical instances, left/right fingers, a merged table and the procedural cube. |
| An asynchronous decoder may outlive the owning call. | Let the integration owner retain the existing `manager.acquire` context until its final consumer completion signal. Couple release to cancellation and failure too. No global recorder. | Synchronous callers are unchanged. Verify `evict(wait=False)` reports a busy version until the last consumer completes, including failed wrapper adoption. |
| A replay frame can be paired with the wrong generation or run. | Keep the coordinator's public clock and the wrapper's separate binding counter. Store run identifier, event ordinal, manifest digest and binding digest in the experiment writer. Seal the final run digest in the outer index to avoid a hash cycle. | No environment state mutation. Leave unsupported clocks null. Swap frames between runs, repeat partial resets without advancing physics and reject cross-run or stale binding references. |
