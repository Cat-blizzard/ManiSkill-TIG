# Migration and integration

[Usage](README.md) · [Public API](api.md) · [Pre-implementation audit](audit.md)

This is an opt-in Python package for the MS4 Linux branch. No existing task,
agent, loader, backend, renderer, dependency declaration or global path constant
needs an edit to run the examples.

## Upgrade a phase-one experiment

Existing `AssetRecorder(manager)`, `build_environment`, `save` and
`verify_manifest` calls keep their contracts. For a run that needs reset,
rebuild or wrapper history, opt in with `history=True` and create the task
inside `with recorder.environment(factory, *selections) as session:`.
Bind an owner once, issue resets on the session, and exit the scope before
publishing a successful run. Existing callers that manage closure themselves
can keep using `build_environment`. Its cache lease covers construction only.

Keep `assets.json` for existing readers. Archive `run.json` separately with
`save_run` and store both checksums alongside the experiment. Historical
v1 documents remain verifiable. The set of uses in them cannot recover
event order, windows or visual observations. Leave those fields unknown
when importing older records. See the [evidence spec](experiment-evidence.md),
[interface review](vision-integration.md) and [current matrix](phase2-handoff.zh-CN.md).

## From existing MS4 code

Keep existing robot class paths and `PickCube-v1` unchanged. To verify a
known robot or visual before a run, call `manager.inspect("panda", "table")`.
To capture actual observations, wrap the **construction** of a new environment
with `AssetRecorder.build_environment`. Explicitly list all robot descriptions
and file-backed scene assets visible in that environment. The adapter checks
the agent path, available XML byte digests and compiled geometry sources against
the selected resource graphs. Older adapters may read retained builders. An
unrecognized input file fails verification. A declared file is distinct from
an observed byte read. See
[record_pickcube.py](../../examples/assets/record_pickcube.py) for cleanup and
a sidecar runtime report. For an environment you do not own, use
`observe_environment` and keep the original lifecycle.

For a custom model that is already on disk, choose a local ID, an exact label
and the common root containing its complete file graph. Run `pin` or
`manager.pin_local`, review the paths and add provenance, notices and any
non-discoverable dependencies. Publish an updated catalog with changed bytes
under a new identity. Rebind `local_root` to move a dataset without editing
relative paths. No absolute machine path belongs in an asset catalog.

## From MS3

The [audit](audit.md#ms3-and-public-direction) links to the inspected MS3
source, public MS4 notes, issues and proposals. The asset manager preserves the
existing MS4 data roots and robot IDs. It does not import the MS3 registry or
interpret a populated legacy directory as a verified version.

| Existing convention | Migration |
| --- | --- |
| `DataSource` and `DATA_SOURCES` | Register an `AssetSpec` with exact revision, origin, entry and pins. Keep the old UID when its meaning is unambiguous. |
| `DATA_GROUPS`, environment groups, `asset_download_ids` | Create a list of exact selections and call `registry.plan(*selections)` or `manager.acquire(*selections)`. Use `dependencies` for intrinsic relationships. Do not turn every training group into a dependency. |
| `format_path` and package constants | Keep legacy formatting at the call site. Bind `ASSET_DIR` or `PACKAGE_ASSET_DIR` once and store relative paths. New records do not expand arbitrary templates or environment variables. |
| Existing local downloads | Choose an explicit base under `MS_ASSET_DIR/data` or another root you control. Inspect, review and pin. Local data is never evicted or silently overwritten by the manager. |
| URL or ZIP with optional checksum | Record a reviewed SHA-256 for every file. ZIPs also require the archive SHA-256 and may declare a common prefix. Prefetch as a separate operation. |
| Git or Hugging Face source | Record the upstream revision separately. Use immutable HTTP(S) file URLs with pins, a verified ZIP, or a prepared local tree. There is no Git clone, credential broker or dataset SDK in the core. |
| In-process prompt or bulk download | Use `plan` to review sources and terms. Run `fetch` explicitly, then set `MS_ASSET_OFFLINE=1` for workers. Handle typed exceptions or CLI exit status. |
| Demo and checkpoint metadata | Save the experiment JSON and its digest alongside the runtime configuration and seed. Keep catalogs and any local root bindings separately. |

### Preparing an external asset

1. Review the source, its redistribution conditions and the exact revision.
   Obtain the files through the authorized channel. Keep the original download
   outside the managed cache.
2. Inspect a local tree to discover model references. Include selected license
   and provenance files. Validate content independently before approving pins.
   Review file roles and any dependencies using a model-specific reader.
3. Give the remote record a distinct immutable ID/version and retain original
   source metadata. Supply per-file mirrors or one `ZipSource`. Compare the
   [xArm6 catalog](../../examples/assets/xarm6.json) with the
   [shipped subset provenance](../../mani_skill/assets/robots/xarm6/PROVENANCE.md).
4. Exercise a cold fetch, a warm offline inspection and the target model or
   environment. For an air-gapped ZIP workflow distribute the approved catalog
   and matching archive only where permitted. On the destination use `seed`
   before `--offline inspect`. An archive digest change requires investigation,
   even if the release label is unchanged.

### Updating built-in assets

The built-in definitions live in
[`builtin.json`](../../mani_skill/asset_manager/builtin.json). Review the delta
to every notice and model file. Derive `AssetFile` objects from the approved
package tree and compute `"sha256-" + tree_digest((f.path, f.sha256) for f in files)`.
This version includes provenance bytes. Preserve the actual upstream reference
and any local modification notes. Update graph count assertions when the reviewed
file inventory changes. Check both a checkout and a newly built wheel.

## CPU evidence

The following observations used Linux, Newton 1.8.0, MuJoCo and MuJoCo Warp
3.17.0, Warp 1.19.0, and usd-core 26.8. Raw probes use the default, unchanged
description builders. Agent probes use the registered robot, default controls,
one world, a reset with seed 123 and one control step. Results are specific to
this stack and those operations.

| Input and operation | `newton.mj_warp` | `newton.steel` |
| --- | --- | --- |
| Panda URDF | Compiled | Compiled |
| Panda in Empty and PickCube | Both stepped | Both stepped |
| SO100 URDF | Rejected zero effort `actfrcrange` | Compiled |
| SO100 in Empty | Stepped | Dropped contacts or constraint rows during the step |
| xArm6 without gripper, shipped and original URDF | Both compiled | Rejected joint friction |
| Shipped xArm6 in Empty | Stepped | Rejected joint friction |
| Table GLB | Static visual compiled | Static visual compiled |
| MJCF features and cartpole | Compiled | Rejected shape engine parameters |
| Converted Panda USD, joint R2 | Compiled | Compiled with 17 collision records |
| Converted ant and humanoid USD, joint R2 | Both compiled | Rejected shape engine parameters on both |

The [original Panda failure](../vision/USD-ORDER.zh-CN.md) depended on the
order of USD and Newton initialization. The [joint R2 check](joint-r2.zh-CN.md)
separates optional schema fallbacks from authored defaults. In both import
orders the converted Panda now compiles, while the ant and humanoid retain
their MuJoCo shape settings. Explicit zero and nonzero contact margins still
fail Steel admission. These are raw CPU compile probes.

The [paired trajectory test](../../tests/asset_manager/test_recording.py) also
runs two parallel worlds with and without recording on each CPU backend. It
compares observation and reward arrays within an absolute tolerance of
`2e-5`, requires identical termination and truncation flags, elapsed steps and
simulation times, and repeats after `reset(reconfigure=True)`. Both runs use
seed 137 and three control steps with positive, held and negative joint deltas.

CPU stepping here checks solver readback, parser fidelity and basic execution.
It cannot establish contact accuracy, training quality, GPU parity or visual
equivalence. A raw description omits agent-specific drive setup. A normal
agent can consequently succeed after its raw probe failed, or fail during a
step after the builder compiled. The assets branch contains no compensating
drive, contact, solver or task changes. Negative probe tests preserve the
measured diagnostics and should be revisited when backend support changes.

## Suggested merge sequence

1. Review the scoped package, catalog, tests, examples and these documents
   together. Verify the merge base and run the acceptance commands on a clean
   candidate. The [asset work plan](PLAN.md) and development records are branch coordination
   artifacts and can remain outside the public documentation landing page.
2. Enable explicit preflight first. For built-ins, compare existing paths
   against `manager.resolve` in integration tests before changing any call sites.
   Existing imports and task defaults can remain in place indefinitely.
3. Adopt the external recording wrapper in experiment launchers. Store
   `manifest_sha256` next to the existing runtime report. A future opt-in field
   in core can point at that report. The asset API currently needs no shared
   interface change.
4. For future deferred loading, the owner of a loader or renderer can hold
   `manager.acquire` through compilation and upload. Have the owner report actual
   file paths or read digests to a per-run recorder. Keep dependency discovery
   and actual read evidence distinct. Avoid a global current recorder.
5. Extend the adapter only after an explicit interface is agreed for split
   scenes, multiple agents or procedurally generated content. The current
   environment adapter expects a shared Newton physics/render scene on this
   branch. Future materials and volume meshes can register private readers now.
   Physics interpretation belongs to the respective backends.

## Reproduce the checks

From a development checkout with the matching extras, execute the commands
below. The standard project configuration deselects Menagerie network tests.
The CPU runs deliberately leave GPU simulation disabled.

```bash
export CUDA_VISIBLE_DEVICES=""
python -m pytest -p no:cacheprovider -q -ra tests/asset_manager
ruff format --check mani_skill/asset_manager tests/asset_manager examples/assets
ruff check mani_skill/asset_manager tests/asset_manager examples/assets
pyright mani_skill/asset_manager examples/assets tests/asset_manager
python -m pytest -p no:cacheprovider -q -ra -m 'not gpu_sim' tests/asset_manager \
  tests/agents/test_agent_core.py tests/envs/test_gymnasium.py tests/integration
```

With Gymnasium 1.3.0 the original core at `c68f8388` could fail this combined
collection even without the asset package. The integrated tree isolates both
`gymnasium` and `gymnasium.spaces` in the lazy-import test. The production
imports remain optional. The [integrated example](../ms4-validation/integration.md)
also verifies the manifest against the runtime used for camera observations.

The tests use a loopback HTTP origin. They do not require GitHub, a running
render viewer or a dataset service. The genuine upstream ZIP run is documented
separately in the [development log](development.md).
