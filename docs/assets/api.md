# Python API and portable formats

All public names below are exported from `mani_skill.asset_manager`. Linux is the
deployment target. Configure the environment before importing `mani_skill`.
Construct a registry once, validate it, then share it for reads. There is no
process-wide registration side effect.

## Identities and catalogs

An `AssetRef(id, version)` is an exact, case-sensitive pair. Use
`AssetRef.parse("lab/arm@v1")` for a string form. Each ID component, separated by
`/`, must begin with an ASCII letter or digit. Subsequent characters may also be
`.`, `_`, `+` and `-`. Versions use a single component. A bare ID works only if it
has exactly one registered version. The library never guesses a latest version.

`AssetSpec(id, version, name, kind, entrypoint, ...)` is a frozen record. Use
tuples in Python and arrays in JSON. A minimal local catalog is shown below.

```json
{
  "schema": "maniskill.asset-catalog/v1",
  "assets": [
    {
      "id": "lab/features",
      "version": "fixture",
      "name": "Local MJCF fixture",
      "kind": "model",
      "entrypoint": "features.xml",
      "origin": "local"
    }
  ]
}
```

Bind this example to `tests/assets/mjcf`. The [built-in catalog](../../mani_skill/asset_manager/builtin.json)
and [remote ZIP catalog](../../examples/assets/xarm6.json) provide fully pinned
examples. An extension file can reference assets already in a registry. Load the
catalogs supplying those dependencies first.

| Field | Contract |
| --- | --- |
| `id`, `version`, `name`, `kind` | Stable key, exact revision label, display name and open-ended type. Examples include `robot`, `scene`, `model` and `material`. |
| `origin` | `local` by default, `builtin` for package data, or `remote` for the managed cache. |
| `entrypoint` | File path relative to this asset's root. |
| `directory` | Optional subdirectory of the bound local or package root. Remote layout is managed. |
| `files` | Sorted `AssetFile(path, sha256, urls=(), role="resource")` records. Include every referenced file, the entry, any explicit SRDF and relevant terms. |
| `dependencies` | Exact `AssetRef` objects, encoded as objects with `id` and `version` in JSON. |
| `archive` | Optional `ZipSource(sha256, urls, prefix=None)`. Select only pinned files under the optional directory prefix. |
| `source`, `revision` | Original project or source description and its known revision. These can differ from the version of a locally edited subset. |
| `license`, `redistribution` | Terms or pointers to the supplied notices. `null` means unknown. The library records these fields and grants no distribution rights. |
| `package_dir`, `srdf` | Optional URDF package directory and explicit SRDF relative to the asset root. `package_dir="."` selects the root. |
| `backends` | Optional tuple of accepted backend names for probes. Empty means no declared restriction. This field carries no test evidence. |

Catalog paths are normalized relative POSIX names without empty segments,
`..`, `.`, colon, backslash or control characters. The single package directory
exception is described above. Relative references **inside** a model can traverse
parents within the asset root. Real paths must stay inside it. Machine-specific
root bindings are omitted from catalogs and experiment manifests.

Every packaged and remote file has a lowercase SHA-256. A remote spec must choose
either HTTP(S) mirrors for each pinned file or a single pinned ZIP source. The ZIP
mode requires both the archive and the selected file hashes. Direct links are
tried in declaration order. Never put secrets in paths, labels, catalogs or
source descriptions. URLs may have expiring query parameters. The original
catalog retains them. Receipts and experiments strip credentials, queries and
fragments from HTTP(S) provenance.

`sha256_file(path)` streams a regular file and checks for replacement or changes
during the read. `tree_digest(pairs)` computes SHA-256 over UTF-8 JSON of sorted
`[relative_path, lowercase_sha256]` pairs, with ASCII escapes and no whitespace.
All pins, including notices, participate. Roles, version labels and timestamps
do not participate. The reserved `sha256-<digest>` version must agree with the
tree. A local entry without pins has `spec.tree_sha256 is None` until frozen.
An inspected graph always has a digest.

### Registry operations

| Operation | Result |
| --- | --- |
| `AssetRegistry(assets=(), local_root=..., package_root=...)` | Empty or explicitly populated registry. `AssetRegistry.builtin()` loads the shipped definitions. |
| `register(spec, root=None)` | Add an exact identity once. `root` overrides the base for this local record. Finish a batch with `validate()`. |
| `get(selection)` and `list(kind=None, origin=None)` | A record or a sorted tuple. Catalog queries never download. |
| `plan(*selections)` | Dependency-first tuple with each ID once. A missing reference, cycle or conflicting version fails before I/O. Different plans can choose different versions. |
| `validate()` | Check every component, including cycles disconnected from a selected root. |
| `root(selection)` and `resolve(selection)` | Non-remote bound root or verified entry path, respectively. `resolve` checks the entire plan. |
| `dumps()`, `loads(text, local_root=...)` and `from_file(path, local_root=...)` | Deterministic definitions and validated reconstruction. Host overrides stay local. |
| `include(path, local_root=None)` | Extend the current registry transactionally. Duplicate identities, malformed fields and inconsistent graphs leave it unchanged. |

### Resolve, discover and pin

```python
from pathlib import Path
from mani_skill.asset_manager import AssetManager, AssetRegistry, AssetSpec

root = Path("tests/assets/mjcf")
model = AssetSpec("lab/features", "fixture", "Local MJCF", "model", "features.xml")
manager = AssetManager(AssetRegistry([model], local_root=root))
pinned = manager.pin_local(model.ref)
registry = AssetRegistry([pinned], local_root=root)
registry.validate()
consumer = AssetManager(registry)
(graph,) = consumer.inspect(model.ref)
assert graph.tree_sha256 == pinned.tree_sha256
with consumer.acquire(model.ref) as assets:
    assert assets[-1].path.is_file()
```

`AssetManager(registry=None, cache=None, scanner=None)` defaults to the shipped
registry, a configured cache and a fresh scanner. `resolve(selection)` checks
declared pins and downloads the remote dependency closure as needed. The path
has no eviction protection after return. `acquire(*selections)` is a context
manager yielding a dependency-first tuple of `ResolvedAsset` objects with
`spec`, `root` and `path`. Keep the context open through deferred reads,
including builder compilation or renderer uploads. Acquire related selections in
one call so the manager can order locks. Avoid calling eviction or a write on a
leased entry from the same thread.

`inspect(*selections)` returns the ordered `ResourceGraph` tuple. Each graph
contains a sorted `files` tuple of `Resource(path, sha256, size, roles)` and
`references` of `Reference(parent, child, role)`. `referenced_files` includes the
entry and files reachable from it. Extra catalog pins are verified separately
and stay in `files`. With any file pins present the file set is closed. A newly
introduced adjacent SRDF or unpinned texture causes an error.

`pin_local(selection)` inspects and returns a frozen local spec without mutating
the registry or copying files. Existing pins are checked and preserved. Freeze
dependent assets separately. Include additional files explicitly with
`AssetFile.from_path(root, "LICENSE", role="license")` when needed. Asset
dependencies describe acquisition and recording order. They do not mount another
asset inside a model's search path. Keep directly referenced files in one tree.

## Managed cache

| Setting | Resolution |
| --- | --- |
| Package assets | Existing `mani_skill.PACKAGE_ASSET_DIR`. |
| Local files | Explicit binding, then `mani_skill.ASSET_DIR`, normally `~/.maniskill/data`. `MS_ASSET_DIR` selects the **parent** of `data` and `demos`. |
| `AssetCache(root=...)` | Explicit directory, then `MS_ASSET_CACHE`, then `ASSET_DIR.parent / "cache" / "assets-v1"`. |
| `offline=...` | Explicit boolean, then `MS_ASSET_OFFLINE`. Accepted values are `1/0`, `true/false` or `yes/no`. The default is online on demand. |
| `policy=DownloadPolicy(...)` | Default 3 attempts per distinct mirror, 30 s idle timeout, 1,800 s total acquisition budget, 60 s cumulative lock wait, 60 s maximum server-requested delay, 4 GiB per file, 16 GiB per asset or ZIP and 50,000 ZIP members. |

Use a private Linux filesystem supporting `flock`, directory `fsync` and atomic
rename within the cache. Each ID/version has a separate hashed key. Concurrent
readers share the existing tree lock. A producer acquires a separate workspace
lock, then checks the tree again. Preparation, ZIP verification and cleanup
leave the published tree available. Readers see the current tree, a miss or
a corruption diagnostic. Publication and eviction take the exclusive tree
lock for the rename and directory sync. A producer takes its shared lease
before releasing the workspace. No reader holds a tree lock while queuing
for that workspace. Downloaded partials stay outside the published tree. HTTP Range can resume an interrupted
file. A full reply restarts from zero, and the digest decides whether any bytes
can be published. Staged files are verified, synced and renamed into place.
Locks remain in `locks/` even after eviction so concurrent processes use the
same inode. Store the entire cache, including lock files, if taking an offline
copy while all writers are idle. A ZIP seed is often easier to move.
Older read-only copies need no new lock. Stop older writers before allowing
R3 updates in the same cache. They do not coordinate on the workspace lock.

`DownloadPolicy(lock_timeout=...)` bounds combined lock waits within one
cache operation in seconds. Expiry reports `CacheBusyError` with the asset
and lock type. A caller holding a lease decides its lifetime. The timeout
never revokes another process's lease.

For example, allow a remote asset five minutes including at most ten seconds
of contention and at most fifteen seconds for any one server-directed delay.

```python
from mani_skill.asset_manager import AssetCache, DownloadPolicy

cache = AssetCache(policy=DownloadPolicy(
    timeout=20, total_timeout=300, lock_timeout=10, max_retry_after=15,
))
```

The CLI accepts `--total-timeout 300 --lock-timeout 10` before the subcommand.
The monotonic acquisition budget is per remote version, including retries,
different files and mirrors, network setup, backoff and lock waits. Lease
use and independent assets in a dependency plan have separate lifetimes.
Network I/O runs in a disposable standard-library interpreter over a Linux
Unix-domain packet socket, started only when an HTTP request is needed.
The caller owns the files and locks. Expiry closes the channel and reaps
the worker, including during a slow header, redirect or body. Disallowing
child processes or Unix-domain sockets prevents online transfer. A checked
offline tree or local ZIP seed needs neither. Local copying and publication
check time cooperatively. The library cannot interrupt a filesystem call,
a digest in progress, cleanup, or a rename already being committed.

A complete response with a bad SHA-256 retires that mirror. A bad assembled
206 response permits one clean retry if attempts remain. An ignored Range
returning 200 counts as a full reply. HTTP 429 and 503 honor a numeric or
HTTP-date `Retry-After` up to `max_retry_after`. Invalid values use the
normal bounded exponential backoff. When the delay would exhaust the
remaining budget the caller can try another mirror without retrying the busy
URL. A timeout can leave an unpublished prefix for a later Range request.
Only the final matching digest can promote it.

| Method on `AssetCache` | Semantics for one remote `AssetSpec` |
| --- | --- |
| `path(spec)` | Expected entry path, without checks or I/O. |
| `check(spec)` | Read-only pin and receipt check. Returns the entry path. |
| `fetch(spec)` | Verified entry path. Repairs corruption online and reports it offline. |
| `lease(spec)` | Context manager yielding the verified **root** with eviction blocked. |
| `seed(spec, archive)` | Verify a local ZIP and publish a tree even in offline mode. |
| `evict(spec, wait=True)` | Remove only this version's tree and partials. Wait for leases by default. Pass `wait=False` to raise `CacheBusyError` immediately on contention. |

Offline misses create no cache directories. Read-only mounts work with an
existing lock and tree. Explicit `seed` and `evict` still require write access.
A different tree, entry, archive, resolution setting, dependency or provenance
for an existing version is a conflict. Choose a new version for changed content.
Changing download mirrors alone can reuse the same verified bytes. A saved
experiment additionally checks its recorded public source locations.

### Sharing experimental results

New reports are private by default (0600). To share newly created manifests,
pinned catalogs, run records and PickCube comparison and sample outputs,
set `MS_ASSET_SHARED_OUTPUTS=1` in the exporting process. Use a trusted
results directory with suitable traversal permissions. For example, in a
Linux shell run the export with a group-readable mask.

```bash
(umask 027 && MS_ASSET_SHARED_OUTPUTS=1 python -m examples.assets.reproduce_pickcube --out "$out")
```

New shared files get `0666 & ~umask`. When Linux thread status is unavailable
the fallback is private. Replacement of an existing regular file preserves
its ordinary read and write bits and group, even without the sharing flag.
The writer must own it and be allowed to retain its group. Set the desired
permissions before regenerating a report. No symbolic-link destination,
special file, execute or privilege bits are carried forward. The parent
directory determines inherited ACLs. Existing custom ACLs and extended
attributes are not transferred. Staging starts at 0600 and the final mode
is set on the finished file before atomic publication.

This switch never shares a managed cache. New internal directories are
created with mode 0700 and files with mode 0600, subject to further local
restrictions. Existing directories and offline copies are not chmodded.
Use a dedicated private cache root. Share an intentionally provisioned
read-only copy or a pinned archive according to its redistribution terms.

## Resource inspection and extensions

| Format | Scope |
| --- | --- |
| URDF and SRDF | Visual and collision meshes, material textures, explicit or same-stem SRDF. `package://` and `file://` follow the existing loader's path handling. No ROS package search. |
| MJCF | Includes, model, mesh, skin, hfield, flexcomp, textures and cube faces. Main model and compiler directories take precedence, with include-owner fallback. MuJoCo performs actual compilation. |
| USD, USDA, USDC | OpenUSD layer inspection, local sublayers, references, payloads and authored asset paths. Missing visuals fail full inspection even if a physics-only import would tolerate them. |
| USDZ | Single self-contained package, default layer first, stored members, 64-byte alignment, CRC and package-relative references. Hash the entire package. No extraction or external search fallback. |
| OBJ, MTL | Material libraries, common map options and texture paths. Quote filenames containing spaces in `mtllib`. |
| glTF 2.0, GLB 2.0 | External images and buffers. Embedded data is covered by the container hash. |
| Collada, PLY | Image paths and PLY `TextureFile` header comments. |

The [OpenUSD package specification](https://openusd.org/release/spec_usdz.html)
allows constructs outside this conservative subset. Nested packages, bracketed
package paths, remote references, UDIM expansion, custom resolvers and arbitrary
material networks are outside this reader. Unknown suffixes are hashed leaves.
Resource checks do not establish that an image decodes, a mesh is watertight,
a plugin is safe or a solver supports its material. Inspect trusted inputs in
a suitable environment before invoking native loaders.

Register additional readers per scanner. The following example treats one
relative path per line in a local cloth descriptor as a material dependency.
It adds no cloth solver or physics defaults.

```python
from pathlib import Path
from mani_skill.asset_manager import ResourceLink, ResourceScanner

def cloth(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            yield ResourceLink(line.strip(), "material")

scanner = ResourceScanner({".cloth": cloth})
```

Use the same custom scanner when verifying an experiment. Use normalized role
names compatible with file pins. Built-in suffixes cannot be overridden.

## Existing loader and solver adapters

`parse_model(asset, scene=None)` is a low-level adapter returning a `ParsedModel`
with the loader's `data` mapping and any observed `source_sha256`. It passes
the URDF package and SRDF options through unchanged. The caller owns preflight,
leases and builder lifetime. `AssetRecorder.parse` adds checks and recording.

`check_backend(manager, selection, backend, *, agent=False, evidence=False)` inspects the closure
and probes the selected model on CPU. `BackendCheck.status` is `compiled`,
`stepped`, `excluded`, `unsupported`, `unavailable` or `failed`. Inspect `detail`,
`solver` and `tree_sha256`. A successful agent probe also checks entry identity,
XML hashes, actual solver and finite joint positions after one control step.
Unsupported names and declared exclusions are rejected before downloading.
Missing inputs and inspection errors raise normal asset errors.

### Probe diagnostics

`check_backend(..., evidence=True)` sets `BackendCheck.evidence` to a detached
`BackendEvidence`. The CLI option is `probe --evidence`. The compact CLI still
returns exactly `asset`, `backend`, `status`, `detail`, `solver` and `tree_sha256`.
Python callers using `dataclasses.asdict()` also see the optional field,
which defaults to `None`. A failed or unavailable probe returns no success
digest or solver at the top level. The extra fields separate these facts.

| Evidence | Meaning |
| --- | --- |
| `entrypoint`, `entrypoint_sha256`, `inspected_tree_sha256` | Selected asset's logical entry, its file digest and the complete scanned tree digest including pins. Separate catalog dependencies are inspected under lease. They are not added to the scene or folded into this tree. Admission failures have no scan. |
| `source_sha256` | Only the actual URDF/SRDF byte digests exposed by the parser or agent and checked against the graph. Null if the producer supplied no verifiable receipt. |
| `parsed_collisions` | All collision rows from the one parse used to build this model, captured before the first builder call. An empty list means the observed builders had no collisions. Null means the records were unavailable, including agent and static visual probes. |
| `stage` | `complete` on success. Otherwise the last operation, such as `admission`, `setup`, `parse`, `build`, `compile`, `readback`, `close`, or an agent's `create`, `reset`, `step`. |
| `scene_compile` | Direct call to `compile_physical_scene()` was `not_called`, `raised` or `returned`. The call inside an agent factory is `unknown`. |
| `reported_solver`, `model_device` | Actual runtime report fields if observed, even when the requested solver does not match or cleanup later fails. |

Each collision row uses zero-based `(group, builder, link, part)` in the parser
output. The group is a builder list name and the link is null for actors.
Names may repeat. A parsed row does not certify its submission to a solver.
`engine_params` preserves zero, finite scalar and vector values, and empty maps.
Missing maps and opaque or non-finite values are null. The builder exposes
the effective values. `parameter_origin` stays `unknown` because this interface
does not identify an authored property, a schema fallback or an MJCF default.
The probe does not reparse an agent or reopen USD to guess the source.

Detailed probes rescan the leased closure even after a rejection. A changed
or missing input invalidates the observation and raises an asset error. These
checks cover operation boundaries. They cannot exclude transient edits during
a call. Keep the report separate from successful recorder uses. See the
[joint R2 checks and reproduction commands](joint-r2.zh-CN.md).

## Experiment records

`ReadObserver` is a callback taking the candidate paths and returning a context
manager over a mapping of absolute paths to positive counts or
`StreamReceipt(bytes_read, sha256, complete_reads=1)`. Install only a trusted
synchronous collector. `RUN_SCHEMA` is the default ordered v1 record and
`STREAM_RUN_SCHEMA` identifies v2 records with complete stream receipts.
See [stream evidence](experiment-evidence.md#optional-complete-streams) for
the precise producer contract and verification limits.

`AssetRecorder(manager=None, *, history=False, read_observer=None)` represents
one consistent collection of inputs.
Lookup, acquisition and inspection alone never count as use. The recorder
compares file graphs before and after a successful operation, rejects changes
within a run and deduplicates equivalent evidence. Operations are recorded as
a set of distinct uses in the original manifest. Enable history for ordered
events and per-resource evidence.

| Call | Evidence |
| --- | --- |
| `load(selection, loader)` | The synchronous `loader(resolved_asset)` completes. This alone supplies no file read evidence. |
| `read(selection, consumer)` | Calls `consumer(reader)` inside the lease. `reader.resource(path=None)` looks up a graph entry. `reader.read_bytes(path=None)` verifies the returned bytes. Both default to the main entry. The reader expires on return. |
| `parse(selection, scene=None)` | MS4 parser result, URDF/SRDF source hashes and observed builder paths where available. |
| `build_environment(factory, *selections)` | Wraps construction and checks live shared Newton scene records against the requested assets. Returns the environment. Closes the newly created environment if post-validation fails. |
| `observe_environment(env, *selections)` | Checks an already constructed environment without taking ownership. File contents are verifiable only at observation time. |
| `environment(factory, *selections)` | Context manager yielding an `EnvironmentSession`. Retains all leases until owner close. Use `.reset(**kwargs)`, `.owner.step(action)` and optional `.checkpoint(visual=exporter)`. |
| `manifest()` and `save(path)` | Detached v1 JSON-compatible record and atomic publication. Saving over a recorded input is refused. |
| `run_record(metadata=None)` and `save_run(path, metadata=None)` | History only. Nested metadata must be finite JSON and passed by keyword. Embeds the same manifest and digest with runtime and topology snapshots, events and a per-file index. |

The `maniskill.asset-experiment/v1` document contains `framework`, `assets`,
`uses` and `manifest_sha256` alongside `schema`. Each asset includes exact identity,
source, license, dependencies, resource details, roles, edges and a tree digest.
Only directly recorded selections appear in `uses`. A dependency alone is not
evidence of a parser read. The checksum covers canonical sorted-key JSON excluding
the checksum itself. It detects accidental changes and carries no signature.

`verify_manifest(path, manager=None, strict_framework=False)` uses the supplied
trusted registry and an offline view of its cache. It never fetches a URL from
the experiment. Check `VerificationReport.ok`, `errors` and `warnings` or call
`require_match()` to raise `ManifestError` on mismatch. Git revision and dirty
state are optional when a checkout cannot be identified. Strict mode compares
available context and rejects a dirty package. Equal unknown revisions cannot
prove equal framework code. Save the runtime report, seed, dependency versions,
solver settings and checkpoint separately.

## Run evidence and visual resources

`verify_run(path, manager=None, *, strict_framework=False, manifest_sha256=None,
run_sha256=None, runtime_config=None)` returns a `VerificationReport`.
Optional digests are expected values from a trusted experiment index.
`runtime_config` compares the last task event. `explain_run` takes the same
options except `runtime_config`, raises `ManifestError` on a mismatch and
returns verified asset identities, event summaries, changes on rebuild and
per-file evidence. CLI commands `verify-run` and `explain-run` use the same
offline checks. See [evidence and lifecycle](experiment-evidence.md).

`ReadObserver` is an optional callable accepting the candidate absolute
paths for one operation. Its context manager yields a mapping from a path
to a positive byte count. Populate it before exiting. Ambiguous paths
are excluded. Only `history=True` accepts this option. A retrospective
observation or a checkpoint never opens an observer window.

`GltfMaterialCache(max_entries=64, max_bytes=67108864)` is a per-consumer
LRU. Use `result = recorder.read("table", cache.load)` or pass a callback
calling `cache.load(reader, "relative/mesh.glb")`. The result is a
`GltfMaterials` with detached `describe()` data and immutable `images`
in source order. These encoded bytes can be passed to the consumer's own
decoder. `nbytes` counts retained JSON and image payload, excluding Python
overhead and references held elsewhere. `clear()` only releases local cache
entries. A hit still requires an active verified graph. The cache key uses
the resolved release, tree digest and logical file path. Hits produce no
new read receipts. See [the visual boundary](vision-integration.md).

## Failure handling

Catch `AssetError` for library failures. `CatalogError` includes `UnknownAssetError`
and `VersionError`. `ResourceError` includes `MissingResourceError`. Other outcomes
include `IntegrityError`, `OfflineError`, `DownloadError`, `CacheBusyError`
and `ManifestError`.
Native parser and user callbacks can raise their own exceptions. Review
diagnostics before explicitly evicting or replacing any catalog entry.
