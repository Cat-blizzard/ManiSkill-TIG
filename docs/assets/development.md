# Asset development log

## 2026-12-12 · Baseline and audit

Verified the local and Linux clones and all worktrees before editing. The local
core head was `6a595cf7`. The Linux core branch initially pointed to `5ec6f7fb`.
Transferred the seven missing commits as objects, left core refs untouched, and
created independent `codex/ms4-assets` worktrees at `6a595cf7`. On the next
read the core branch had advanced to `2fd9715`. Its package diff touched the
Newton simulator, outside the asset module.

Kept the virtual environment and logs in the sibling directory
`ms4-assets-experiments`. Created an independent CPython 3.13.5 venv with private
copies of installed dependencies, excluding the editable package and path hooks.
Verified the import origin, pytest 9.1.1, Ruff 0.15.2, Pyright 1.1.411, Newton
1.8.0, MuJoCo 3.17.0, Warp 1.19.0 and usd-core 26.8. Directed caches to this
experiment and disabled GPU visibility. No dependency or configuration changes.

Enumerated tracked assets and XML references. All 50 distinct robot meshes
exist. The xArm6 OBJ also references its adjacent MTL. Compared the table
Git blob with MS3 and read the provenance records. See [audit](audit.md).

## Stage 1 · Catalog and identity

Implemented explicit registries with deterministic JSON, exact versions, local
root bindings, content-pinned package records, remote declarations and transactional
extensions. Dependencies resolve in deterministic order before file I/O. The
shipped catalog includes the 65 files and uses SHA-256 over sorted path and file
digest pairs. Preserved the three robot UIDs. No unverified license was inferred.

Linux `python -m pytest -q -p no:cacheprovider tests/asset_manager` passed 37 tests
(`logs/01-registry.txt`). Ruff and strict Pyright passed for the package. Checked
all shipped bytes, a 1,200-node dependency chain, ambiguity, missing versions,
cycles, directory changes, malformed JSON, symlink escape and changed or missing
files. The registry alone handles local and packaged paths. Remote acquisition
and discovery of additional referenced files are the next stages.

## Stage 2 · Downloads and cache

Implemented AssetManager.acquire, shared read leases, a per-ID/version exclusive
writer, SHA-256 on every cache hit, atomic file-tree publication and explicit
eviction. Interrupted partials can resume via Range. HTTP 200 restarts, invalid
ranges, stale 416 responses, corruption and mirror failures have independent
tests. ZIP reads use a verified archive and individual member pins. A seed API
accepts a local archive without network access. Cache receipts retain provenance
and omit URL queries.

Linux suite passed 72 tests (`logs/02-seed.txt`), including five spawned workers
issuing ten reads with one GET, an injected rename failure, process exit immediately
before publication, reader vs eviction, offline failures and unsafe ZIPs. Ruff and
strict package types passed. The first upstream URL probe timed out. The alternate
GitHub archive matched the documented 2,446,324 bytes and SHA-256, and all 18
selected members matched the provenance prefixes. Created the opt-in
[example catalog](../../examples/assets/xarm6.json). A separate manager cold
fetch completed in 223 s on this connection. Offline recheck and fully offline
ZIP seeding produced the same tree `b0a2b08de9b314b21ce26b6109d1c5c0299a7765d3e541ff5486959a50f2b2c7`
(`logs/02-xarm-live.txt`, `logs/02-xarm-seed.txt`). No new binaries committed.

Scope is public HTTP(S) files or ZIP archives and private Linux cache roots
supporting flock, fsync and atomic same-filesystem rename. No credential store,
arbitrary repository checkout, mutable refs as integrity pins or cache-wide GC.
An explicit reader lease is needed during concurrent eviction.

## Stage 3 · File dependencies and CPU compatibility

Mapped URDF visuals, collisions, SRDF and explicit package roots. Handled
MJCF include search and compiler directories, OBJ/MTL, textures, GLB/glTF,
PLY headers, Collada images and local USD sublayers, references and payloads.
OpenUSD enumerated the same 5/6/6 layers as the graphs for Panda/ant/humanoid.
MuJoCo selected the same file in the nested include collision test. Added
instance-level extension readers and left physical interpretation of cloth,
materials and volumetric elements to future backends.

Linux asset suite passed 125 tests with two Newton inertia warnings
(`logs/03-integration.txt`). Core CPU regressions separately passed 154 tests,
13 deselected and five warnings (`03-core-loaders.txt`). Ruff and strict
package Pyright passed. On an isolated archive of newer core `c68f8388` with
the asset files copied in, 287 tests passed, 14 deselected and seven warnings
(`03-core-snapshot.txt`). No core merge or shared runtime edits.

Actual default CPU probes are recorded in `03-compile.txt` and `03-agent.txt`.

| Assets | Newton MuJoCo Warp | Newton Steel |
| --- | --- | --- |
| Panda URDF, Empty and PickCube with Panda | compiled, reset and stepped | compiled, reset and stepped |
| SO100 | raw URDF rejects zero effort range, normal Empty agent stepped | raw compiled, Empty step reported dropped contacts or rows |
| xArm6, shipped and external | raw compiled, shipped Empty agent stepped | rejected joint friction |
| table GLB | static visual compiled | static visual compiled |
| MJCF features, cartpole and all three converted USD models | raw compiled | rejected MuJoCo-specific shape parameters |

These results apply to this checkout and stack. No drives, friction or physics
defaults were changed to turn a rejection into a pass. Static and agent probes
have different scopes. Existing negative probes may need updating if support
improves. The graph does not compile geometry, resolve remote USD, USDZ,
UDIM, arbitrary plugins or infer dependencies of unknown binary formats. Local
file graphs are stricter than physics-only imports that can ignore textures.

## Stage 4 · Portable experiments

Implemented explicit successful-load recording, parser and builder evidence,
pre/post file comparisons, per-experiment conflict checks, atomic JSON snapshots
and verification against a trusted registry. The verifier always uses an offline
cache. Versions, content, graph edges, roles, licenses, origin and source revision
are compared. Framework version and source state have a separate strict option.

Linux passed 22 targeted recording tests and 147 tests across the asset suite
(`logs/04-recording.txt`, `logs/04-asset-suite.txt`), plus Ruff and strict
package Pyright. Checked repeated/concurrent saves, failed rename, relocation,
missing files, changed textures and SRDF, version and license drift, tampered
evidence and a cold cache with no HTTP call. Real PickCube factories on both CPU
solvers yielded parser hashes, 19 distinct Panda mesh records, the table GLB and
the correct solver name (`04-record-live.txt`). During development the verifier
correctly warned that the Python package had uncommitted changes.

A callback is a caller-confirmed load. Parser evidence distinguishes deferred
mesh reads. The opt-in environment adapter observes the shared Newton builder
records and requires explicit selections. Observing an already running environment
can only hash its mesh files at observation time. The experiment checksum detects
accidental edits and provides no signature. Runtime settings and inline procedural
geometry still belong in the core runtime report.

## Scale check after stage 4

A synthetic chain exposed repeated validation of every prefix. Added an ID index
and reused a single plan for catalogs with unique IDs. Catalogs with multiple
versions check roots independently and also examine rootless components for cycles.
The same one-off 1,500-node Linux check fell from 1.93 s to 0.0071 s for validation
and 0.056 s to 0.00081 s for all bare-ID lookups. A 10,000-node chain validated
in 0.044 s in this run. These are diagnostic samples, not a performance guarantee.
See `05-registry-before.txt` and `05-registry-after.txt`. All 38 registry tests
passed, including independent conflicting roots and a disjoint cycle.

## Reliability and compatibility follow-up

Enabled read-only offline cache checks, including no directory creation on a
miss. Extended receipt comparisons to parsing roots, dependency selections and
source terms. Mirror changes remain valid for identical bytes. Added missing-file
identity context, stable-file hashing checks, invalid HTTP header and DEFLATE
diagnostics, and protection against saving an experiment over recorded inputs.
URDF package paths can resolve from the catalog root with `package_dir="."`.

Superseding the earlier USDZ limitation, the scanner now checks a self-contained
package as one pinned file. It compares the ZIP directory with OpenUSD, checks
alignment and CRC, then follows reachable layers with local package search only.
The real Panda sample packed five layers and parsed one articulation. There is
no extraction, external fallback, nested package or UDIM expansion. OpenUSD
25.5 exposes ZipFile on Usd and 26.8 exposes it on Sdf. Both were exercised.

The staged tree alone passed all 172 tests on CPython 3.13.5 with the full
runtime. The independent CPython 3.11.13 environment with defusedxml 0.7.1 and
usd-core 25.5 passed 139 tests, with 33 skips for absent physics libraries.
See `logs/05-hardening.txt` and `logs/05-hardening.snapshot`.

## Stage 5 · CLI and runnable examples

Added a JSON command line, pre-download planning, local catalog pinning, cache
operations, loader and backend probes, and real model and PickCube examples.
The CLI reports ordinary failures without prompting. Global options precede
the command. Catalog and manifest outputs guard their known input files.

The exact staged code passed all 180 tests on Linux CPython 3.13.5 with the
Newton and USD extras and two inertia warnings. Coverage 7.18 measured 92%
combined statement and branch coverage of the package. The lightweight Python
3.11.13 plus usd-core 25.5 check passed 144, skipping 36 for missing optional
runtime dependencies. See `logs/05-cli-final.txt` and the accompanying tree
snapshot. Subprocess tests used the public module CLI and example entry points.
Ruff and strict package and example Pyright checks passed. Remaining acceptance
work covers final wheel contents, the newer core, documentation and handoff.

## Stage 5 · Strict checks on the tests

Extended strict Pyright beyond the default package scope. The first explicit
test run exposed untyped fixtures, optional attributes and error-injection
callbacks. Added concrete HTTP responder types, archive members, pytest
fixtures, loader callbacks and optional-value assertions without disabling any
type rule. Strict Pyright reported zero errors or warnings for the entire
`mani_skill` package, the asset examples and all asset tests
(`logs/05-all-runtime-type.txt`). Ruff passed for all 28 scoped Python files.
The typed tests again passed 180 on the full runtime and 144 with 36 optional
skips on CPython 3.11 (`logs/05-typed-tests.txt`).

## Stage 5 · Acceptance and core handoff

The private Linux test environment added Gymnasium 1.3.0 and Torch 2.8.0+cpu
only for regression coverage. No global dependencies, lock files, original
runtime code or package data were changed. Verified the README command blocks,
Python API snippets and Chinese quick start against real data. The README replay
used the verified upstream xArm6 ZIP and the Chinese replay used a warm offline
cache. The independent cold online run is recorded in stage 2.

The built wheel matched all 65 existing asset files and all 19 management files
byte for byte. From outside the checkout a Python 3.11.13 wheel installation with
only defusedxml for XML inspected all built-ins, recorded and strictly verified the
table without importing NumPy, Torch, Warp, Newton, MuJoCo or pxr. The Python 3.13
runtime loaded the installed wheel and executed four parallel Empty worlds for four
steps each. Panda passed both CPU backends. SO100 and xArm6 passed MuJoCo Warp.
All four manifests verified strictly. See `05-wheel-release.txt`,
`05-wheel-runtime.txt`, `05-readme.txt` and `05-apidoc.txt` in the experiment logs.

Checked newer core with Git archives and only the package, examples and tests
copied into each independent snapshot. No merge or change to a core worktree.
With Gymnasium installed, one combined run on `c68f8388` yielded 856 passes and
one failure in the existing lazy import test. The same failure occurred in a clean
core-only archive when this test and the Gymnasium module were collected together.
It passed alone. See [the reproduction](migration.md#reproduce-the-checks),
`05-current-core.txt`, `05-core-control.txt` and `05-core-collection.txt`.

The two-process CPU commands retained every selected case. Results before
adding the final two paired trajectory tests were as follows.

| Snapshot | Main test group | Separate Gymnasium group | Log |
| --- | ---: | ---: | --- |
| Assets on the requested baseline | 851 passed | 3 passed | `05-branch-cpu.txt` |
| Core `c68f8388` plus assets | 855 passed | 3 passed | `05-final-core.txt` |
| Core `1b48a58b` plus assets | 860 passed | 3 passed | `05-recent-core.txt` |

Each main group skipped one CUDA-only case and reported the expected
heterogeneous-world failure. GPU simulation and remote Menagerie tests were
deselected. The new backend factory and shared geometry restrictions in
`1b48a58b` required no changes to production asset code.

Added a paired PickCube comparison across the two CPU backends with seed 137.
After three steps, both scenes were rebuilt and checked through three further
steps. The recorder preserved observations and rewards within `2e-5` absolute
tolerance, and exactly preserved termination, truncation, simulation time and
elapsed steps. The final asset suite passed 182 tests on both this branch and the
`1b48a58b` snapshot with two Newton inertia warnings each. The lightweight stack
passed 144 with 38 optional skips. Coverage measured 92% combined. Ruff and strict
Pyright passed. See `05-accept-assets.txt` and `05-trajectory-core.txt`. This is
limited CPU evidence. The solver-specific rejections in stage 3 remain documented.

All local Markdown references and the scoped file list were checked. See the
[usage guide](README.md), [API contracts](api.md) and [integration sequence](migration.md#suggested-merge-sequence).

## 2026-12-13 · Phase 2 checkpoint review

Read the pinned core and vision commits without changing their refs or working
trees. Reused the original private Linux stack and created `phase2` under the
existing experiment directory. All 182 archived tests passed on `75836858`
with two Newton inertia warnings. See `phase2/logs/00-archived.txt`.

In the disjoint three-way source copy, recorded native PickCube before binding
VisionEnv on CPU with MuJoCo Warp. Two worlds returned 40 by 30 RGB, depth,
segmentation and point clouds. Full and partial resets kept the native scene.
Reconfiguration replaced it. Closing the wrapper closed its task. One Panda
finger file is used by two different links in each world. A deduplicated list
of filenames cannot encode these instances. See `00-vision.txt` and the
[phase 2 plan](phase2-plan.md).

### Phase 2 · Ordered experiment evidence

* Retained the deterministic `maniskill.asset-experiment/v1` format and added
  opt-in history, reader receipts, positive I/O windows, configuration linkage
  and offline `verify-run`. Recorded paths stay logical and portable. Ambiguous
  physical aliases receive no OS read attribution. A retained parser hash
  describes a previous XML read without asserting a second read.
* Linux CPU on the asset checkout, `01-legacy` passed 24 recording tests.
  `01-run` passed 21 cases including real Panda, SO100, xArm6 descriptions,
  offline relocation, duplicate content, concurrent transactions and changed
  inputs. `01-live` built native PickCube in two worlds, saved two events for
  23 files, and matched the live configuration. Ruff and strict Pyright passed.
* Integrity is checked at endpoints. File metadata also catches many replace
  and restore cases. History cannot reconstruct every transient write. The
  I/O observer is optional and consumer-supplied. A positive read count cannot
  prove full-file consumption or a renderer upload. Checksums require external
  pins or trusted storage to establish authenticity.

### Phase 2 · Native session and owner lifetime

* `AssetRecorder.environment` now leases the plan until the native task or
  its owning wrapper closes. `session.reset` records successful full, selected
  and empty resets, differentiating requested rebuilds from scene replacement.
  Failed operations invalidate the session. Earlier successful events remain
  intact. Unknown task options are recorded by name only. File consistency
  is checked before the callback and again inside the commit lock.
* Core `75836858` isolated CPU snapshot, `02-regression` passed 66 tests across
  session, run and legacy recording. Both solvers replayed the same seeded
  fixed action after reconstruction within absolute tolerance 2e-5. A selected
  reset preserved the other world's state exactly. The MJWarp summary test
  verified reported warning switches and changing world-step counts.
* The native constructor closed on an injected episode hook error before
  returning. The recorder closed a returned task with missing scene coverage.
  Test doubles covered wrapper handoff and failure, output leases, cleanup,
  preflight drift and chronology. Scene identity is a current native signal,
  not a general proof that a model was not replaced in place.
* Core remained at `75836858`. Read-only follow-up found the coordinator's
  integration `0d1d53c` and vision `692f08f`, whose new `visual_scene` and
  `binding_generation` also warrant isolated checks alongside the pinned pair.

### Phase 2 · Scoped Linux I/O observations

* Optional `examples.assets.linux_reads` runs only the new QA child under
  `strace`. Bounded marker windows count successful positive read results
  on unique resource paths. Unscoped opens, hashes, loader references and
  mmap are not promoted. The trace is private and temporary.
* `03-trace-smoke` observed 0 and 3,891,588 bytes for a no-op and a real
  table read. Two automated tests cover open-only, seven-byte pread, full
  read and unfinished calls. Ruff and Pyright passed.
* `03-native-window` with core `75836858` and vision `abcf45a5` recorded 22
  distinct resources on build and on rebuild, zero on vision bind and both
  ordinary resets. The sole declaration-only resource is the Panda README.
  XML bytes also match the parser hashes. The callback checkpoint was not
  traced. Byte totals can include repeat reads and do not establish coverage
  of every byte range, specific instances, pixels or device uploads.

### Phase 2 · Native topology and optional visual checkpoints

* Each history-enabled native observation stores a content-addressed builder
  topology. File roles, local parts and world scope are independent. A scene
  clock is captured when publicly available. Empty fields stay unknown.
  A before/after boundary check rejects a moving clock during readback.
* The optional checkpoint exporter consumes a generation-scoped v1 manifest
  and exact leased roots. It validates `ms4.vision.parts/v1` without importing
  the vision package. Fingerprints, file roles, world scope, segmentation,
  texture and UV declarations are checked against the live report. The visual
  exporter owns the decoded attribution. No display metadata is interpreted
  as a contact material, a sampled pixel or a device upload.
* Core `75836858` and vision `9c3d1ba`, `04-visual` and `04-combined`. Two
  worlds exported 27 parts, 11 unique mesh fingerprints, 20 textured parts
  per generation. Four finger occurrences shared one file with two labels.
  All 62 combined tests passed. Latest vision `d7fd0eb` passed 45 asset and
  vision cases in `04-vision-latest` including both lease ownership tests.
* Integration `30ed875`, archive with only the four unchanged phase-one
  asset directories replaced. An initial test made a substring assertion
  against the JSON after adding `observation_clock`. It now checks the exact
  configuration field. `04-integration-b` passed 28 CPU cases, 2 GPU cases
  deselected. 35 quick tests and strict Pyright passed. Local scene generation
  starts at zero. The coordinator clock and visual binding start at one.
  Archived `abcf45a5` lacks a public visual origin contract and cannot provide
  the same per-part evidence.

### Phase 2 · Source visual materials

* Shared the existing glTF and GLB header and local URI readers. Added a
  bounded, opt-in `GltfMaterialCache` of encoded image bytes and source
  primitive/material descriptors. It preserves indexed UV accessors and core
  texture slots, with content-aware invalidation under a live verified reader.
  A cache hit adds no file-read receipt. No global or device cache is created.
* The table exposes 4 mesh primitives, 2 authored materials and 3 embedded
  images. Panda's finger has 2 primitive assignments in a single source mesh
  with no embedded images. All 11 local GLBs on the two assets were read.
  These data describe source definitions only. They do not prove visual use
  of individual images after compilation, PBR extension behavior or physical
  coefficients. The [glTF 2.0 specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)
  defines linear units after applying node transforms.
* 39 tests passed for resource graphs and materials, including malformed
  buffers, unambiguous paths, external images, multithreaded reuse and
  bounded eviction. Strict Pyright and Ruff passed.

### Phase 2 · PickCube replay and negative control

* `examples.assets.reproduce_pickcube` creates separate Python processes,
  output roots, private cache locations and physically independent package
  files. The second process verifies the first experiment offline before
  building. The parent compares runtime, action, state, channels, resource
  coverage and both manifests. A private duplicate of `table.glb` gets a
  last-byte flip. Both the expected and actual hashes must appear in the
  diagnostic. Verification of saved results is read-only.
* `06-native-test` on core `75836858` passed with no vision dependency,
  including duplicate output and altered sample rejection. `06-joint`
  (MJWarp plus `d7fd0eb`) and `06-archived-steel` (Steel plus `abcf45a5`)
  each reproduced all 45 arrays exactly with tracing. Both runs observed
  positive reads of 22 files on build and rebuild. Preflight inspection is
  separate. Unavailable archived part evidence remains null.
* `06-integration` used coordinator `0adc296` with only the four asset
  directories overlaid. Steel vision replay passed and the coordinator's
  recording tests passed 3 CPU cases with 2 GPU cases deselected. Ruff
  and Pyright passed. This is same-host relocation. No second host or GPU
  portability is claimed. See [the reproduction guide](reproduce.md).

### Phase 2 · Cache lifecycle and measured cost

* Concurrent ZIP, repair and abrupt exit tests use real spawned clients,
  loopback HTTP, 33 files and a cold read-only cache. The new optional
  `wait=False` on exact-version eviction reports `CacheBusyError` instead of
  waiting on the caller's lease. Cache and CLI suite `07-process` passed 56
  tests. `07-interleave` covered 9,036 verified file comparisons in three
  rounds. An initial external stress driver exceeded the Linux socket name
  limit in a long TMPDIR. It passed with the existing shorter private path.
* Profiling motivated one resolved root per scan and same-handle size and
  digest checks. Alias swaps remain detectable. The `07-paired-final`
  1,002-file comparison against `e5f78bb` found identical records and median
  recording time changed from 895.73 to 526.02 ms. Standalone probes for
  4,098 files and 12-cycle native, manifest and history process peaks are
  in [the reliability report](phase2-reliability.md).
* Added a portable local assembly test with a surface OBJ and MTL,
  tetrahedral sidecar and physical parameter JSON. A missing custom resolver
  or a parameter change fails verification after relocation. Only actual
  reads are marked verified. No numerical solver support is implied.
* Ruff and strict Pyright passed. No public configuration or dependencies
  changed. All probes used private files and CPU only.
* Core `75836858` and archived vision `abcf45a5` with the asset additions
  passed 260 cases in `07-combined`. One optional provenance API was
  absent and two known xArm inertia correction warnings were retained.

### Phase 2 · Independent QA sources and runtime binding

* The new QA archive helper uses trusted local commits, prevents writes
  under existing worktrees and exports the effective source revisions.
  Test fixtures include dirty files and stale paths in the base. Git 2.34
  here lacks `worktree list -z`. The helper reads its supported porcelain
  listing. A changed package source fails before or after capture.
* `08-qa-script` passed the archive and standalone relocation tests.
  After tightening the JSON types, `08-type2` passed the archive test
  and strict Pyright. Ruff passed.
* `08-matrix` on core `75836858` exercised 26 combinations with 12 raw
  compiles, 4 controlled steps and 10 explicit backend failures. A new
  private cache reused the pinned xArm6 v0.1.1 ZIP offline. Six saved v1
  manifests verified with expected framework provenance warnings.
* `08-coordinator` on `e1d83c8` passed 49 CPU cases including component
  isolation. The optional newer visual origin API was absent. Four GPU
  cases were deselected. No branch merges were made.

### Phase 2 · Auditable offline queries

* `explain_run` and `explain-run` summarize only a verified document. They
  join the actual requests, runtime summaries, roles and resource index.
  For each replacement they compare the previous build in the same session,
  distinguishing topology, role and positive I/O changes. Two interleaved
  sessions correctly reported a new collision file role in one and unchanged
  topology in the other. Rechecks on the saved `06-joint` capture matched
  22 unique paths in both read windows and 27 visual parts per checkpoint.
* The PickCube index now checks the compiled backend, action layout, all
  elapsed-step arrays, stable native builder topology and exact private
  one-byte mutation even when an edited index has a recomputed checksum.
  The CLI, run, session and reproduction group `10-qa2` passed 56 cases
  with one unavailable iteration-monitor case on the asset base. Strict
  Pyright and Ruff passed. The older v1 format remains unchanged.
* [Run evidence](experiment-evidence.md), [API](api.md), the [Chinese
  quickstart](quickstart.zh-CN.md) and [migration notes](migration.md)
  now cover this opt-in path.

### Phase 2 · Guard reads after a failed solve

* In `13-boundary` on coordinator `14a5eb7` and vision `6c615fd` a CPU
  step was deliberately interrupted just after the first real solve in a
  new private process. A configuration was still readable. Ordered history
  rejected the observation while the v1-only path accepted it. This
  reproduced on both MJWarp and Steel. The new clock-change test also
  failed on the v1-only path before the fix.
* Read the existing public observation clock for both modes whenever
  provided. No v1 fields, core code, solver settings or default task
  behavior changed. Document recovery before recording and retain an
  explicit unsupported boundary on older cores.
* `13-retry` passed 39 CPU session, interruption and observation tests
  with four GPU deselections. Both independent fault probes rejected
  both modes and recorded exactly one good observation following restore.
  A second fault followed by a full rebuild also passed. Ruff, the
  two clock-change cases and strict Pyright passed. The [vision integration
  review](vision-integration.md) covers lifecycle and producer interfaces.

### Phase 2 · Independent digest checks and negative cases

* `14-cross-world` compared native two-world PickCube with four-world
  installed-wheel captures. On each backend the v1 asset manifests were
  byte-equivalent. Runtime settings and run digests differed. Passing the
  other runtime diagnosed `num_envs` and additional configuration fields.
  Supplying the wrong run pin also failed.
* Added a simulator-free two-world/four-world test, 14 invalid lifecycle
  and clock variants with recalculated outer digests, and 6 malformed mesh
  descriptors with recalculated decoded keys. All 21 targeted cases passed.
  `15-types2` and Ruff passed. The package and examples remain at `7fa8512`.
* `14-current` on `14a5eb7` with `6c615fd` passed all 267 then-current
  asset tests with two prior inertia warnings. Main-process branch-aware
  coverage measured 2,785/2,959 lines and 990/1,140 branches. Both visual
  backend runs reproduced 45 arrays exactly. On the archived pair the
  Steel run also reproduced 45 arrays. The native two-world run reproduced
  21 arrays. `14-cross-runtime` verified all ten task/robot records with
  the minimal Python 3.11 wheel and an empty cache.

### Phase 2 · Delivery acceptance on 2026-12-13

* Source `7fa8512`, final tests `ed01a11`. The [handoff](phase2-handoff.zh-CN.md)
  records the four source combinations and command lines. At final review
  the specified core remained `75836858`. Coordinator `14a5eb7` and vision
  `6c615fd` were rechecked in independent source archives. No shared code,
  installation or cache change was needed.
* `15-final-joint` passed 371 CPU asset, coordinator and vision cases with
  21 deselections. Running the same 288 asset cases alone passed all 288.
  On the archived pair `15-pinned` passed 285 with 3 unavailable interfaces.
  `15-lib` passed 284 with 4 conditional skips on the independent branch.
  The minimal Python 3.11 environment passed 239 with 49 conditional skips.
  Strict Pyright, Ruff and diff checks passed. No GPU or Menagerie run.
* `14-archived` passed 990 cases with 4 skips, 91 deselections and the
  upstream heterogeneous-world expected failure. Three Gymnasium tests
  passed separately. `12-joint-full` on the prior coordinator pair passed
  1,028 plus 3 Gymnasium cases with one skip and the same expected failure.
  These counts overlap. Do not sum them as independent test cases.
* `14-core` repeated the initial 26 probes with identical trees, statuses
  and diagnostics. `14-matrix-repeat` independently compared 26 probes
  with the archive and 24 without it. `14-asset` also established identical
  wheel bytes across two builds. Both tested wheels contain all 27 module
  files and 65 package resources. An offline minimal install and four-world
  runtime installs verified paths, solver, teardown and rebuilds.
* `15-docs` executed the guide and the portable stress and paired drivers.
  `15-proof` rechecked a staging evidence package, including all 27 stored
  run records with the pinned external ZIP. With no simulation packages,
  26 records checked without that ZIP. Shared assets and private third-party
  archives are excluded from the evidence package. Data are for internal
  verification. Separate hardware and GPU reproducibility remain untested.

## 2026-12-13 · Joint R2

* The frozen `75836858` Steel rejection for the converted Panda remains in
  the archived matrix. On joint `e849b804` the old assertion failed because
  the actual solver compiled. `23fb3930` now requires that success.
* `25e7275c` adds opt-in diagnostics for input digests, observed collision
  parameters, verified description bytes and the real compile boundary.
  Two clean processes returned 11 identical detailed probes despite distinct
  independent USD schema observations. Both explicit Newton margins, including
  zero, and the MJCF case still failed at the Steel builder.
* `0974c5d2` rejects swapped visual labels and incorrect primitive kinds.
  Eight archived PickCube runs still verified. The changes are confined to
  the existing rigid visual join, independent of Core's work on freezing
  provenance at compilation.
* The joint snapshot passed 302 scoped CPU cases with two existing xArm6
  warnings. See the [R2 report and QA commands](joint-r2.zh-CN.md).

## 2026-12-16 · Joint R3

* The public base was `5c8284c3`. `bdfd0840` tightened same-repository
  imports and the read-only integrity gate. `efd4e5f2` split staging from
  publication and `0681e581` bounded network work, lock waits and retries.
* `1f7a25e9` kept new cache files private and added explicit result sharing.
  `2db4ed0d` added opt-in verification of complete Trimesh streams.
  `5adc9fa4` made killed seed copies recoverable by exact key and added
  graceful HTTP worker exit.
* The CPU suite passed 398 tests, including 381 asset cases. The installed
  wheel passed the same 61 focused tests under Python 3.11 and 3.13.
  See [R3 evidence, reproduction and limitations](joint-r3.zh-CN.md).
