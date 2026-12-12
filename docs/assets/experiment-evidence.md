# Reproducible asset records

Use an immutable catalog and one recorder per experiment. The minimal record
is `maniskill.asset-experiment/v1`. Its `uses` are distinct successful
operations and its `assets` include the exact dependency closure. The
opt-in `maniskill.asset-run/v1` embeds this unchanged document, including
its own `manifest_sha256`, with an ordered history and runtime evidence.
A successful verifier checks content and internal consistency. Keep the
expected run digest in a separately trusted experiment index to detect
replacement of the whole record.

## Record a session

```python
from pathlib import Path
from mani_skill.asset_manager import AssetCache, AssetManager, AssetRecorder
from mani_skill.asset_manager import explain_run, verify_run
from mani_skill.envs import make

def task():
    return make("PickCube-v1", num_envs=2, physics_backend="newton.steel:cpu")

manager = AssetManager(cache=AssetCache(offline=True))
r = AssetRecorder(manager, history=True)
with r.environment(task, "panda", "table") as session:
    session.reset(seed=137)
    session.owner.step(None)
    session.checkpoint()
    session.reset(seed=138, env_idx=[1])
    session.reset(seed=137, reconfigure=True)
    live = session.owner.get_runtime_config()

path = Path("experiment/run.json")
r.save_run(path, metadata={"trial": "reference"})
report = verify_run(path, manager, runtime_config=live)
report.require_match()
summary = explain_run(path, manager)
for event in summary["events"]:
    if event["rebuild"] is not None:
        print(event["generation"], event["rebuild"])
```

`session.native` is the original task. Before binding, `session.owner` is
that task. Transfer ownership exactly once via `session.bind(factory)`.
The wrapper must expose the original `.env` and release it on `.close()`.
The session closes the native environment on binding failure unless the
wrapper takes ownership even on failure. Only in that case pass
`owns_on_entry=True`. For current VisionEnv prefer `close_on_init_error=False`
and the default session policy. See [vision integration](vision-integration.md).

The factory cleans up any partial construction before it returns. A returned
environment is closed if recording fails. A failed session operation invalidates
the session. The context holds remote leases through close, including on
exceptions. Earlier successful observations remain exportable. Close success
is recorded separately by the PickCube example after checking the native
task. The recorder never fabricates a receipt for a failed operation.

### Interrupted steps

Where the native task exposes `get_observation_clock()`, **both** recorder
modes read it before and after scene readback. A configuration may still
be accessible after an interrupted solve. The public clock can reject the
observation and no event is published. Recording history remains optional.

Steps are issued directly on the current owner. If the step fails, restore
a known-good episode snapshot on the owner or perform a supported full
`session.reset(reconfigure=True)` **before** attempting a checkpoint. The
owner must complete recovery first. A failing session checkpoint invalidates
that session. A failed independent `observe_environment` leaves the caller's
environment under the caller's control. Older cores without the public clock
have no equivalent observation-boundary receipt.

## Interpret the evidence

| Question | Verified fields | Scope |
| --- | --- | --- |
| What was requested? | `events[i].requests[].requested` | Exact input spelling. A bare ID requires an unambiguous registry at request time. |
| Which release? | `requests[].resolved` and `manifest.assets` | A canonical `id@version`, source, terms, dependency pins and tree digest. A version label alone is insufficient. |
| Which files are in scope? | `resources` joined by `(asset,path)` | Exact SHA-256, discovery classification and zero-based event indexes. File roles and edges are in the embedded manifest. |
| Did the model reference a file? | `builder_at`, `topology_sha256` | Retained path and role. A procedural box can have no file. |
| Were the bytes verified? | `reader_at` or `parser_report_at` | A scoped reader returned a complete matching byte string, or the parser reported the original URDF/SRDF digest. A retained parser report at a later checkpoint supplies no new I/O timing. |
| Was there actual I/O? | `io_at`, `observed_reads` | Positive reads in an explicit window. Counts may include partial and repeated reads. |
| Which runtime? | `runtime_sha256` → `runtime_configs` | Full observed settings including requested backend, selected backend, compiled implementation and device where provided. |
| What changed on rebuild? | `details.session`, `generation`, `scene_changed` and `explain_run` | Native scene object replacement, builder role changes and separately observed I/O sets. Ordinary reset and scene replacement remain distinct. |
| Was a frame produced? | Sample hashes and clocks in the [PickCube example](reproduce.md) | Visual part data alone never proves per-pixel sampling. |

`discovery` is `entrypoint`, `dependency` (a referenced child) or `declared`
(a catalog-only pin). It is independent of `read`. The latter is
`verified_bytes` if complete byte receipts or checked XML parser evidence
exist, `positive_io` for positive observed reads alone, and `unknown` otherwise.
Only files in a checked graph have rows. Untracked files elsewhere on disk
carry no evidence. Graph discovery, downloads, cache checks, integrity passes
and preflight asset inspection are outside task read windows.

`null` in `observed_reads` means no window was observed. An empty array
means the active observer saw no eligible positive read. A Linux read on a
path with more than one logical candidate is excluded. Two distinct paths
with equal bytes keep separate identities. Builder aliases are accepted
only where the origin can be matched. Portable output does not use inode
numbers as IDs. OS access, retained XML and consumer reads are independent.
None distinguishes a cached decode, a memory map, a GPU upload or a visible
pixel by itself. Custom observers are trusted, synchronous components.

## Integrity and order

1. Acquire the exact dependency plan in a stable lock order. Verify pinned
   files, inspect declared and indirect resources and check prior uses of
   these IDs. Versions cannot change inside one recorder.
2. For history, snapshot private file stamps (device, inode, size, mtime and
   ctime) before invoking the consumer. Observe only the scoped operation.
   A checkpoint or a retrospective `observe_environment` opens no read window.
3. Read back parser, builder and runtime data. Re-scan and compare complete
   graphs and stamps. Only then commit a successful event. Concurrent calls
   on one recorder are numbered in **commit** order. Operate a particular
   environment from a single owner. Serialize asynchronous consumers before
   leaving their scope.
4. `matched_endpoints` reports checks at these boundaries. A write followed
   by restoration can be detected via stamps. These checks provide no
   continuous filesystem audit or defense against arbitrary concurrent
   filesystem manipulation. Use immutable pins and read-only releases.
5. A session ID is the index of its build event. Generation starts at zero.
   Resets record user-provided seeds, world selection, scope and requested
   reconfiguration. Additional task options retain their names only. Record
   their values and action/state data in the experiment if needed. An
   optional public observation clock supplies independent generation,
   simulation time and per-world elapsed steps. Missing clocks remain null.
6. `topologies` and `runtime_configs` deduplicate exact snapshots by hash.
   A visual checkpoint can carry its own **generation-scoped** manifest
   digest based on this session's build and current observation. Verification
   reconstructs that subset. Other sessions and callbacks can change the
   enclosing manifest digest.

## Verify elsewhere

```bash
python -m mani_skill.asset_manager verify-run experiment/run.json
python -m mani_skill.asset_manager explain-run experiment/run.json > explanation.json
python -m mani_skill.asset_manager verify-run experiment/run.json \
  --manifest-sha256 "$EXPECTED_MANIFEST" --run-sha256 "$EXPECTED_RUN"
```

Rebind a local tree with `--catalog CATALOG --local-root ROOT` **before**
the subcommand. Preseed remote releases with their full managed cache or
the pinned ZIP. Preserve the dependency resolvers used at capture. Neither
verifier downloads or trusts URLs supplied by the run. Verification compares
asset identities, pins, references, working graph, terms, operation links,
configuration, topology and visual evidence. `strict_framework=True`
promotes framework provenance warnings to errors. A wheel or archive can
lack Git context. A caller-provided `runtime_config` must match the last
environment event exactly, including context. Compare portable projections
explicitly when allowing a changed checkout.

`explain_run` verifies once and reports event indexes, requests, runtime
summaries, resource roles, discovery and reads. Each rebuild compares
against the previous successful **build of that session**, even with
interleaved experiments. `builder_added` and `builder_removed` retain file
role. `topology_changed` also detects multiplicity or world changes.
`positive_io` is null without two windows. Otherwise it separates paths
observed in both, earlier only and later only. A missing later read
cannot establish that the new scene stopped using the resource.

Hashes cover sorted compact JSON with finite numbers and the respective
checksum field omitted. Duplicate keys are rejected. A digest identifies a
record, without authenticating its author. Treat runtime, experiment metadata,
catalog terms and optional observer output as potentially sensitive. Store no
credentials in these fields. Sign or otherwise protect your external index.
Never infer equivalence of model behavior from equivalent asset trees alone.
