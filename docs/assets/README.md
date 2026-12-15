# ManiSkill 4 assets on Linux

Use `mani_skill.asset_manager` to inspect an asset before a run, bring a verified
copy online, or check the inputs of a recorded experiment offline. Importing the
module leaves task registration, simulation defaults and the filesystem alone.
Existing tasks keep their original paths and behavior.

[中文使用和交接](quickstart.zh-CN.md) · [Python API and formats](api.md) ·
[Migration and integration](migration.md) · [Audit](audit.md) ·
[Development log](development.md) · [Acceptance](acceptance.md)

## Integration and reproduction

For a new recorded run start with [the PickCube example](reproduce.md).
It runs in two processes, checks a relocated package and corrupts one private
copy to exercise diagnosis. Use `--vision` with the integrated checkout.
No application changes are required for unrecorded runs.

For an end-to-end recording with a live sensor rig, see
[PickCube with cameras and verified assets](../ms4-validation/integration.md).

[Run format and evidence](experiment-evidence.md) ·
[Vision and proposed interfaces](vision-integration.md) ·
[Cache and performance data](phase2-reliability.md) ·
[Phase 2 handoff in Chinese](phase2-handoff.zh-CN.md) ·
[R3 cache and read verification in Chinese](joint-r3.zh-CN.md)

## First checks

Run from this checkout with a Linux Python 3.11+ environment for the project.
Registry and HTTP cache operations use the standard library. XML inspection uses
the existing `defusedxml` dependency. USD inspection also needs the project's
`usd` extra. Parser and solver examples use the normal MS4 runtime with the
appropriate extras, including `newton` for the CPU examples. No new entry point
or install-time hook is required.

```bash
out=$(mktemp -d)
python -m mani_skill.asset_manager list
python -m mani_skill.asset_manager plan panda table
python -m mani_skill.asset_manager --offline inspect panda table > "$out/graphs.json"
```

`plan` returns the exact dependency order, declared sources, terms and digests
without opening model files or downloading anything. `fetch` checks the declared
files and returns paths. `inspect` additionally follows references. A shipped
asset uses a content version over all its pinned files, including any provenance
and license files.

| ID | Entry point | Pinned files | Files reachable from entry |
| --- | --- | ---: | ---: |
| `panda` | `robots/panda/panda_v2.urdf` | 22 | 21 |
| `so100` | `robots/so100/so100.urdf` | 23 | 20 |
| `xarm6_nogripper` | `robots/xarm6/xarm6_nogripper.urdf` | 19 | 16 |
| `table` | `table.glb` | 1 | 1 |

The table is the **visual** used in PickCube. The task creates the collision box,
ground, cube and goal in Python. See the [audit](audit.md#source-evidence) for
the source of each subset. Unknown license or redistribution fields are `null`.
Review the source terms before distributing files.

## Record a model or a running task

```bash
python -m mani_skill.asset_manager record panda so100 xarm6_nogripper -o "$out/robots.json"
python -m mani_skill.asset_manager verify "$out/robots.json"
python -m examples.assets.record_pickcube --backend newton.mj_warp --out "$out/pick"
python -m mani_skill.asset_manager verify "$out/pick/assets.json" --strict-framework
```

Run the strict command from the same clean package revision. It also treats a
different framework version, commit or dirty package as an error. Normal
verification reports those differences as warnings. Both modes check asset
versions, sources, pins, actual bytes, dependency edges and recorded load evidence
offline. A failing comparison returns a nonzero status.

`record` calls the existing model parsers. Some builders open meshes later.
[The PickCube example](../../examples/assets/record_pickcube.py) wraps environment
construction, checks the reported XML digests and builder files, then resets and
steps the live task. It saves `assets.json` next to `runtime.json`. The latter
contains the seed, runtime report and manifest digest. Keep both with the results.

```python
from pathlib import Path
from mani_skill.asset_manager import AssetManager, AssetRecorder, verify_manifest

manager = AssetManager()
recorder = AssetRecorder(manager)
parsed = recorder.parse("panda")
assert parsed.data["articulation_builders"]
target = Path("run/assets.json")
recorder.save(target)
verify_manifest(target, manager).require_match()
```

## Pin a local model

Choose an ID and a version for the exact local input. Here `fixture` is a local
label for a test file in this checkout. Use the same root when moving the tree to
a second machine, or rebind the new location with `--local-root`.

```bash
src=tests/assets/mjcf
python -m mani_skill.asset_manager --local-root "$src" pin lab/features@fixture features.xml \
  --kind model -o "$out/catalog.json"
python -m mani_skill.asset_manager --local-root "$src" --catalog "$out/catalog.json" \
  record lab/features@fixture -o "$out/features.json"
python -m mani_skill.asset_manager --local-root "$src" --catalog "$out/catalog.json" \
  verify "$out/features.json"
```

If the model refers to siblings, bind their common parent and pass the entry
relative to it. URDF `--package-dir .` anchors package paths at that parent.
[The local model example](../../examples/assets/local_model.py) demonstrates the
same workflow with the Python API.

## Download once and reuse offline

The opt-in [xArm6 catalog](../../examples/assets/xarm6.json) selects 18 files
from the upstream v0.1.1 archive. The shipped MS4 subset has edits and a separate
identity. The catalog records the original revision, license, archive SHA-256
and every selected file digest. No download takes place during import or listing.

```bash
export MS_ASSET_CACHE="$out/cache"
catalog=examples/assets/xarm6.json
id=ms3/xarm6_nogripper@v0.1.1
python -m mani_skill.asset_manager --catalog "$catalog" plan "$id"
python -m mani_skill.asset_manager --catalog "$catalog" fetch "$id"
python -m mani_skill.asset_manager --catalog "$catalog" --offline inspect "$id" > "$out/xarm.json"
python -m mani_skill.asset_manager --catalog "$catalog" cache-check "$id"
```

If a matching ZIP is available on an offline machine, import it with
`python -m mani_skill.asset_manager --catalog "$catalog" --offline seed "$id" "$archive"`.
A missing, truncated or changed archive fails validation. To release space, use
`python -m mani_skill.asset_manager --catalog "$catalog" evict "$id"`.
Eviction requires an exact `id@version` and affects only its managed tree and
partials. Never point the managed cache at a directory you maintain by hand.

## Check a specific backend

```bash
python -m mani_skill.asset_manager probe panda table --backend newton.mj_warp
python -m mani_skill.asset_manager probe panda --agent --backend newton.steel
```

The first command compiles two separate CPU scenes. A mesh-only entry is a
static visual. Agent mode runs the registered robot with its normal controller
in `Empty-v1` for one step. A compile result covers only that operation and
solver. Consult [the measured results and limitations](migration.md#cpu-evidence)
before interpreting them as task support.

Add `--evidence` for scanned hashes, parser receipts, collision settings and
the actual compile boundary, including on rejection. See the
[probe fields](api.md#probe-diagnostics) and [joint R2 matrix](joint-r2.zh-CN.md).

Use `python -m mani_skill.asset_manager --help` or append `--help` after a
subcommand. Put global options before the subcommand. The CLI writes JSON
results to stdout and diagnostics to stderr. Exit 0 means success, 1 indicates
a failed operation or comparison, and 2 indicates invalid command syntax.
