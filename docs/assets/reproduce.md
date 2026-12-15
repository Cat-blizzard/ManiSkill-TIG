# PickCube reproduction on Linux

Use the same CPU environment as the framework. Start from a source tree
with the asset additions. No GPU, network download or Gymnasium is required.
The output directory must not exist. The examples and QA commands are
source-tree tools. Installed wheels include the library and the JSON CLI.

```bash
base=$(mktemp -d)
python -m examples.assets.reproduce_pickcube --out "$base/native"
python -m examples.assets.reproduce_pickcube --verify --out "$base/native"
python -m mani_skill.asset_manager verify-run "$base/native/original/run.json"
```

For a joint tree with VisionEnv, add `--vision`. For positive Linux reads add
`--trace-reads` when `strace` and permission to trace a new child are available.
No parent process or unrelated experiment is attached. Tracing is optional,
affects timing, and should be disabled when benchmarking.

```bash
python -m examples.assets.reproduce_pickcube --out "$base/visual" \
  --backend newton.steel --vision --trace-reads
python -m examples.assets.reproduce_pickcube --verify --out "$base/visual"
```

### Verify complete Trimesh reads

For the integrated checkout, use a distinct experiment to capture bytes
returned by Trimesh. The two tracing flags are mutually exclusive. Use the
same seed, task and backend when comparing their independent reports.

```bash
python -m examples.assets.reproduce_pickcube --out "$base/mesh" \
  --backend newton.mj_warp --vision --trace-mesh-reads
python -m examples.assets.reproduce_pickcube --verify --out "$base/mesh"
python -m mani_skill.asset_manager explain-run "$base/mesh/original/run.json"
```

In each isolated child this observer installs a temporary module-local
`open` binding in `trimesh.exchange.load`. It observes binary `read()`
returns on matching handles in the calling thread. It restores the binding
and methods on exit, including exceptions. It requires no changes to Core,
the installed Trimesh files or the process-wide builtin. Use only in a
dedicated synchronous QA process. Other decoders, custom openers, other
threads, memory maps and `readinto` are outside this observer. An installed
custom opener or a concurrent observation window is rejected. A different
Trimesh version may change where reads occur. Check `stream_windows` and
`unknown_reads` in `comparison.json` before interpreting coverage.
[Complete stream receipts](experiment-evidence.md#optional-complete-streams)
require the v2 run verifier. Preflight remains separate.

## Assemble an independent source tree

Start in the asset worktree. Use locally available trusted Git commits and
a fresh path outside any worktree. No fetch, merge, worktree modification
or package installation is performed. The default base is the requested
core `75836858`. Without `--vision` the base's own vision files are retained,
if present. `--assets` defaults to HEAD. Replacing components removes stale
files **only from the archive selection**. The four asset directories and,
when selected, five vision directories are read from committed objects.

```bash
qa=$(mktemp -d)
python -m examples.assets.qa_snapshot --out "$qa/src" \
  --base 5c8284c37463d1395c735dcede100c0eebc04188 --assets HEAD
cd "$qa/src"
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=""
python -m pytest -q -m 'not gpu_sim and not menagerie' tests/asset_manager
python -m examples.assets.reproduce_pickcube --out "$qa/result" --vision
python -m examples.assets.reproduce_pickcube --out "$qa/result" --verify
```

For a coordinator revision, use `--base COMMIT`. The completed tree has
an `ms4-asset-snapshot.json` index. Both captures check the package Python
file digest before and after construction and export it alongside the three
revision fields in `metadata.source_context`. The hash uses sorted relative
paths, a NUL separator and binary file SHA-256 digests, excluding the package
assets directory. This is a separate check of source code. It establishes
neither the authorship of the index nor which modules ran. Unindexed runs
still compare their package Python digests and leave `revisions` null.

## What runs

1. Inspect Panda and table and save a separate preflight record. This reports
   original glTF primitive material indices, UV sets and encoded image digests.
   Its intentional reads do not contribute to environment evidence.
2. Create native PickCube with two CPU worlds, state observation and
   `pd_joint_delta_pos`. Record actual simulator and builder configuration.
   Optionally bind one 40 × 30 front RGB-D, segmentation and point cloud
   camera through VisionEnv. The wrapper takes responsibility for closing
   the task. Leases remain active through close.
3. Set both worlds with seed 137 by default. Step once with a float32 array
   of 0.025. Reset only world 1 with seed 138. Check the other world. Reset
   both worlds and recreate the scene with the original seed. Repeat the
   same action. Read the active visual binding on both generations when
   the public parts API exists.
4. Launch a fresh interpreter in another directory with a distinct copy
   of `mani_skill`. Require that import resolves there. Verify the first
   run offline before constructing the second scene. The source and replay
   share the same interpreter installation and host. This exercises path
   relocation, not cross-machine numerical portability.
5. Recheck the first run against the duplicate's package root. Flip one
   byte at the end of its private `table.glb`. Require a diagnostic with both
   SHA-256 values, verify the untouched source and release the private copy.
   Publish `comparison.json` last. A failed experiment leaves no completion
   index. A later `--verify` rechecks saved records and samples read-only.

## Evidence and limits

Each of `original/` and `relocated/` contains `preflight.json`, `assets.json`
(the legacy v1 manifest), `run.json` and `samples.npz`. The run pins the
preflight and sample file and embeds the same v1 manifest. The comparison
pins both runs, including their different replay roles. Array checks use
exact integer equality and float absolute tolerance 2e-5 with zero relative
tolerance. The report also gives exact equality and the maximum absolute
difference in states. Matching arrays are evidence for this CPU case only.

The comparison requires the same asset trees, references, event order,
compiled runtime and per-event resource coverage. It allows the core's
checkout `source` and the framework Git context to differ for a package copy.
OS read counts can differ with buffering. Trace windows track the factory,
wrapper construction and resets. Checkpoints, preflight, actions and integrity
scans do not contribute new OS observations. A null window means unobserved.
An empty array means no positive read of an unambiguous known path was
observed. Neither proves the absence of memory-mapped or cached access.

The archived vision interface at `abcf45a5` predates the integrated source
correspondence. Use the joint checkout above for the current asset acceptance
suite. When `visual_scene` is exposed, the sample requires the
`ms4.vision.parts/v1` exporter and checks the compiled parts against the
captured topology. No individual pixel, physical material or original face assignment
is inferred from a source digest. Keep the test data private where applicable.
