# Asset audit before implementation

Reviewed 2026-12-12 at `6a595cf7`. Paths below refer to this branch unless an
upstream revision is specified.

## Existing contracts

* `mani_skill/__init__.py` defines package version 4.0.0, `PACKAGE_DIR`,
  `PACKAGE_ASSET_DIR` and the non-package roots `ASSET_DIR` and `DEMO_DIR`.
  `MS_ASSET_DIR` selects their parent, defaulting to `~/.maniskill`. They end in
  `data` and `demos`. Retain these constants and keep the managed cache separate
  from user data. Keep the data-only directory out of the Python implementation.
* The 65 tracked files under `mani_skill/assets` include 22 Panda, 23 SO100,
  19 xArm6 files and `table.glb`. The three robot classes resolve absolute paths
  via `PACKAGE_ASSET_DIR`. `agents/base_agent.py` prefers URDF, then MJCF, then
  USD. `envs/runtime.py` already publishes the URDF loader's byte digests as
  `robot_description_sha256`. These are valuable evidence of what the parser read.
* `envs/tasks/pick_cube.py` uses the GLB as a visual, adds a separate box
  collision and constructs the ground, cube and goal in code. A GLB digest
  cannot identify those dimensions, poses, materials or a solver configuration.
  Keep the framework and runtime metadata alongside an experiment manifest.
* `sim/core/loaders/urdf.py` accepts an explicit SRDF or finds an adjacent file
  with the same stem. It removes `package://` and `file://`, then joins relative
  file names to the explicit package root or the URDF directory. It hashes the
  actual XML bytes. Builders may defer mesh reads. Check closure before a load
  and include the build in the recorded operation where possible.
* `sim/core/loaders/mjcf.py` uses MuJoCo MjSpec, removes sensors and compiles
  includes and mesh data. Its visual path can fall back to inline vertices.
  It warns about textures. Use source dependencies even when compilation inlines
  them. Do not implement a second physics compiler.
* `sim/core/loaders/usd.py` uses Sdf, UsdUtils.ComputeAllDependencies and
  Stage.LoadAll. Missing layers matter for composition. Missing non-layer assets
  can be tolerated for physics. A reproducibility check covering visuals must
  make such gaps explicit. The converted Panda, ant and humanoid fixtures include
  payloads and binary layers.
* `sim/core/builders/records.py` accepts filenames or inline triangle data.
  `sim/newton/builders/actor.py` uses trimesh. The backend selector currently
  exposes `newton.mj_warp` and `newton.steel` and a deprecated alias. The
  SAPIEN directory here is a placeholder. Separate static file checks, parser
  success and tested backend execution. Follow the cautions in
  [the deformable design review](../../mani_skill/sim/newton/deformable_compatibility.md).
* `benchmarks/common/menagerie.py` already pins a repository revision, uses
  Range requests and checks Git blobs in a dedicated cache. Keep its semantics
  local to the benchmark. The library must work outside a checkout, pin SHA-256,
  coordinate processes and reject incomplete multi-file assets.

## Source evidence

| Asset | Files referenced by the model | Evidence |
| --- | --- | --- |
| Panda | URDF, SRDF, 9 STL and 10 GLB | [README](../../mani_skill/assets/robots/panda/README.md) identifies MS3 commit `62ff3a58` and Franka meshes. No separate license for this subset was found here. |
| SO100 | URDF, SRDF, 13 STL and 5 PLY | [Provenance](../../mani_skill/assets/robots/so100/PROVENANCE.md) identifies the MS3 subset, whitespace edits, SO-ARM100 and the included Apache-2.0 license. |
| xArm6 without gripper | URDF, SRDF, 7 STL, 6 OBJ and 1 MTL | [Provenance](../../mani_skill/assets/robots/xarm6/PROVENANCE.md) identifies the v0.1.1 source, commit `438e7e4e`, archive SHA-256 and Apache-2.0. The installed subset has edits. |
| Table | GLB | Git blob `5a71d71aa6c8343c448bbcd44c17776b8bda5acb` equals MS3 `mani_skill/utils/scene_builder/table/assets/table.glb` at `62ff3a58`. No per-file terms established. |

A source tag, a subset digest and the framework version have different meanings.
Record uncertain redistribution terms as unknown. Do not assign upstream release
numbers to edited subsets or include new third-party binaries.

## MS3 and public direction

Checked the public branch heads with `git ls-remote` and inspected their Git
trees and the public issue tracker on 2026-12-12.

* [MS3 main at 62ff3a58](https://github.com/mani-skill/ManiSkill/tree/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/utils)
  has DataSource, DATA_SOURCES, DATA_GROUPS, environment groups, format_path,
  Hugging Face and URL/ZIP downloads, optional checksums and interactive prompts.
  Presence is commonly inferred from a directory. Preserve existing paths and
  explain how to migrate groups and unpinned inputs. Avoid importing all environments,
  prompting, deleting existing user data or exiting from a library call.
* [maniskill-v4 at 8bea9ca7](https://github.com/mani-skill/ManiSkill/tree/8bea9ca74de621366f3c8cd8ddc34b59575dcb9e)
  still has 3.0.1 initialization. [ms4-redo-branch at 94e89f55](https://github.com/mani-skill/ManiSkill/blob/94e89f55835ec214753e7dabd9880fa1d1d9ec6b/MS4_notes.md)
  has the 4.0.0 path contract and describes independent backends and task
  lifecycle continuity. Neither branch name alone demonstrates runtime support.
* [Issue 1441](https://github.com/mani-skill/ManiSkill/issues/1441) and
  [PR 1515](https://github.com/mani-skill/ManiSkill/pull/1515) motivate recording
  framework versions and commits. [Issue 1442](https://github.com/mani-skill/ManiSkill/issues/1442)
  and [PR 1516](https://github.com/mani-skill/ManiSkill/pull/1516) discuss pinned Git
  sources. Both PRs were open at review. Prefer pinned bytes and preserve the
  source revision separately. Avoid relying on a mutable checkout or a Git
  executable at runtime.
* [Issue 1489](https://github.com/mani-skill/ManiSkill/issues/1489) and
  [issue 1530](https://github.com/mani-skill/ManiSkill/issues/1530) describe
  server outages and prompt failures. Test offline use, recovery and typed
  failures. [Issue 1443](https://github.com/mani-skill/ManiSkill/issues/1443),
  [issue 1461](https://github.com/mani-skill/ManiSkill/issues/1461) and
  [PR 1462](https://github.com/mani-skill/ManiSkill/pull/1462) put cross-backend
  import support in context. Keep future adapters opt-in.
