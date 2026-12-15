# MS4 asset management work plan

Baseline `6a595cf7ccd0f50500bfd7a7dec791bdb22b82b1` on `codex/ms4-assets`.
Linux is the target. See the [usage guide](README.md) and
[中文使用和交接](quickstart.zh-CN.md). The [audit](audit.md), [development log](development.md)
and [acceptance checklist](acceptance.md) accompany this plan.

## Joint R3

The [R3 plan, measurements and QA commands](joint-r3.zh-CN.md) use
`codex/ms4-assets-r3` from the public joint baseline `5c8284c3`. The scope
covers bounded HTTP and cache coordination, private and shared artifacts,
strict integration checks and complete stream evidence. Earlier plans below
refer to their archived baselines.

## Phase 2

Continue from archived asset commit `61362a95`. The [phase 2 plan](phase2-plan.md)
and [acceptance gates](phase2-acceptance.md) cover core `75836858`,
vision `abcf45a5`, run evidence, lifecycle, relocation and reliability.
The [R2 asset checks](joint-r2.zh-CN.md) and [joint review](../ms4-validation/joint-r2.zh-CN.md)
record the subsequent integrated behavior.
The completed initial delivery plan remains below.

## Boundaries

Use the independent Python package `mani_skill.asset_manager`, dedicated tests,
examples and documentation. Preserve the existing data directory, task defaults,
loader contracts, environment lifecycle, dependency lock, simulation, renderer,
controllers and state. No startup downloads, environment registration or global
mutable registry. Use the installed optional importers only when requested.
Keep caches, virtual environments, logs and generated experiments out of the tree.
Use a read-only Git snapshot of newer core work for compatibility tests.
Never merge into core or publish from this worktree.

## Delivery order

1. Define immutable asset records, exact references, scoped registries and strict
   portable JSON catalogs. Audit provenance and compute content versions for shipped
   subsets. Validate paths and dependency graphs before I/O.
2. Materialize declared files on demand with per-object locks, bounded retries,
   verified staging, atomic publication, explicit offline use and cache inspection.
   Support model trees and pinned archive sources without trusting extracted paths.
3. Build a resource graph covering SRDF, visual and collision geometry, includes,
   materials, textures and USD layers. Offer explicit type extensions. Check real
   importers and current solver frontends without changing loader semantics.
4. Record successful loads, the actually selected versions and paths within each
   asset, transitive hashes, source and framework context. Verify experiments against
   trusted catalogs offline and diagnose differences per file.
5. Exercise real robots, scenes and failures, run regressions on the baseline and
   a current core snapshot, check packaging, demonstrate the supported workflow,
   document migration and handoff. Record limits and any required adaptations.

Each stage has a Git commit and recorded Linux evidence. Correctness gates include
failure diagnostics, stable serialization, race tests and offline operation without
network calls. Cache hits must verify their contents. A missing optional library or
an untested backend must never be reported as a passing simulation.
