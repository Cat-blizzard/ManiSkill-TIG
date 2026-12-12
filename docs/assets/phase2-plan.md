# Phase 2 · Integration, read evidence and reliability

## Checkpoint and scope

Start from `61362a95e965c4ee87d7ddb5190ef964b4d9ab88` on `codex/ms4-assets`.
Read-only review targets the core `75836858103141831531d8afb41df695d1e749a7`
and vision `abcf45a594769a29a1dd887e49390dbc622032e3` from the TIG fork.
Reuse the private Linux environment, CPU first. Run integration via `git archive`
of the pinned revisions with disjoint additions in a new experiment directory.
No merges, pushes, global dependency changes or writes to other worktrees.
Do not use or clean shared asset caches.

## Findings before changes

* Both branches share the original asset base `6a595cf7`. Core `75836858`
  adds validation documents after `31d901be`. Compared with the previously
  tested `1b48a58b` the package changes concern capacity checks and opt-in
  MJWarp iteration warnings. No package assets changed. Verify the actual
  solver, warning settings and clock after builds. Keep all default controls.
* `BaseEnv.__init__` already resets and builds the environment. A full
  reconfiguration replaces the scene. A partial reset can change a subset
  without a clock change. The factory owns failures before it returns.
  The caller owns an environment after successful construction.
* The original manifest is a deterministic set. It records exact IDs,
  resource graphs, source XML digests and unique builder paths. It discards
  request spelling, duplicate loads, part multiplicity and scene generations.
  A builder path proves a reference. Only the parser's XML hash can establish
  the bytes read from the original model in that record.
* Vision's `docs/vision/INTEGRATION.md` and code agree on ownership.
  `VisionEnv` owns the native task after successful binding and replaces its
  source when the scene changes. A borrowed `NewtonSource` exports immutable
  visible geometry. `Scene.labels` assigns segmentation IDs by sorted instance
  name across replicas. Neither triangle array identity nor a pose row proves
  a source path. The public visual model does not carry original resource
  keys, physical contact materials, source units or face material indices.

## Delivery and gates

1. **P0 · Baseline and ownership.** Repeat the archived suite and jointly
   exercise the two CPU backends, partial/full reset, reconfiguration and
   close. Inspect actual visual and native interfaces. Check a wheel outside
   the checkout. Compare behavior with the recorder disabled.
2. **P0 · Evidence.** Preserve v1 readers and deterministic manifests. Add a
   portable, ordered run record with requested selections, exact pins, bound
   runtime and manifest digests, direct and transitive resources, positive
   reads and explicit unknowns. Test aliases, same bytes under multiple IDs,
   rollback, mutation, version drift and untrusted input. Keep file reads
   from verification separate from reads in the recorded operation.
3. **P0 · Lifecycle.** Hold leases through ownership transfer and final close.
   Verify evidence at creation and rebuild. Distinguish re-observation,
   partial and full resets, scene replacement and failure. Use a narrow
   adapter at the scene boundary. Keep catalogs and resource APIs independent
   of Newton. Test cleanup with failures before and after construction.
4. **P0 · Vision.** Support explicit visual resource bindings and content
   digests for real mesh, UV, material and texture representations. Keep
   asset identity, world and instance, part identity, semantic labels and
   segmentation separate. Cover shared resources and procedural geometry.
   Record missing associations as unknown. Propose only necessary public hooks.
5. **P0 · Reproduction.** Provide a QA entry point for deterministic PickCube
   setup, fixed actions, partial reset, rebuild, export, verification from a
   relocated tree and an intentional change in a private copy. Exercise an
   optional native-first VisionEnv binding in the joint tree. Check data
   availability and evidence, independently of physics accuracy.
6. **P1 · Reliability and cost.** Recheck contention, crash/recovery, ZIP
   publication, corruption, read-only and offline behavior. Measure small
   file graphs, repeated construction, CPU and memory with raw samples.
   Prioritize measured improvements that preserve integrity. Keep surface,
   volume and material extensions scoped to actual data contracts.
7. **Handoff.** Record exact tested revisions, results, limitations and
   reproducible commands. Deliver independent commits and test evidence,
   an interface review list and a compatibility matrix. Keep the two asset
   worktrees synchronized and clean. No public branch operations.

## Outcome

The [handoff and compatibility matrix](phase2-handoff.zh-CN.md) records the
tested revisions, known backend limitations and independent QA commands.
The [run specification](experiment-evidence.md), [visual boundary](vision-integration.md)
and [cache measurements](phase2-reliability.md) accompany the
[development log](development.md) and [acceptance gates](phase2-acceptance.md).
A later coordinator change at `14a5eb7` motivated a guard against observations
of interrupted solves. It uses the public clock and leaves older cores usable.
