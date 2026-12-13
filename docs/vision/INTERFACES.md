<!-- Dependency review for the MS4 core, asset and vision maintainers. -->

# Phase 2 interface review

**R2 update.** The integrated adapter checks committed state and uses the
observation clock, static shape lookup and immutable geometry declarations.
Read the [binding and ownership guide](../ms4-validation/integration.md) and
[joint review](../ms4-validation/joint-r2.zh-CN.md) for current behavior.
The table below records the earlier design discussion.

The pinned implementations are core `75836858` and assets `61362a95`.
The proposed names below describe a contract for review. They are not calls
required by the example. No shared type, registration or dependency changes.

## Ownership inventory

| Group | Current evidence | Owner and scope |
| --- | --- | --- |
| A | Newton model flags, geometry enums, body labels, world membership, particles and display BVH | Export in `newton_source`, then independently upload in `newton_renderer`. Reject unsupported topology. OSMesa only consumes the exported scene. |
| A | `state.body_q`, `model.shape_transform`, vertex buffers | Borrow the current references on every read. The adapter validates shape and device, the display kernel gathers them. Warp arrays are a local transport choice. |
| A | Device choice, Warp pointer pairs, visual CUDA graph, split-device copy and stream ordering | Keep placement, alias checks, scratch and recapture inside the image backend. One current stream or explicit producer/consumer ordering. No graph handles or CUDA pointers in a proposed core contract. |
| B | Static `actor._shape_indices`, retained builder records and correspondence to visible primitives | Core owns compiled owner, link and part correspondence, including shared and subset worlds. Legacy lookups belong to the Newton adapter only. An ambiguous mapping must fail closed when tracing. |
| B | `sim._inside_control_step`, elapsed physics ticks and validity after writes | Core should identify a committed read boundary, including writes, reset, restore, rebuild and standalone ticks. The private control flag only guards that control interval. |
| B | New simulator or model in the same task, invalidated views, storage replacement | Core should expose topology lifetime separately from pose storage lifetime. The current adapter tests live simulator and weak model identity. The wrapper counts **visual** binds, including recovery after a failed draw. |
| B | Stable instance and link identity versus packed row and per-frame segmentation | Core supplies owner keys and local world membership. Vision maps them to a label table and retains it with the sample. A row, filename or physics timestamp is never a global instance key. |
| C | Exact resource/version, file and tree digests, dependency edges, roles, loader evidence | Asset manager resolves these, owns leases and verifies manifests. Vision joins only observed visual files and records decoded attributes, optical configuration and effective appearance. |
| C | Optional semantic annotations and named material/part descriptions | Preserve authored names and source-local part keys if available. Task-provided class labels are explicit when no catalog taxonomy exists. Do not derive class from colour, path or row number. |
| D | Dirty masks, history rollback, sensor scheduler, asynchronous multi-device fences, arbitrary ragged deformation, per-face material graphs | Defer until a task needs them. Stateless sensors resample the full live batch. Real solver-driven changing topology and cross-stream sharing need dedicated fixtures. |

## Minimal review requests

### 1. Compiled visual description and lifetime

**Use case.** Two Panda links share a finger file. A static plane has no rigid
body. A table is a textured visual with a separate collision representation.
A single mesh path or global shape number loses those distinctions.

**Proposal.** An optional provider on an initialized scene returns a read-only
description with an opaque topology token, world scope, owner instance key,
optional link, local visual part key, primitive or decoded mesh, scale,
material binding and optional source key. Pose slots are opaque to applications.
A rebuild invalidates the token even if dimensions and clock are unchanged.
Stable scoped keys allow a renderer to retain label assignments without
requiring every backend to expose Newton's object ordering.

**Compatibility and cost.** The provider can be absent. Build only for a
sensor consumer, once per topology. Keep geometry reusable across identical
worlds. A PhysX implementation could supply poses and transforms using its
own device or staging policy. No public Warp, SAPIEN or GL object is required.
Test a shared static, a noncontiguous subset, two same-file instances, a
multi-part link, order permutations and stale frame rejection.

### 2. Committed state read

**Use case.** A selected cube changes pose at t=0, then snapshot restore returns
to the original t=0 frame. A control interval may contain an odd number of
ticks. A timestamp and a pointer can both stay equal during these operations.

**Proposal.** Borrow a read-only sample with topology token, physical time,
commit sequence, transform accessor, readiness and a documented expiration
boundary. Increment the sequence after committed resets, writes, restores
and integration, including a single manual tick. An in-progress or failed
transaction must reject reads. A host accessor or backend-owned device view
can implement this contract. The provider owns readiness. Use a same-stream
guarantee initially and make explicit fences optional.

**Compatibility and cost.** Avoid callbacks or materialization when sensors
are disabled. The current full-batch refresh needs no sequence and no dirty
mask. A later sequence must include direct entity writes before any result
cache can use it. Test byte equality on untouched rows, changed pixels on
edited rows, and no physics, reward or RNG changes during reads. Verify old
bindings cannot read after close or a failed native rebuild.

### 3. Asset-to-visual evidence

**Use case.** The recorder observes the set of builder files, without a
per-draw chronology. A GLB may contain embedded images, several submeshes or
materials that compilation combines. A source digest alone cannot describe
what the renderer actually received.

**Proposal.** Keep the existing manifest. Join an optional per-part source
reference (exact asset ref, relative path, role, optional authored subpart)
to the compiled owner from request 1. Vision records effective decoded geometry,
UV and texture digests, colour overrides, seed and sampling configuration.
Keep resource acquisition open through deferred uploads, or finish all reads
and copy a self-contained visual description before release.

**Compatibility and cost.** Additive metadata, no required remote I/O and no
new catalog. Hash unique decoded buffers at evidence export only. Use the
manager's offline verifier. Test a file used for both roles, changed bytes,
missing visual provenance, repeat builds, randomization replay and unsupported
subpart attribution. Do not infer individual source faces after a merge.

### 4. Optional training handoff

The native task computes host arrays for actions, reward, termination and
truncation. Keep these transfers explicit in the bounded training example.
If profiling justifies it, add an optional device adapter with the same
semantics, including final images before reset and selected-row reset flags.
Retain the NumPy path and test action bounds, timeout bootstrap, simultaneous
success and timeout, and equality of episode counters. No changes to the core
PPO implementation are needed for this experiment.

## Additional integration snapshot

The separate integration line introduced public accessors in `30ed8752`.
The vision adapter feature-detects `NewtonActor.static_shape_indices()`
at bind time and `NewtonSim.check_observation_boundary()` per capture.
Exceptions propagate. It only consults the two legacy fields when the public
accessors are absent. The older core's private control flag does not cover
the entire collision or manual integration interval. Capture there must be
serialized after the native call returns.

`VisionEnv.get_observation_clock()` delegates to the native task and raises
`NotImplementedError` when the core does not supply the clock. Camera sampling
does not call this method. An explicit recording includes and cross-checks
the native generation, tick count, time and elapsed steps when available.
An image is always sampled from current poses, including after a direct write
that leaves the entire clock unchanged. The runtime descriptor distinguishes
visual binding generation, requested graph replay and actual captured graph.
The latter covers the policy rig only. It becomes false after rebind until a
full capture, without changing the simulator's own graph setting.

The core and asset reviews therefore still need scoped owner and part
correspondence for arbitrary new compilers, plus documented read lifetimes.
No further clock or static-row API is needed for the tested integration path.

### Effective USD values

The [USD import-order probe](USD-ORDER.zh-CN.md) found that source digests
alone did not predict the effective collision records for one converted
fixture. Maintain separate source and runtime evidence. Core should define
how authored attributes and schema defaults reach a given backend. Test
both first-open orders, omitted values, an authored zero and a nonzero
override in separate processes. Preserve explicit overrides. The decision
belongs at parse time and needs no new per-frame work. The high-level
vision imports stay lazy. No USD or physics implementation was changed.

### Interrupted commits and resource lifetime

Integration `14a5eb7c` rejects uncommitted reads after a failed solve until
snapshot restoration or full reconfiguration. The sensor now inherits this
behaviour through the public read check. The pinned core has no equivalent
persistent failure indicator. After a solver exception on that core, discard
uncommitted results and explicitly restore or rebuild before any capture.
An exception from a camera draw after a successful native step is a separate
case. Reacquire the observation without stepping.

A second core review item comes from the matched 16-world GPU reference
probe. Four consecutive rebuilds retained old native models in both groups.
Active Warp storage grew by approximately 25.39 MiB per rebuild with and
without a camera. Releasing the old reference cycles recovered the increment.
A minimal change for review is to break owned native back-references on scene
retirement while invalidating stale views. Keep public reset results and
ordering unchanged. Avoid full process collection inside reset. Test with
weak references, before/after pool measurements, explicit stale source
rejection and matched transition outputs, including the no-sensor control.
