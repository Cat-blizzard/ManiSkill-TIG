# Deformable and coupled simulations in MS4

**P1 design review, Linux, Newton 1.8.0 and Warp 1.19.0.** MS4 currently
exposes rigid simulation through MuJoCo Warp and experimental Steel. Neither
path provides a deformable object, a flexible manipulation task, or a coupling
contract. This review leaves the public API, solver choices and defaults intact.

## What the installed backend can represent

A CPU layout probe built three Newton worlds with a shared ground plane.
It used `ModelBuilder.add_cloth_grid` twice and `add_soft_grid` once. Each
cell was 20 mm wide. The lowest particles started 2 mm above the plane with
a radius of 5 mm. The model was finalized and collided once without a solver.

| World | Grid cells | Particles | Triangles | Tetrahedra |
| --- | --- | ---: | ---: | ---: |
| 0 | Cloth 2 × 1 | 6 | 4 | 0 |
| 1 | Volume 1 × 1 × 1 | 8 | 12 | 5 |
| 2 | Cloth 3 × 2 | 12 | 12 | 0 |

The three state arrays `particle_q`, `particle_qd` and `particle_f` each
held 26 three-vectors. `particle_world_start` read `[0, 6, 14, 26, 26]`.
Every triangle and tetrahedron referenced particles from its own world.
`State.assign` copied displaced particle positions independently, and
`State.clear_forces` cleared the particle forces. Newton reported 22 soft
contact candidates. These observations test storage and collision generation
only. They say nothing about stable integration, forces, renderer support,
reset isolation or GPU determinism.

## Where to extend the existing code

### 1. Construction and materials

Use the validation and deferred compilation pattern in
[scene.py](../../envs/scene.py) and [builder records](../core/builders/records.py).
`MeshData` holds immutable triangles suitable for rest geometry. An
`ActorBuilder` binds collision shapes to a rigid transform.
`PhysicalMaterialRecord` describes surface friction and restitution.
Keep those meanings stable.

A cloth use case must establish rest coordinates, orientation, surface
density or nodal mass, stretching, bending, damping and attachments.
A volume needs oriented tetrahedra, volume density and a constitutive law.
Keep contact, bulk and visual materials independent. Require units and an
explicit unsupported-property error. Do not encode elastic stiffness as
contact friction or infer a volume law from a closed surface mesh.

### 2. Particle, vertex and cell state

Keep instance and world ownership, device-local storage and the control
boundary from [BaseSim](../core/base_sim.py). A pose and a six-component
velocity suffice for rigid bodies. A particle needs a position and velocity.
Connectivity and rest coordinates belong to the compiled model. Current
positions belong to the evolving state. Surface vertices, particles and
cell indices need distinct identities even when a test mesh happens to use
one particle per vertex. Let the chosen solver define the internal fields
needed for stress, plasticity or grid history. Avoid a global list of
mandatory state fields across methods.

### 3. Observation and rendering

[BaseEnv](../../envs/base_env.py) already lets a task publish named
`state_dict` fields. Its flat `state` path reshapes to `(num_envs, -1)`.
Keep fixed-size observations such as selected markers or sampled points
with an explicit validity mask. A raw packed particle buffer cannot be
flattened this way for heterogeneous worlds. Keep full internal state out
of the policy observation unless the task requests it.

[NewtonSim.render_human](sim.py) logs the current state with `sim_time`.
The adapter does not provide `rgb_array`. A future surface renderer must
update positions and normals from the same committed state used by the
observation, after the final substep and after reset or restore. A volume
requires a boundary extraction or an explicit binding to the visual mesh.
Viewer offsets must stay outside physical coordinates. Test a displaced
vertex with a stationary root to detect stale geometry.

### 4. Reset, restoration and solver history

Reuse validated world IDs, episode RNGs, elapsed steps and model identity
checks in [BaseEnv](../../envs/base_env.py). Today `reset_episode` delegates
to one solver, resets drive buffers and invalidates selected contacts.
[episode_buffers](snapshot.py) enumerates rigid and joint arrays, controls,
and solver-specific history. `capture_episode` saves all worlds. Local
reset is a separate operation.

For a new solver, inventory particle positions, velocities and forces in
both buffers, attachment state, material memory, collision acceleration
structures, warm starts, lagged interface loads and query results. Mark
each as restored, reset or deterministically rebuilt. Reject capture when
that inventory is incomplete. Rebuilds must preserve CUDA graph addresses
or invalidate the graph. A display mesh alone cannot restore the next tick.

### 5. Rigid–deformable forces

Preserve the world-frame force **on the first participant** and the
last-physics-step sampling convention from
[BaseSim.get_pairwise_contact_forces](../core/base_sim.py). The current
[Newton query](contact_query.py) and [Steel adapter](steel.py) rely on
rigid body and shape mappings. Even a world-attached static actor has no
body for this API. A soft contact candidate contains geometry and indices.
It cannot establish a solved reaction, the point of application, or a load
on a particular triangle.

Validate the actual reaction source before exposing a query. Record the
sample interval, world, reference point and whether each value is a force
(N) or impulse (N s). For multiple substeps, sum impulses before computing
an interval average. Check opposite signs and moments about the same origin.
Keep attachment and collision loads distinguishable. An unavailable
measurement must stay distinguishable from a measured zero.

### 6. Time, ownership and two-way coupling

[NewtonSim](sim.py) owns two buffers, refreshes contacts on the configured
schedule, clears forces, applies solver and viewer inputs, calls one
solver and swaps buffers. An extra solver called after the swap could
advance the same body twice. Writing coupling forces before `clear_forces`
would erase them. The probe confirms this risk for particle forces.

Keep one visible control clock. First specify which solver advances each
degree of freedom and which state is read-only. For the first coupled
case, record the actual substep schedule, when geometry is refreshed,
owner of each load, exchange latency and any subiterations. Clear
accumulators once at the agreed boundary and apply each reaction once.
Publish observations, snapshots and episode time only at a common
committed boundary. Keep the coupling algorithm private until a measured
case distinguishes a lagged exchange from an iterated one. The installed
Newton example uses experimental coupling APIs. Its presence provides no
guarantee for Steel or for a particular exchange scheme.

### 7. Different topologies in a batch

The current [template compiler](sim.py) relies on uniform dynamic actors
and articulations. Only some static actors may be restricted to selected
worlds. The rigid drive reset uses equal widths, which works for that
contract. The 6/8/12 layout above cannot use equal widths. Preserve world
IDs, entity identity, ownership and element ranges. The last offset and
global objects must be handled according to the backend's layout. Never
divide a packed length by the number of worlds to infer a particle slice.

Test grouping by topology first. Validate packed offsets or padding with
masks only when a task needs them. Record actual particle, contact and
constraint capacities per relevant pool. A topology change invalidates
old indices, snapshots and captured launch shapes unless explicitly
revalidated.

## Evidence required before proposing a public API

1. Use a suspended cloth patch and a separately loaded soft block. Check
   mass, orientation, rest shape, displacement and recovery. Compare the
   geometry and observations at a known tick.
2. Compare each isolated world with a reordered batch including a zero-size
   group. Reset worlds 2 and 0. Compare untouched state, reaction queries
   and the next step of world 1. Test capture while loaded, then release,
   restore and repeat. Report numerical drift and reproducibility.
3. Start with a one-way prescribed contact, then allow a free rigid body to
   recoil. Balance linear and angular impulse with external loads accounted
   for. Repeat at half the time step and with a different exchange cadence.
   Exercise capacity overflow and a restore between exchanges.

Set numerical thresholds from the chosen physical fixtures and reference
measurements before these tests run. A VBD or MPM adapter, coupling
implementation and manipulation tasks each require separate validation.

For context see [Newton's geometry overview](https://newton-physics.github.io/newton/latest/concepts/deformable_objects.html)
and the [Newton 1.8 release](https://github.com/newton-physics/newton/releases/tag/v1.8.0).
The installed files used here are `_src/sim/builder.py`, `_src/sim/state.py`,
`_src/sim/contacts.py`, `_src/sim/model.py` and
`examples/multiphysics/example_mujoco_vbd_coupled_solver.py`.
