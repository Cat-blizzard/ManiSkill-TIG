# Newton Backend

Folder for all files and utilities specific to the [Newton](https://github.com/newton-physics/newton) physics and rendering backend.
See the [deformable and coupled simulation design review](deformable_compatibility.md) for the scope of the rigid adapters and the cases still requiring validation.

### Capacity checks and episode recovery

For MuJoCo Warp, `NewtonSimConfig(check_capacity=...)` takes precedence over
`MANISKILL_NEWTON_CHECK_CAPACITY`. With `check_capacity=None`, leave the variable
unset for the default or set it to exactly `0` or `1`. An empty value is a
configuration error. Steel uses its own `SteelSimConfig.check_capacity`.
Check `env.get_runtime_config()["simulation"]["compiled"]["capacity_check"]`
to verify which monitor is active.

Inside `defer_capacity_checks()`, a Steel reset checks all worlds before it
can erase any loss report. The environment also checks a pending batch
before a rebuild. A rejection preserves the original scene and RNG streams.
Let the error leave the deferred scope and discard the affected samples.
Reset all affected Steel worlds before resuming. Episode snapshots do not
roll back overflow flags. A repeated overflow requires correcting the
workspace budget or incompatible scene layout. MuJoCo Warp keeps capacity
evidence until recompile. If a task hook fails during initialization,
the environment still closes and needs a full reset.

### Collision ordering

For MuJoCo Warp, `NewtonSimConfig(deterministic_contacts=True)` requests
ordered rigid contacts from Newton. It defaults to `False`. Verify the
live value under `env.get_runtime_config()["simulation"]["compiled"]["deterministic_contacts"]`.
Steel keeps its own `SteelSimConfig.deterministic_solve` option.

Ordering can change outcomes. It addresses one source of differences
between world permutations. Solver reductions, graph capture, hardware
and floating-point arithmetic can still affect trajectories. Compare
the same inputs in both modes before relying on a result. Use
`python -m benchmarks.stackcube_assembly --ordered-contacts --out ordered.json`
to repeat the CPU diagnostic with ordering enabled.

### Joint actuation and limits

The drive mode is fixed at build time. Use a position or velocity drive
to change servo gains at runtime. A passive (`none`) or effort-only joint
rejects nonzero drive gains, including changes for a subset of worlds.
Use `set_qf` to supply generalized forces. Writing a position target into
the shared control buffer does not create a position actuator.

Drive gains and joint **limit** gains are separate. In Newton 1.8,
MuJoCo Warp converts paired positive limit gains using the inverse
weight and impedance at the bound. A single positive limit gain falls
back to the native limit response. Check the active solver's parameters
after model updates. The initial host model can retain an older value.
Changing drive properties later does not reselect the limit response
chosen by the builder. Declare the limit response explicitly when
comparing driven and undriven joints.

### Rebuilding scenes

The Newton 1.8 MuJoCo adapter registers USD attribute readers with a weak
reference to the owning template. It keeps the original finalizers on
mergeable templates. During final compilation the scene builder passes a
weak model reference to the two deprecated joint-spring alias callbacks.
This keeps the live lookup and conversion behavior while letting a retired
scene release its mesh and model buffers without forcing Python collection.
No process-wide Newton methods are replaced. On a Newton upgrade, recheck
attribute registration, finalizer identity across native and MS4 builders,
the spring aliases and the scene lifetime tests. A user holding the model or
its buffers can still extend their lifetime. Driver-reserved memory and live
Warp allocations measure different things.
