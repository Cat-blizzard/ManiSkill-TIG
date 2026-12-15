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
