# Running the ManiSkill 4 development tree

This branch contains a Linux development build. The MS3 release, examples
and training checkpoints have different interfaces. Check out the revision
you intend to run and install the Newton extra from that checkout. The
commands below use the repository lockfile.

```sh
uv sync --frozen --extra newton --extra gymnasium
source .venv/bin/activate
python -m mani_skill.examples.demo_random_action -n 2 -s 7 --steps 1 --config-out runtime.json
```

The tested solver stack pairs Newton 1.8.0 with MuJoCo and MuJoCo Warp
3.17.0. Use the same lockfile in a clean environment. Newton 1.9 requires
a different MuJoCo Warp model layout. Mixing it with 3.17.0 fails while
building the solver (`max_efc_J_rownnz`). Reinstall the Newton extra
from this checkout if you previously installed it without the upper bound.

The example uses CPU and no viewer by default. Use `--steps 0` to inspect
the environment or `--quiet --config-out runtime.json` to keep Warp logs
separate from the JSON.

## Create, reset and take one step

```python
import json
import numpy as np
from mani_skill.envs import make

env = make("PickCube-v1", num_envs=2, physics_backend="newton.mj_warp:cpu")
try:
    obs, info = env.reset(seed=20000)
    assert obs.shape == (2, 42)
    print(json.dumps(env.get_runtime_config(), indent=2, allow_nan=False))
    obs, reward, terminated, truncated, info = env.step(None)
    assert info["elapsed_steps"].tolist() == [1, 1]
    done = np.flatnonzero(terminated | truncated)
    if done.size:
        obs, info = env.reset(env_idx=done.tolist())
finally:
    env.close()
```

`step(None)` holds the existing drive targets. A vector of zeros would command
absolute arm positions of zero in the default controller.

| Entry point | What it provides |
| --- | --- |
| `make("PickCube-v1")` | Panda state task, reward, termination and time limit |
| `make("Empty-v1")` | Robot and ground plane for control tests. Reset and step return placeholders. There is no episodic reward or time limit. |
| `benchmarks` | Includes frozen Pick, Push, Pull and Stack motions. A replay name does not register a task with `make`. |
| `examples/baselines/ppo/physx.py` | Separate MS3 reference process. Installing SAPIEN does not enable a PhysX backend in this factory. |

## Read the actual configuration

| Argument or field | Meaning |
| --- | --- |
| `physics_backend` | `newton.mj_warp:cpu` or `newton.mj_warp:cuda[:index]`. The factory default is `newton.mj_warp:cuda`. Experimental `newton.steel` accepts the same suffixes. Bare names select CPU. |
| `render_backend` | Defaults to `newton.warp` on the physics device. Explicit names use the same suffix rules. Both must refer to the same device. |
| `render_mode` | `None` for headless use. `human` starts the configured viewer and requires its dependencies. For `rgb_array`, wrap a headless task with [VisionEnv](docs/vision/README.md). |
| `requested` | Factory arguments before resolution, including any explicitly supplied simulation settings and episode limit. |
| `backend`, `simulation.config` | Canonical names, logical devices and resolved settings. CUDA ordinals are relative to `CUDA_VISIBLE_DEVICES`. |
| `robot_description_sha256` | SHA-256 of the parsed robot URDF and, when loaded, its SRDF. External meshes, textures and other scene files are outside this digest. A missing agent or untracked format gives `null`. |
| `simulation.compiled` | Readback from the bound model and execution path. Includes integrator, solver, capacity, CUDA graph, active viewer and device. The native headless viewer device is `null`. An optional camera rig reports its own `vision.render_device`. |
| `simulation.limitations` | Settings the solver cannot enforce. A requested joint velocity limit is not a speed cap in SolverMuJoCo. Material patch radii have no Newton mapping. |
| `single_action`, `task`, `episode` | Controller mapping and live drive data, success thresholds and active horizon. `episode.seconds` is simulated time. |
| `versions`, `source` | Package versions and, in a source checkout, Git commit and local changes under `mani_skill/`. Unavailable information is `null`. Record your training script and local changes separately. |

The legacy spelling `newton.mujoco_warp` emits a warning and resolves to
`newton.mj_warp`. Other names, mismatched devices and invalid settings raise
during construction. `BaseSimConfig` provides only the shared clock and
spacing. Use the selected solver's configuration for solver-specific choices. A
supplied configuration replaces the task's simulation defaults. After creation,
`env.sim_config` and `env.scene.physics_sim.cfg` expose the same resolved
configuration. These bindings and `env.backend` are read-only. Reconfiguration
rebuilds the scene with the same solver, clock and devices. To change them,
pass the new options when creating a new environment. This keeps the compiled
model, captured control steps, and simulator clock in agreement.

The [PickCube recording example](docs/ms4-validation/integration.md) pairs
this report with a separately verified asset manifest. A visual wrapper keeps
the native `obs_mode` and adds `vision.obs_mode`, camera calibration, instance
labels and both the requested and actual camera graph state. The simulation
and camera graphs have independent lifetimes.

## Newton Steel on Linux (experimental)

The optional `newton.steel` backend runs Newton 1.8's `SolverSteel`. The
first test targets are headless rigid scenes, `Empty-v1` and `PickCube-v1`
with a Panda. Use `newton.steel:cuda` to run the same example on the first
visible GPU. An explicit `:cuda:<index>` selects a logical device.

```python
import json
import numpy as np
from mani_skill.envs import make
from mani_skill.sim.newton.steel import SteelSimConfig

env = make(
    "PickCube-v1",
    num_envs=3,
    physics_backend="newton.steel:cpu",
    control_mode="pd_joint_delta_pos",
    sim_config=SteelSimConfig(
        sim_freq=100,
        control_freq=20,
        collide_every_substep=True,
        deterministic_solve=True,
    ),
)
try:
    env.reset(seed=7)
    env.step(np.zeros((3, 8), np.float32))
    run = env.get_runtime_config()
    compiled = run["simulation"]["compiled"]
    assert compiled["solver_implementation"] == "SolverSteel"
    assert compiled["integrator"] == "symplectic_euler"
    assert compiled["solver_determinism"] == "RUN_TO_RUN"
    print(json.dumps(run, indent=2, allow_nan=False))
    env.reset(env_idx=[2, 0])
finally:
    env.close()
```

Use `SteelSimConfig` with `newton.steel`. The two solver-specific
configuration types are intentionally distinct. To switch back, use
`newton.mj_warp:cuda` with `NewtonSimConfig()` or omit both arguments.
Keep the same clock, episode limit, controller and collision schedule when
comparing runs. The default factory still selects MuJoCo Warp.

| Aspect | What runs with Steel |
| --- | --- |
| Integration and drive | The fixed semi-implicit update is labelled `symplectic_euler`. Serial solve with drive rows and joint limits. Velocity limit rows are on unless explicitly disabled. Gravity compensation for marked links uses mass times opposite gravity as a COM force each tick. |
| Free rigid bodies | Native angular damping is 0.05 per second, linear damping is zero. Set `free_body_angular_damping=0.0` for an undamped spin test. Inspect the actual per-body damping ranges under `compiled`. |
| Materials | One sliding friction coefficient per shape. The solver averages the pair. Different static and dynamic coefficients, nonzero joint friction, custom joint limit response and engine parameter overrides are rejected. The adapter does not map SAPIEN contact patch radii. |
| Contact ordering | `deterministic_solve=True` requests sorted collision candidates and Steel's `RUN_TO_RUN` row order. Check both `deterministic_contacts` and `solver_determinism`. This does not guarantee reproducible force reductions, policies, or cross-device trajectories. |
| Capacity | The contact buffer is pooled. Articulated and free-body row budgets are per world. Checks default to on. Check `constraint_row_watermarks` after stepping. Dense contacts, velocity limits and drive rows all use space. |
| Replay | The snapshot includes last-step contact forces and carried friction anchors for Newton 1.8. Contact warm starts and sleeping are off. Discard invalid transitions after an overflow. Rebuild with larger capacities if needed. |

In tests, the two-cube Stack replay, a fixed-command PickCube replay
and a 1024-world PickCube training run each exhausted 256 articulated rows. Use `articulation_constraint_max=512` to reproduce
that comparison, and verify the resulting high-water marks on the target
scene. Increasing contact capacity alone cannot recover dropped joint rows.
A reset clears per-world error flags. Inside a deferred checking context
the adapter checks before reset to prevent losing an earlier error.

The [solver probes and fixed-input replay](benchmarks/README.md#comparing-newton-solvers)
separate contact generation, response, input timing and task success. Passing
one of these checks gives no guarantee of matching the others.

## Clocks and actions

Call `env.get_observation_clock()` between steps for a detached report.
`physics_steps` and `sim_time_seconds` describe the current scene.
`elapsed_steps` counts task actions in each episode. `scene_generation`
starts at one and changes on rebuild. Selected resets and pose writes can
change observations at the same simulation time. Restoring a snapshot can
rewind both clocks.

If a Newton solve raises after it starts, the next observation may mix two
states. MS4 blocks new steps, observations and snapshot capture in that case.
Restore a valid earlier episode snapshot on the same model, or explicitly
rebuild all worlds with `env.reset(reconfigure=True)`. This guard covers
synchronous exceptions. A failed device or CUDA context can require a fresh
process. Capacity checks run separately after the completed interval.

| Path | Panda arm | Integrator | Physics / control | Episode limit |
| --- | --- | --- | --- | --- |
| Direct PickCube creation | `pd_joint_pos` | `implicitfast` | 240 / 60 Hz | 50 steps, 0.833 s |
| Example experiment below | `pd_joint_delta_pos` | `discrete` | 240 / 60 Hz | 150 steps, 2.5 s |

```python
from mani_skill.envs import make
from mani_skill.sim.newton.sim import NewtonSimConfig

env = make(
    "PickCube-v1",
    physics_backend="newton.mj_warp:cpu",
    control_mode="pd_joint_delta_pos",
    max_episode_steps=150,
    sim_config=NewtonSimConfig(integrator="discrete", check_capacity=True),
)
try:
    env.reset(seed=7)
    cfg = env.get_runtime_config()
    assert cfg["simulation"]["compiled"]["integrator"] == "discrete"
    assert cfg["episode"]["seconds"] == 2.5
    env.step(None)
finally:
    env.close()
```

Each environment step applies one command and advances four physics ticks at
240/60 Hz. By default Newton refreshes contacts before the first tick. The
experimental `collide_every_substep=True` refreshes before every tick, which
can affect penetration, forces and throughput. Compare these configurations
separately. Calling `physics_step()` directly detects collisions before that
single tick. It advances simulation time without incrementing the task's
episode counter. `check_capacity=True` checks contact and constraint workspace
overflow. For MuJoCo Warp, `MANISKILL_NEWTON_CHECK_CAPACITY=1` enables
checking if omitted. Steel enables checking by default.

With MuJoCo Warp, `simulation.compiled.mujoco_model_tolerance` describes
the intermediate MuJoCo model. `solver_tolerance_range` and
`line_search_tolerance_range` are the minimum and maximum values on the
executing Warp model. In the pinned 3.17 build an unset solver tolerance
can read `1e-8` in MuJoCo and `1e-6` in Warp. Explicit `solver_tolerance`
and `line_search_tolerance` requests are checked against the compiled
arrays. A request below the solver's floor raises at creation.

With checking enabled, `simulation.iteration_flags_since_compile` reports
world-step counts and first hits for the solver and line search limits.
Each world contributes once per physics tick per flag. Counters include
previous episodes and replayed steps. With checking off the field is
`null`. A limit flag does not measure force error. Contact forces reflect
the solved constraints and can differ from forces inferred from a velocity
change. Inspect the [independent probe](benchmarks/README.md#comparing-newton-solvers)
when a load or impulse matters.

By default MuJoCo Warp prints individual iteration warnings. For large
batches, use `NewtonSimConfig(check_capacity=True, iteration_warnings="summary")`
and read `simulation.iteration_flags_since_compile` after stepping.
This keeps the device counters and workspace errors active while disabling
only the solver and line-search iteration prints. Check the two switches in
`simulation.compiled.iteration_warning_prints`. Summary mode requires an
active monitor, either enabled explicitly or through the environment above.
Multiple line searches can reach their limit in one physics step, so counting
printed messages and counting affected world-steps can give different totals.

### Input, target and physical limit

- `step` accepts `(N, 8)` or a single `(8,)` broadcast command for Panda.
  Use `action_space.contains(batch)` to check the complete batch. Nonfinite
  actions are rejected. In the native controller, absolute arm targets in
  `pd_joint_pos` pass through in radians, including finite values outside
  the declared box. Callers must stay within the box.
- In `pd_joint_delta_pos` the seven arm inputs are clipped to `[-1, 1]`,
  scaled to `[-0.1, 0.1]` radians and added to the **current** joint angles.
  Replaying the same relative action after a trajectory diverges produces
  different targets. Record drive targets for a fixed-target comparison.
- Both modes map the clipped eighth input to two finger targets in
  `[-0.01, 0.04]` m. A negative closing target creates preload. The solver
  handles mechanical limits and drive effort. Targets can extend beyond
  the mechanical limits. Actuator effort is in N for a slider and N·m for
  a hinge. A joint's applied `qf` is an additional generalized force.
- `single_action.joint_targets` records the source column and transform per
  joint. `single_action.articulation_drives` reads limits, stiffness, damping
  and force limits from the articulation. World zero is the reference and
  `overrides` lists differing worlds. Open bounds are encoded as `null`.
  Changing mechanical limits after construction leaves the controller's
  action space unchanged.

### State and contact samples

Pose arrays are `[x, y, z, qx, qy, qz, qw]` in metres with unit **xyzw**
quaternions. Reorder MS3 **wxyz** data at the boundary. Host inputs are
checked for finite values and quaternion norm. Call `pose.validate()` to
check a raw Warp view. Linear velocity refers to the centre of mass in
the world frame (m/s). Angular velocity uses world axes (rad/s).
`scene.get_pairwise_contact_forces(a, b)` returns the last physics tick's
world-frame force **on a from b** in N. Multiply by the physics timestep
for that tick's impulse. A control-interval impulse needs all ticks.

PickCube flat state uses `float32` and includes, in order, qpos (9), qvel
(9), grasp flag (1), tool pose (7), goal position (3), object pose (7),
tool-to-object vector (3) and object-to-goal vector (3). `state_dict` keeps
the groups `agent` and `extra`. `none` suppresses observations. The default
reward is `normalized_dense`. A successful step needs the cube centre
within 25 mm of the goal and every arm joint speed at most 0.2 rad/s in
magnitude. The grasp flag uses both fingers' force and angle tests. It
does not certify a stable lift.

## Episode ownership

Native arrays keep a leading world axis, including when `num_envs=1`.
`reset` returns `(observation, info)`. `step` returns separate boolean
arrays for termination and time-limit truncation. Both can be true on
the same step. Store the final observation before resetting. Bootstrap
a pure timeout from that observation and stop the advantage trace at
either boundary. There is no automatic reset.

- `reset(seed=7)` creates a per-world stream derived from the scalar and
  world index. A sequence supplies one seed per selected world in index
  order. Equal seed numbers across MS3 and MS4 do not imply equal starts.
- `reset(env_idx=[1])` and `reset(options={"reset_mask": [False, True]})`
  both reset only world 1 of a two-world environment. They return the
  **full batch**. Supply one selection form. Built-in tasks reject misspelled
  options. Reconfiguration requires all worlds. After a failed initialization
  hook or `close()`, call a full `reset()` before stepping.
- A shared static actor has one global pose. Omit `env_idx` when moving
  it, or select all worlds with a single pose. A partial move is rejected.
  Use `build_static()` for independently movable copies. For a static actor
  built with `set_scene_idxs([2, 0])`, pose row 0 belongs to world 2.
  Pass **world IDs** to `set_pose(..., env_idx=[0])` to update world 0.
  Newton currently requires every world in natural order for dynamic
  actors, kinematic actors and articulations. Boolean, fractional,
  repeated or out-of-range scene IDs are rejected before registration.
- `snapshot = env.capture_episode()` and `env.restore_episode(snapshot)`
  replay all worlds in the same live PickCube environment between steps.
  This includes task arrays, sampling streams, counters, targets, physical
  state, warm starts and the last force sample. Treat snapshots as read-only.
  They are device-local, can be large and expire after reconfiguration or
  model edits. GPU contact order can vary. Save initial states and action
  prefixes for portable comparisons. Snapshot restore never rolls back capacity diagnostics.

### Gymnasium extra

For a single state-based task, explicitly adapt an existing environment.
The adapter owns it, removes the world axis and enforces action bounds.
It requires a new reset at an episode boundary. Observation space limits
are infinite, so Gymnasium's environment checker emits two warnings.

```python
from mani_skill.envs import make
from mani_skill.envs.gymnasium import GymnasiumEnv

raw = make("PickCube-v1", physics_backend="newton.mj_warp:cpu")
with GymnasiumEnv(raw) as env:
    obs, info = env.reset(seed=7)
    assert obs.shape == (42,)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert isinstance(reward, float)
```

Use the native interface for batches. The adapter does not register a
global Gymnasium ID. See the [PPO guide](examples/baselines/ppo/README.md)
for training configuration and [benchmark guide](benchmarks/README.md)
for replay archives, tolerances and comparison procedures.
