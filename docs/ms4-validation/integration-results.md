# Core, assets and cameras on Linux

**13 December 2026.** This development candidate runs a native PickCube
task, verified file-backed assets and two calibrated cameras in one process.
The [recording guide](integration.md) gives a complete example. The
[StackCube investigation](stackcube-onset.md) explains why the current
physics evidence is insufficient to change the default solver.

| Input | Revision | Scope |
| --- | --- | --- |
| [Core checkpoint](README.md) | `75836858` | Original simulation, control, replay and policy reference |
| [Asset management](../assets/README.md) | `61362a95` | Registry, verification and opt-in recording, merged at `694cea91` |
| [Vision and rendering](../vision/README.md) | `abcf45a5` | Calibrated sensors and visual wrapper, merged at `cb23c868` |
| Integrated runtime | `5c12f2e4c2e4686b560901bcc545e11af98a32c2` | Observation boundaries, diagnostics, tests and example |
| Carry diagnostic and tests | `b3a6b5a6` | Added after the integrated runtime was pinned. No runtime or example changes. |

All measurements below refer to the listed revisions. Work on later branch
tips is outside this comparison. The integration keeps the dependency lock,
native task defaults, success conditions, reward function and acceptance
tolerances. Neither the asset recorder nor the visual wrapper loads on the
ordinary headless state path.

## Checks on the integrated code

The simulation environment used Python 3.13.5, NumPy 2.5.1, Newton 1.8.0,
MuJoCo and MuJoCo Warp 3.17.0 and Warp 1.19.0. The GPU was a GeForce
RTX 5090. Policy checks used a separate Python 3.12.11 environment with
PyTorch 2.7.1+cu128. The table lists overlapping test selections.

| Check | Observed result |
| --- | --- |
| CPU, menagerie enabled, excluding training examples | 907 passed, 1 CUDA skip, 1 expected failure for heterogeneous actor replication |
| CUDA selection | 90 passed. The multi-axis test skipped above passed separately on CUDA. |
| PPO and Gymnasium | 32 passed. Two warnings concern the unbounded observation space. |
| Static checks | Ruff 0.15.2 passed on the source, examples, benchmarks and tests. Nine integration and probe files passed the format check. Pyright 1.1.411 reported zero errors and warnings in four selections of 156, 49, 5 and 3 files. |
| Installed distribution | Offline lock check, wheel build, fresh installation with Newton and Gymnasium, wheel reinstall and dependency check passed. A copied example outside the checkout ran on CPU with MuJoCo Warp and Steel. |
| Short training checks | One update on CPU for each of `discrete` and Steel, four environments × eight steps. One RGB-D update used three environments × four steps. These only establish that the training paths run. |

The tested wheel was `mani_skill-4.0.0-py3-none-any.whl` with SHA-256
`d55d4197e957b299822e7a73aa606bb6bd6273c6bcd6b562eabc6e085a03159b`.
This identifies one build. Outside Git, `runtime.source.commit` was
`null` as expected. Preserve the build digest and source revision together.

The [test for optional Gymnasium imports](../../tests/agents/test_agent_core.py)
now isolates the cached `gymnasium.spaces` submodule as well as the package.
On the original core it passed alone and failed when collected with
Gymnasium 1.3.0 tests. After isolation both collection orders passed. The
vision benchmark also gained an explicit floating-point type for geometry
residuals. Its numerical output was unchanged.

### What a completed observation means

The scene generation, physical tick count and per-world control counters
are available through `get_observation_clock()`. The clock can move
backward on restore. The run report separates requested and captured
camera graphs from the simulation graph. Backend-specific pose buffers,
static shape indices and solver history remain in the adapters.

The [interruption test](../../tests/integration/test_interrupted_step.py)
injects a synchronous error just after a solve in a manual tick, after one
or two substeps, and after a CUDA graph launch. Previously, a read could
return an updated force while the clock still referred to the previous
control boundary. After the fix, the state observation, task info, pair
force query, viewer, camera source and snapshot reject that interval.
Stepping and local resets are blocked until the caller restores a valid
snapshot or rebuilds all worlds. The test uses a simulated viewer object.
This guard gives no guarantee for raw backend arrays or a failed device
context.

### End-to-end recordings

Each [example](../../examples/integration/pickcube.py) used three worlds,
seed 7 and front and wrist sensors at 96 × 72. All 18 event files across
the three runs matched their SHA-256 entries. The asset manifests passed
strict verification. Resetting worlds 2 and 0 left the middle world's
control counter at 2. Restoring to tick 4 exactly reproduced the saved
state, images and matrices. Applying the same second action then gave
these maximum absolute differences across native state entries.

| Run | Visual graph requested / captured | Difference after one replayed action |
| --- | --- | ---: |
| CPU, implicitfast | No / no | 0 |
| CUDA, discrete | Yes / yes | 2.61 × 10⁻⁸ |
| CUDA, Steel | Yes / yes | 1.54 × 10⁻¹⁰ or less |

## Composition test

The [shared rollout](../../tests/integration/test_component_isolation.py)
uses `pd_joint_delta_pos` with seed 23 and per-world command sequences
from seed 33. It saves an episode, steps again, resets selected worlds,
checks truncation on a mixed batch, restores, replays, redraws the episode
and rebuilds the scene. With an asset recorder, the rebuild must retain the
same manifest digest. With vision, the 64 × 48 front and wrist sensors
produce RGB, depth, segmentation and organized point clouds. The test
checks every world's shape, finiteness and label membership. It saves
world zero's pixels at initialization, snapshot, restore and rebuild for
direct comparison.

The experiment covered CPU and CUDA, three solver configurations and batch
sizes 1, 3, 16 and 64. Each cell ran the state task, assets alone, vision
alone and both features, then repeated the four modes in reverse order.
That gives 192 short runs. Each uses the same world-zero commands across
batch sizes. The CUDA camera runs requested graph capture.


[Component differences](integration-composition.csv) are maxima of
absolute elementwise differences across the tested traces. State entries
mix units. The comparison uses the first state-only run as reference and
also compares each mode with its own repeat. The replay column compares
the action after snapshot restore to its original execution.

| CUDA integrator | Modes vs first state-only | State-only repeat | Largest within-mode repeat | Replay |
| --- | ---: | ---: | ---: | ---: |
| implicitfast | 2.258e−6 | 2.258e−6 | 2.265e−6 | 2.239e−6 |
| discrete | 4.372e−6 | 4.357e−6 | 4.357e−6 | 5.732e−7 |
| Steel | 2.980e−8 | 2.408e−8 | 2.980e−8 | 6.938e−9 |

- CPU traces agreed exactly across modes and repeats at every tested batch
  size. On both devices the initial and rebuilt states, subsequent random
  redraw, clocks, termination, truncation and task flags matched.
- The retained RGB and segmentation arrays matched. Depth and point cloud
  differences on CUDA were at most 4.48e−8 m. World zero's state after
  the second command differed from the single-world run by at most 6.71e−8.
- The maxima are descriptive. In particular, the CUDA `discrete` difference
  across modes was slightly larger than the largest same-mode repeat. Two
  repeats do not establish a numerical bound, statistical equivalence or
  long-horizon determinism.

## Replay the same trained policies

Use the earlier [PPO checkpoints](README.md) trained for 9,984,000
environment steps with the KL setting. The eight policies cover `discrete`
and Steel with 512 articulation rows and training seeds 7, 8, 9 and 17.
Each uses the mean action with the same action transform, the 42-value
native state, `pd_joint_delta_pos`, 100 Hz physics and 20 Hz control.
Evaluate all 50 actions without automatic reset. A policy never receives
the camera data in this comparison.

For each training seed 7, 8 and 9 use the same held-out bank 32017 of 64
initial states. Each count below is out of 192 policy–start combinations.
The two repeats reuse those starts. Seed 17 uses a separate bank 62047 and
stays separate in the [per-run table](integration-held.csv). The table
records the policy, start bank and initial state hashes. `stable_any`
requires a grasp and height of at least 40 mm for five consecutive controls.
`lost` means success at some point but failure at the horizon.

The archive called `original` uses the production files from `75836858`.
The only difference in that test checkout was the Gymnasium test isolation.
`state` uses the integrated task alone. `vision` also verifies the asset
manifest and captures both cameras with all four channels at all 51
boundaries. Initial states, first actions and input digests matched for each
policy across the three conditions. Recomputing the reward from the native
state gave zero maximum difference. The scorer also checked the success
condition and truncation time independently.

| Solver and mode | Ever successful, repeats 1 / 2 | Successful at step 50, repeats 1 / 2 | Step-50 outcomes that changed on repeat |
| --- | ---: | ---: | ---: |
| discrete, original | 190 / 190 | 188 / 189 | 1 |
| discrete, state | 189 / 190 | 186 / 187 | 1 |
| discrete, vision | 189 / 190 | 187 / 189 | 2 |
| Steel, original | 187 / 184 | 152 / 151 | 39 |
| Steel, state | 186 / 190 | 155 / 158 | 41 |
| Steel, vision | 189 / 185 | 167 / 146 | 41 |
| Ordered Steel, state | 186 / 186 | 141 / 141 | 0 |
| Ordered Steel, vision | 186 / 186 | 141 / 141 | 0 |

The [paired comparisons](integration-agreement.csv) track changed world
outcomes as well as totals with ordinary solver settings. Between the two
integrated modes, 1–3 outcomes changed for `discrete` and 33–47 for Steel,
depending on the pair of repeats. Repetition alone already changed 41
Steel outcomes in each mode. This evidence does not isolate a camera
effect. Short state agreement does not predict retention at step 50.

For a separate control, `deterministic_solve=True` enabled ordered contacts
and Steel reported `RUN_TO_RUN`. All recorded native states, actions,
rewards, terminations and truncations matched across the two modes and their
repeats for all four policies. Training seeds 7, 8 and 9 ended with 50,
42 and 49 successes respectively. Seed 17 ended with 53 of 64. Ordering
made this particular replay repeatable while the three-seed endpoint total
was below the ordinary runs. The default stays unchanged. Cross-device
and cross-version determinism remain open.

The short update checks and policy evaluations started no new large
training series. They do not establish sample efficiency, explain the reward
and optimization contributions, or qualify a policy trained on images.

## Regression and release boundary

Reproduce the focused tests in environments containing the corresponding
development and optional packages. Use a working Linux graphics setup for
the opt-in software rendering checks.

```bash
python -m pytest -q tests/integration tests/parity/test_stackcube_onset.py \
  tests/parity/test_stackcube_carry.py -m "not gpu_sim"
python -m pytest -q tests/integration tests/vision -m gpu_sim
ruff check mani_skill benchmarks tests examples
pyright
```

The development scope covers homogeneous rigid worlds, the native state
task and explicitly selected asset recording and calibrated cameras. The
single-world Gymnasium wrapper remains optional. The [vision
guide](../vision/README.md) lists renderer and sensor limitations. Native
`obs_mode="rgb"` and `render_mode="rgb_array"` remain unsupported. Request
those modes through the visual wrapper.

Treat Steel, capacity choices, ordered GPU execution and cross-solver
transfer as experimental. The asset recorder verifies the actual file
evidence it collects during construction. Procedural geometry, delayed
resource reads and renderer uploads need separate evidence. Heterogeneous
actor replication, general deformable physics, coupled solvers and an
independent MS4 PhysX backend remain open. No viewer compatibility or
exclusive-GPU throughput claim follows from these runs.
