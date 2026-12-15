# PickCube state PPO

Install ManiSkill with the Newton extra and PyTorch for the device you plan to
use. Run the example from the repository root.

```sh
python -m examples.baselines.ppo.ppo --device cpu --num-envs 2 \
    --rollout-steps 52 --updates 1 --seed 7 --output-dir runs/pickcube-cpu

CUDA_VISIBLE_DEVICES=2 python -m examples.baselines.ppo.ppo --device cuda \
    --num-envs 16 --rollout-steps 64 --updates 2 --seed 7 --output-dir runs/pickcube-gpu2

CUDA_VISIBLE_DEVICES=3 python -m examples.baselines.ppo.ppo --device cuda \
    --num-envs 16 --rollout-steps 64 --updates 2 --seed 7 --output-dir runs/pickcube-gpu3
```

The output directory must be new. It receives a run configuration, one JSON
metrics record per update, and a policy checkpoint. Each update records the
sample count, episode outcomes, resets, losses, and change in policy weights.
These short runs verify the training pipeline. Comparing steps to convergence
with ManiSkill 3 uses a separate, longer experiment.

## Environment interface

The example uses `mani_skill.envs.make("PickCube-v1", obs_mode="state")`.
The default Panda uses `pd_joint_pos`, with seven arm targets and one gripper
command. The policy maps its bounded output to the environment's
`single_action_space`. Both single-world and many-world observations have a
leading world axis. Each flat state has 42 float32 fields, including
proprioception, the grasp flag, the tool and cube poses, the goal, and their
relative positions. Poses use `xyzw` quaternions. `state_dict` exposes the
corresponding `agent` and `extra` fields.

`step` returns observation, reward, termination, truncation and info. A world
terminates on success and, by default, has a limit of 50 control steps. The
example accepts an explicit experiment limit via `--max-episode-steps`. Either
flag can signal a reset. By default the trainer bootstraps timeouts from the final
observation and resets the finished worlds using
`reset(options={"env_idx": ...})`. Partial reset returns a full batch and
preserves the episode state of the other worlds.

```sh
CUDA_VISIBLE_DEVICES= python -m pytest -q tests/envs/test_pick_cube_training.py
python -m pytest -q tests/examples/test_train_ppo.py
```

### Success and timeout value targets

Both trainers and the paired runner accept `--bootstrap-mode`.

| Mode | Success, including success on the last step | Timeout without success |
|---|---|---|
| `timeout_only` (default, episodic) | `r` | `r + gamma * V(final_obs)` |
| `ms3_final_value` (experiment) | `r + gamma * V(final_obs)` | `r + gamma * V(final_obs)` |
| `absorbing_success` (experiment) | `1 / (1 - gamma)` | `r + gamma * V(final_obs)` |

All three modes stop the advantage trace at either reset flag. A timeout
uses the value of the actual observation before reset. The second mode
isolates the terminal-value choice in the MS3 PPO reference. The third
uses a fixed continuation only on true successful termination. A failed
termination in that mode gets `r`. Both experiments change the objective
used by PPO. The environment reward, evaluation, success criterion and
reset rules stay fixed.

A PickCube-v1 success gives normalized reward 1. With `gamma=0.8`, five
nonterminal rewards of 0.58 have discounted sum 1.95. Immediate success
can have lower episodic return than staying near the goal while moving.
`absorbing_success` treats a success as earning 1 indefinitely, so its
one-step value target is 5 at this discount. No extra environment steps
are taken. This diagnostic requires `0 <= gamma < 1` and a normalized
success reward of 1. It does not prescribe a task reward or an optimizer
setting for other environments.

Record the mode when comparing curves. `mean_termination_advantage`
reports the unnormalized mean at true terminations (`null` when there
are none). `termination_bootstraps` counts learned value continuations at
termination. `absorbing_successes` counts fixed success continuations.
Episode returns and reward means use the original rewards in all cases.

## Paired PhysX and Newton runs

Use the separate MS3 environment in `benchmarks/ms3-env` for PhysX. Its
interpreter must resolve ManiSkill 3.0.1, while the interpreter launching
`compare.py` must resolve this checkout with the Newton dependencies. If the
runtimes need different `PYTHONPATH` values, use a launcher for the MS3
interpreter that sets its own import path. Use the same PyTorch build in both
runtimes.

Even with `render_backend="none"`, MS3 PickCube constructs a SAPIEN render
material. On the tested headless Linux host, an empty `CUDA_VISIBLE_DEVICES`
and automatic Vulkan driver selection caused a native crash during
`build_cube`. If Mesa's software Vulkan driver is installed, select its ICD
for the CPU comparison process. Verify the manifest path on the host first.

```sh
CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json \
  python -m examples.baselines.ppo.compare --device cpu --ms3-python "$MS3_PYTHON" \
    --updates 1 --rollout-steps 2 --num-minibatches 1 --update-epochs 1 \
    --eval-every 1 --max-episode-steps 2 --output-dir runs/pickcube-cpu-pair
```

This two-step check exercises both adapters. It cannot assess learning.

```sh
CUDA_VISIBLE_DEVICES=2 python -m examples.baselines.ppo.compare \
    --ms3-python "$MS3_PYTHON" --output-dir runs/pickcube-delta-7 --seed 7
```

The comparison defaults to 100 Hz physics, 20 Hz control and a 2.5-second
episode (50 control steps). Changing the control frequency preserves the
2.5-second limit. For example, to compare with the Newton discrete integrator
at 240 Hz physics and 60 Hz control, both backends get 150 control steps:

```sh
CUDA_VISIBLE_DEVICES=2 python -m examples.baselines.ppo.compare \
    --ms3-python "$MS3_PYTHON" --output-dir runs/pickcube-discrete-240-60 \
    --sim-freq 240 --control-freq 60 --episode-seconds 2.5 \
    --newton-integrator discrete
```

Use `--max-episode-steps 50` in place of `--episode-seconds` to evaluate the
50-control-step task limit at 60 Hz (about 0.83 simulated seconds).
An episode duration must correspond to a whole number of control steps.
The time limit applies to both the training and held-out evaluation environments.
The 50-step PPO rollout per update is a separate sampling setting. Each run
records the effective frequencies, steps per control update, episode limit and
simulated duration in `config.json`; the comparison verifies them and writes
them in `summary.json`. The Newton run also records the compiled integrator.

Both backends use the same trainer, matching action bounds, and normalized
dense reward.
The comparison defaults to `pd_joint_delta_pos`, the arm control mode in the
MS3 PPO example. Use `--control-mode pd_joint_pos` for the absolute-target
comparison. The training environments use their native reset samplers, which
have the same task ranges and can draw different initial states from the same
seed.

Independent evaluation uses the deterministic policy mean and a fixed seed, with
32 episodes by default. A run reaches the success target after two consecutive
evaluations at or above 80%. The pair summary records the confirming sample
count and elapsed time when reached. The run folders include the complete
evaluation curves, configurations, and checkpoints. Compare samples to target
across training seeds. Wall time also includes the environment and trainer
interfaces used by this example.

Paired runs require at least one evaluation world. The default CUDA schedule
requires an even number of training worlds so each 50-step rollout divides
into four minibatches.
The summary records the MS4 commit and checks for changes under `mani_skill`,
`examples/baselines/ppo`, `pyproject.toml`, and `uv.lock`. A modified checkout
also saves the tracked changes in `source.patch` and lists SHA-256 hashes for
untracked Python modules. Keep those modules alongside the run for reproduction.

For 1,024,000 samples per backend with the 2.5-second horizon, run each seed
in a separate directory. The 150-control-step horizon spans three rollouts.

```sh
for seed in 7 8 9; do
    python -m examples.baselines.ppo.compare --ms3-python "$MS3_PYTHON" \
        --output-dir "runs/discrete-$seed" --seed "$seed" --num-envs 128 \
        --updates 160 --eval-every 16 --eval-num-envs 32 --sim-freq 240 \
        --control-freq 60 --episode-seconds 2.5 --newton-integrator discrete
done
```


## Reproducible comparisons

The Newton entries `runtime` and `eval_runtime` in `config.json` are live
[environment reports](../../../maniskill_3_to_maniskill_4_migration.md).
For example, check `runtime.simulation.compiled.integrator`,
`runtime.simulation.collision_refresh_hz` and `runtime.episode.seconds`.
The paired summary keeps the reports and identifies the source revision.

In standalone MuJoCo Warp runs, `--iteration-warnings summary` enables
capacity checking and collects iteration-limit flags without individual
device prints. Training and evaluation each report their own totals in
`final_runtime.json` under `simulation.iteration_flags_since_compile`.
Contact and constraint overflows still raise. Omit the flag for the
backend's usual warnings. Steel and PhysX reject this option.

The sample count is `num_envs * rollout_steps * updates`. Log the exact
arguments when reproducing a historical run. The comparison accepts
`--update-epochs`, `--num-minibatches`, `--learning-rate`, `--gamma` and
`--gae-lambda` for both backends. The experiment flag
`--newton-collide-every-substep` changes only the Newton collision schedule.
The standalone Newton trainer uses `--collide-every-substep`. Use separate
output directories for each condition.

`transitions_to_threshold` is the first single evaluation at the threshold.
`transitions_to_sustained_threshold` is the confirming sample count after
two successive qualifying evaluations. A missing result is `null`.
For that same confirming update the paired summary reports both
`elapsed_to_sustained_seconds` (training-loop wall time including evaluations)
and `training_to_sustained_seconds` (minus time spent evaluating the policy).
The latter includes training-loop overhead such as logging. The separate
`process_elapsed_seconds` includes startup and shutdown. These times refer
to different intervals and should be compared with the same evaluation schedule.
Reusing a fixed evaluation set helps compare checkpoints. Assess the final
policy independently on new initial states before reporting generalization.


### PhysX reset checks

When an adapter performs partial resets or clears stale grasp samples it
writes `physx_train_reset_audit.json` or `physx_eval_reset_audit.json` on close.
The two files distinguish roles even with matching batch sizes and reset
patterns. Older runs used `physx_reset_audit.json` or
`physx_full_reset_audit.json` based on reset type and could lose one role.

The MS3 3.0.1 adapter on CUDA uses `ms3_indexed_root_pose`. The stock
scene writes every Panda's fetched base pose back to PhysX during an
indexed reset. Repeating this operation can move a fixed base even without
a simulation tick. The adapter uses SAPIEN's indexed root-pose calls in
both reset stages. Other channels retain MS3's masked initialization and
full-buffer submission. In [SAPIEN 3.0.3](https://github.com/haosulab/SAPIEN/blob/3.0.3/src/physx/physx_system.cpp#L802-L895),
the indexed joint-position overload uses the supplied count with the
default index buffer. It cannot select arbitrary joint rows here.

The adapter checks unselected scene state, controls and elapsed steps
exactly. Only after those checks can it reuse a same-time TCP pose and
relative position affected by a bounded float32 FK reread. It rejects
other changes. A reset world has no contact sample until its next solve,
so a stale grasp from the previous episode is cleared. The output directory
contains the reset audit when these checks or corrections were triggered.
This adapter is distinct from a stock MS3 run. It leaves the installed
package and global environment registry unchanged.

```sh
CUDA_VISIBLE_DEVICES=0 "$MS3_PYTHON" examples/baselines/ppo/check_physx_resets.py \
    --num-envs 1024 --resets 200
```

For CPU PhysX on machines with a GPU, leave a usable rendering device
visible to SAPIEN during construction. Some builds still create a render
material for the cube when headless. In MS3 3.0.1 with SAPIEN 3.0.3 on
Linux, hiding all GPUs without a usable Vulkan driver caused a native crash
inside `build_cube` even with `render_backend="none"`. On a headless machine
with Mesa lavapipe installed, we verified this per-process alternative.
Substitute the ICD manifest path on your machine. Newton's CPU smoke test
has no SAPIEN dependency.

```sh
CUDA_VISIBLE_DEVICES= VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json \
    "$MS3_PYTHON" examples/baselines/ppo/physx.py --device cpu --num-envs 1 \
    --rollout-steps 8 --num-minibatches 2 --update-epochs 2 --updates 1 \
    --max-episode-steps 4 --control-mode pd_joint_delta_pos \
    --sim-freq 100 --control-freq 20 --eval-num-envs 0 --output-dir runs/physx-cpu
```


### Solver choice and late-training diagnostics

Use `--solver steel` with the standalone trainer and `--newton-solver steel`
with `compare.py` to opt into Newton 1.8 Steel. Omit `--integrator` and
`--newton-integrator` on that path. Set `--steel-rows` to increase the
articulation row capacity, or `--steel-deterministic-solve` to request sorted
collision contacts and repeatable solver row order. These options require
Steel and apply only to the Newton side of a comparison. Training and
evaluation use separate environments. Inspect `config.json` before training
and `final_runtime.json` after a successful Newton run for capacity and
solver readback. Hardware, material friction mixing, drive discretization,
velocity limits and angular damping can affect transfer.

In a 1024-world PickCube run, one world requested 265 articulated rows
with a capacity of 256 during the first million samples.
Use `--steel-rows 512` for that experiment. Discard runs containing dropped constraints
and check the watermarks for each new scene or policy.

For a short Linux CPU check, use a fresh output path.

```sh
python -m examples.baselines.ppo.ppo --device cpu --solver steel \
    --control-mode pd_joint_delta_pos --num-envs 2 --rollout-steps 4 \
    --updates 1 --num-minibatches 2 --update-epochs 1 \
    --output-dir /tmp/pick-steel-smoke
```

Keep the [three terminal targets](#success-and-timeout-value-targets)
separate in results. A policy can spend many steps in the
goal region with joint speed above the stop threshold and earn a high
episode return. Inspect success, terminal advantages and final-state
performance alongside returns.

The trainer records minibatch estimates of KL divergence, clipping fraction,
mean latent standard deviation, actual optimizer steps and early stopping.
`--target-kl 0.1` tests the threshold in the selected MS3 reference. The
default has no KL cutoff. The estimate uses the sampled latent action and
the policy ratio before each optimizer step. A minibatch above the threshold
is counted in the KL metrics. Its update and the remaining minibatches of
that rollout are skipped. Compare actual optimizer work as well as sample
counts. An earlier sustained threshold does not guarantee success at the
final checkpoint.
