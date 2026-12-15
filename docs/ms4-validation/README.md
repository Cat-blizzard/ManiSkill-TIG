# Linux reliability checkpoint for ManiSkill 4

For the current development candidate, see the [R3 joint review](joint-r3.zh-CN.md).
It covers runtime recovery, the benchmark comparison, CPU and CUDA replay,
load support, assets, cameras and PPO evaluation. The [R2 review](joint-r2.zh-CN.md)
and the tables below retain their original conditions and verdicts.

**13 December 2026 · Development snapshot.** The tested core revision is
`31d901be7654a64c8213a9bb6f3e347608b0681e`. This directory adds documentation
and aggregate measurements. Historical runs retain their original conditions.
The evidence supports keeping the current defaults. Release qualification is open.

A later [integrated PickCube workflow](integration.md) brings together the
core, verified asset records and visual sensors. The figures below remain
the original core checkpoint.

## Supported scope

- Headless Linux with Newton 1.8.0, MuJoCo and MuJoCo Warp 3.17.0, Warp 1.19.0.
  We exercised `Empty-v1` and Panda `PickCube-v1` on CPU and CUDA with state
  observations, homogeneous batches and indexed resets. PickCube defaults to
  `pd_joint_pos`, `implicitfast`, 240 Hz simulation, 60 Hz control, 50 actions
  and one collision refresh per control step. `discrete` and substep collision
  refresh are explicit options.
- Use `env.get_runtime_config()` to compare requested, configured and compiled
  values. See the [runtime contract](../../maniskill_3_to_maniskill_4_migration.md)
  for frames, action bounds, the optional single-world Gymnasium wrapper and
  last-physics-step contact forces. PickCube snapshots cover all worlds of the
  same instance. An exact restored observation does not guarantee identical
  future GPU trajectories.
- `newton.steel:cpu` and `newton.steel:cuda` are experimental. The 512
  articulation rows used here apply to the measured workload. Check capacity
  for each new model. Material combination, joint limits and integration
  differ between solvers. Push, Pull and Stack below are replay benchmarks.
  PhysX runs through a separate MS3 reference installation.
- Arbitrary heterogeneous replication, deformable simulation and coupled solvers
  remain open. This core checkpoint predates the asset and vision merges.
  See the [combined tests](integration-results.md) for the later candidate.

## What passed

The final core ran on Linux with Python 3.13.5 and an RTX 5090. The separate
PPO and Gymnasium environment used Python 3.12.11.

| Check | Result |
|---|---|
| CPU with menagerie | 663 passed, two skips covered separately, one expected failure for heterogeneous actor replication |
| PPO and Gymnasium | 32 passed, two warnings for unbounded observation space |
| CUDA selection | 74 passed, one optional Gymnasium import skip |
| Explicit CUDA multi-axis test | One passed |
| Ruff and Pyright | Ruff passed. Default Pyright and three targeted checks of 20, 5 and 3 files reported zero errors and warnings. |

The [quick comparison](quick-checks.csv) ran all 68 checks in 920 seconds.
All 64 existing verdicts match the baseline at `200ebca6`. The baseline
combines the original report with reruns of two sections that initially
lacked the MS3 assets. Both had the same revision and reference manifest.
Only the failed sections were replaced. Four new first-impact checks passed.

There were 27 passes, 19 measurements without a pass threshold and 22
persistent tolerance violations. Five violations still lack an explanation
in the report. They concern revolute and prismatic trajectories, drawer
overshoot (3.820 mm against a 2 mm limit), native joint-limit impact and
the 0.2 kg grasp case. No new regressions were detected. The quick suite
does not certify full parity.

## Physical evidence

The [paired Newton probe](../../benchmarks/solver_probe.py) checks initial
model, state, commands and contact candidates before comparing response.
With a free corner under a 50 N load at 240 Hz, penetration exceeded 10 mm
on steps 28, 29 and 46 for MJW implicitfast, MJW discrete and Steel. In the
fixed two-finger fixture a 64 g cube slipped over 40 mm under an additional
12 N downward load on Steel. The two MJW configurations retained it within
that threshold. Neither test establishes a general solver ranking.

[Cross-task replay](cross-task.csv) at `5f136450` includes three repeats and
two world permutations mapped back to recording IDs. Each row counts successes
at the recorded endpoints. `control` and `tick` refer to collision refresh.
On archived Push at 240/60 Hz with control-step refresh, switching from
implicitfast to discrete lost eight recordings and recovered three consistently
across all five runs. Replanning recovered performance on those inputs.
We keep archived, revised and held-out inputs separate.

### StackCube at 240/60 Hz

[Endpoint and settling counts](stackcube.csv) at `1b48a58b` distinguish the
original score from a further 30 control steps holding the last command.
Use `group=all` for the 50 recordings. The loss and gain groups are selected
subsets. `stackBatch` is CPU and `stackGpu` is CUDA. Results below use MJW
discrete with control-step collision refresh.

| Command variation | CPU | CUDA |
|---|---:|---:|
| Archived | 12/50 | 12/50 |
| Wait for the same extra time before opening | 14/50 | 14/50 |
| Revised placement followed by the original six opening actions | 50/50 | 50/50 |

All 38 archived misses failed only the upper cube's linear speed test.
They settled in another one to four control steps. A separate CPU replay
removed the arm after the first opening action and restored the measured
poses and velocities of both cubes. The [release replay](stackcube-release.csv)
reproduced all 50 verdicts five control steps later. The same 38 cubes still
moved upward faster than 10 mm/s. `after_5` counts successes after five
additional steps. `d-tc-` rows vary the time constant in seconds on all
contacts. Those probes do not isolate a single material pair. With
implicitfast, 24 cubes were already at or below 30 mm before opening.
That earlier loss of support remains unresolved.

## PPO and load retention

The [PPO guide](../../examples/baselines/ppo/README.md) describes the shared
trainer. Each policy uses Panda joint deltas, state and normalized dense reward.
The short schedule used 128 worlds, 50 rollout steps, 160 updates, 240/60 Hz
and a 150-action horizon. No group reached two consecutive evaluations at
80% success across 32 episodes. The long schedule changed several factors
together, including the rates, rollout coverage and optimizer schedule.
It used 1,024 worlds, 50 rollout steps, 195 updates, 100/20 Hz and a
50-action horizon. Both horizons span 2.5 seconds.

The last nine training jobs and their evaluations completed. The table pairs
seeds 7, 8 and 9 with 64 shared initial states per seed, bank 32017.
Each cell reports **ever successful / successful at the last action** out
of 192 policy–state pairs. Evaluation continues after first success.
The KL runs use final-state value bootstrapping and `--target-kl 0.1`.
The KL stop skips the current minibatch and remaining minibatches of an
update. Earlier gradients remain applied.

| Engine | Final-state value | With KL stop |
|---|---:|---:|
| MS3 PhysX | 171 / 150 | 190 / 187 |
| MJW discrete | 172 / 163 | 190 / 188 |
| Steel | 188 / 175 | 184 / 151 |

Seed 17 uses bank 62047 separately. Its Steel end count improved from
38 to 52 out of 64. This bank was reused for diagnosis. The KL effect varies
with the seed and solver. We kept the reward, success condition and defaults.

- [Run table](train-runs.csv) and [group table](train-groups.csv) cover 54
  runs and 22 groups. The three PhysX `klpair-raw` repeats have the same
  policy hashes as `finalvalue`. Count those seeds once. The Steel and KL
  runs use the trainer at `5ec6f7fb`, the absorbing-success runs at `5f136450`.
  `source` identifies an archived metrics file. `sha` is the digest of the
  shared run configuration or native event data. `policy_sha` and `initial_sha`
  identify the policy and initial-state bank. All three use SHA-256.
- [Transfers](train-transfer.csv) and [phase counts](phase-summary.csv)
  cover 63 policy and engine combinations including nine transfers.
  `pre_` counts events through first success or timeout. Stable lifting
  requires grasping at a cube height of at least 40 mm for 0.25 s.
  `success` and `end` are episode counts.
- [Post-success branches](post-branches.csv) at `c68f8388` retain episodes
  with actions remaining and identical endpoint verdicts on the original
  trajectory and two unmodified replays. `zero` sends zero arm deltas,
  `anchor` tracks arm angles at first success, and `grip` holds that finger command. Each intervention keeps
  the other recorded inputs. Recovery counts refer to misses and losses
  to hits. Arm intervention helped Steel seed 17 and hurt other seeds.

## Solver diagnostics and remaining checks

MJW keeps backend printing by default. With capacity checks enabled,
`iteration_warnings="summary"` suppresses only the two iteration-limit
print categories. Runtime counters and overflow errors remain active.
In four CPU worlds over 1,920 world physics steps the line search hit its
limit 264 times for discrete and 490 times for implicitfast. State hashes and
counts matched within each integrator across both modes. Repeated CUDA runs
could diverge even with unchanged logging. A limit flag alone cannot establish
the cause of a task failure.

The [throughput table](performance.csv) includes 73 completed measurements.
Use `code`, `run`, workload, command hash, occupancy and retry columns together.
`raw` is an archive identifier. `warnCard` was an isolated print-mask pilot
at `1b48a58b`. Other GPU users affected large batches. Only 22 of 40
confirmation cells ran before the resource guard stopped the job.
The historical full suite hit CUDA capture error 906 in profiling.
The corrected speed section completed separately. At that checkpoint a
full rerun, remaining physics discrepancies and combined asset and vision
checks were still open. See the [later integration results](integration-results.md#cross-task-checks)
and the [benchmark commands](../../benchmarks/README.md).

These tables omit machine paths, model weights, generated scenes and raw logs.
No archived scores or tolerances were replaced by the diagnostic variants.
