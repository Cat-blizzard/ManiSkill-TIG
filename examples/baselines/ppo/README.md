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
terminates on success and reaches its time limit at 50 control steps. Either
flag can signal a reset. The trainer bootstraps timeouts from the final
observation and resets the finished worlds using
`reset(options={"env_idx": ...})`. Partial reset returns a full batch and
preserves the episode state of the other worlds.

```sh
CUDA_VISIBLE_DEVICES= python -m pytest -q tests/envs/test_pick_cube_training.py
python -m pytest -q tests/examples/test_train_ppo.py
```
