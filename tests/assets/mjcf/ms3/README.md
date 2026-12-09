# ManiSkill 3's MJCF models

Copied from the `mani-skill` 3.0.1 wheel, which adapted them from DeepMind's
dm_control suite. Both projects are Apache-2.0. Only whitespace was changed: trailing
spaces are removed and every file ends with one newline (the canonical XML is the
same).

| File | Source in the 3.0.1 wheel |
|---|---|
| `ant.xml` | `mani_skill/envs/tasks/control/assets/ant.xml` |
| `cartpole.xml` | `mani_skill/envs/tasks/control/assets/cartpole.xml` |
| `hopper.xml` | `mani_skill/envs/tasks/control/assets/hopper.xml` |
| `humanoid.xml` | `mani_skill/assets/robots/humanoid/humanoid.xml` |
| `common/` | `mani_skill/envs/tasks/control/assets/common/` (the same as `mani_skill/assets/robots/humanoid/common/`) |

`hopper_mujoco.xml` is `hopper.xml` without its `<joint name="fix_toe2heel"
type="fixed"/>` line. `type="fixed"` is a ManiSkill 3 extension that MuJoCo does not
compile; a body without joints is welded to its parent, which is what the line meant.
ManiSkill 3 reads `hopper.xml`, MS4 reads `hopper_mujoco.xml`.

`benchmarks/layers/compile_parity.py` compares what MS4 and ManiSkill 3 build from these
files, and `benchmarks/layers/mjcf_import.py` compares MS4 with MuJoCo on them.
