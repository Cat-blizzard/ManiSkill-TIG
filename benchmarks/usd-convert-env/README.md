# USD converter environment

The USD import's oracle 3 compares a robot read from its URDF or MJCF with the same
robot converted to USD by Newton's converters. The converters need packages MS4's own
environment cannot have (mujoco-usd-converter 0.11.0 needs mujoco-core 4.1, MS4 uses
MuJoCo 3.17), so they live in this environment:

| Package | Version | Converts |
|---|---|---|
| urdf-usd-converter | 0.4.0 | MS4's Panda (`mani_skill/assets/robots/panda/panda_v2.urdf`) |
| mujoco-usd-converter | 0.11.0 | ManiSkill 3's Ant and Humanoid (`tests/assets/mjcf/ms3/`) |
| tinyobjloader | 2.0.0rc13 | pinned: 2.0.0 (2026-12-05) dropped `ObjReader`, which urdf-usd-converter 0.4.0 imports |

The MJCF converter is run from a temporary copy of the locked package with
`mujoco-usd-converter-0.11.0.patch` applied. The source change keeps the final
orientation in double precision and writes the additional `PhysicsFilteredPairsAPI`
relationships required by MuJoCo's weld-group filtering. Explicit MJCF geom
`<pair>` definitions remain outside the upstream converter's supported inputs.

```
cd benchmarks/usd-convert-env
uv sync --frozen
cd ../..
benchmarks/usd-convert-env/.venv/bin/python benchmarks/usd-convert-env/convert.py
benchmarks/usd-convert-env/.venv/bin/python benchmarks/usd-convert-env/check_mjcf_conversion.py
```

`convert.py` rewrites `tests/assets/usd/converted/{panda,ant,humanoid}` and checks that
no file names the folders of the machine it ran on. The converters' warnings are
expected: urdf-usd-converter does not convert the Panda's visual meshes (GLB), and
mujoco-usd-converter skips the MJCF files' builtin textures, lights, cameras and
sensors. The files are only regenerated when the converters or the sources change; the
checks themselves run in MS4's environment and do not need this one.
