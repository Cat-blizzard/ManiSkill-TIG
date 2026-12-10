# Robots converted to USD

Made by `benchmarks/usd-convert-env/convert.py` with urdf-usd-converter 0.4.0 and
mujoco-usd-converter 0.11.0 (see `benchmarks/usd-convert-env/README.md`); not edited
by hand (`convert.py` only drops the empty line USD writes at the end of a text layer).

| Folder | Source |
|---|---|
| `panda/` | `mani_skill/assets/robots/panda/panda_v2.urdf` (without its visual meshes, which are GLB) |
| `ant/` | `tests/assets/mjcf/ms3/ant.xml` |
| `humanoid/` | `tests/assets/mjcf/ms3/humanoid.xml` |

Each folder is the converters' default layout: `<name>.usda` is the asset interface
layer, which payloads `Payload/Contents.usda`, which sublayers the geometry, physics
and material layers. `benchmarks/layers/usd_import.py` (oracle 3) reads each robot from
here and from its source and compares the two.
