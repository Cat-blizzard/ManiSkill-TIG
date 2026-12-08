# Provenance

These files are a subset of the ManiSkill xArm6 robot assets.

- Source: https://github.com/haosulab/ManiSkill-XArm6
- Tag: `v0.1.1`, commit `438e7e4ecbdc0b21e2c2e24d7b19a731d98599bf`
- Archive: https://github.com/haosulab/ManiSkill-XArm6/archive/refs/tags/v0.1.1.zip
  (sha256 `39937dd015a4c8cadb6328633207056f4ab123d480bd137fb79732dc4e29f836`), the archive
  ManiSkill 3 downloads for the `xarm6` asset id
- Copied: 2026-12-08
- License: Apache License 2.0, see `LICENSE` (copied from the source)
- Changes: whitespace only. The repository's pre-commit hooks (trailing-whitespace,
  end-of-file-fixer) removed trailing whitespace from the text files and made each end
  with one newline; nothing else differs. The table gives each upstream file's sha256
  and whether the copy here is byte-identical.

Only the files `xarm6_nogripper.urdf` uses are copied, with the SRDF, the material file
of `collision/link2_vhacd2.obj`, the license and the readme. The Robotiq and Allegro
variants and SAPIEN's convex hull caches (`*.convex.stl`) are left out.

| File | Upstream sha256 (first 16 hex digits) | Identical |
|---|---|---|
| `LICENSE` | `c71d239df91726fc` | yes |
| `README.md` | `7d49a8f064ef0033` | no (whitespace) |
| `collision/base_vhacd.obj` | `4e64122a1689aa82` | no (whitespace) |
| `collision/link1_vhacd.obj` | `8cb5eceaa5fccafa` | no (whitespace) |
| `collision/link2_vhacd2.mtl` | `fdbc8ef1d184ea57` | yes |
| `collision/link2_vhacd2.obj` | `2fc7451ef8b21d2c` | yes |
| `collision/link3_vhacd.obj` | `932799e003864509` | no (whitespace) |
| `collision/link4_vhacd.obj` | `5907222062d2528b` | no (whitespace) |
| `collision/link5_vhacd.obj` | `10250a224167c8e1` | no (whitespace) |
| `visual/base.stl` | `d3d61f2888bc39ee` | yes |
| `visual/link1.stl` | `103a81f9f00c2172` | yes |
| `visual/link2.stl` | `20ef55e34f8a63bb` | yes |
| `visual/link3.stl` | `f1503bc0c1fe8d39` | yes |
| `visual/link4.stl` | `2a9952085fef9104` | yes |
| `visual/link5.stl` | `bfca01aae4255803` | yes |
| `visual/link6.stl` | `b90cb1b373e65c03` | yes |
| `xarm6_nogripper.srdf` | `b27dffc048666c93` | no (whitespace) |
| `xarm6_nogripper.urdf` | `22246601114e9454` | no (whitespace) |
