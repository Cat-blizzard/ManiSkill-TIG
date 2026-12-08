# Provenance

These files are a subset of ManiSkill 3's SO100 robot assets.

- Source: https://github.com/haosulab/ManiSkill, path `mani_skill/assets/robots/so100`
- Commit: `62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3`
- Copied: 2026-12-08
- License: Apache License 2.0, see `LICENSE` (copied from the source). ManiSkill 3 derived
  the assets from https://github.com/TheRobotStudio/SO-ARM100; `README.md` (copied from
  the source) lists its changes.
- Changes: whitespace only. The repository's pre-commit hooks (trailing-whitespace,
  end-of-file-fixer) removed trailing whitespace from the text files and made each end
  with one newline; nothing else differs. The table gives each upstream file's sha256
  and whether the copy here is byte-identical.

Only the files `so100.urdf` uses are copied, with the SRDF, the license and the readme.
SAPIEN's convex hull caches (`*.convex.stl`) are left out.

| File | Upstream sha256 (first 16 hex digits) | Identical |
|---|---|---|
| `LICENSE` | `43070e2d4e532684` | no (whitespace) |
| `README.md` | `d4e1ef23f23333b9` | yes |
| `meshes/Base.stl` | `bb8afb0303c0125f` | yes |
| `meshes/Base_Motor.stl` | `aac4485d448eca41` | yes |
| `meshes/Fixed_Jaw.stl` | `5528867073033eaa` | yes |
| `meshes/Fixed_Jaw_Motor.stl` | `0321bfb902d5a119` | yes |
| `meshes/Fixed_Jaw_part1.ply` | `2ca8d408c3a365ba` | yes |
| `meshes/Fixed_Jaw_part2.ply` | `b79f3f2ae5383513` | yes |
| `meshes/Lower_Arm.stl` | `a04511bc65cbb702` | yes |
| `meshes/Lower_Arm_Motor.stl` | `07368fa4c50dea70` | yes |
| `meshes/Moving_Jaw.stl` | `6d9c923024c75e6f` | yes |
| `meshes/Moving_Jaw_part1.ply` | `d22c61d563b3d386` | yes |
| `meshes/Moving_Jaw_part2.ply` | `5e4048f4b042ae49` | yes |
| `meshes/Moving_Jaw_part3.ply` | `24b177321c277e30` | yes |
| `meshes/Rotation_Pitch.stl` | `4a1476f57d28d2c0` | yes |
| `meshes/Rotation_Pitch_Motor.stl` | `f4fbcf18d8f2e91d` | yes |
| `meshes/Upper_Arm.stl` | `d97ad37c90400fe3` | yes |
| `meshes/Upper_Arm_Motor.stl` | `bafdb2cb9e9a884e` | yes |
| `meshes/Wrist_Pitch_Roll.stl` | `58e83ce1c8b24e1f` | yes |
| `meshes/Wrist_Pitch_Roll_Motor.stl` | `89ac3fb1d2536fa4` | yes |
| `so100.srdf` | `9427865a7733cf58` | no (whitespace) |
| `so100.urdf` | `dee987ca9b5a7e96` | no (whitespace) |
