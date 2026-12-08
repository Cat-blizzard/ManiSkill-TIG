# ManiSkill 3 reference environment

`pyproject.toml` and `uv.lock` pin the environment the reference data in
`../reference/ms3-3.0.1` was recorded with: Python 3.12, mani-skill 3.0.1,
sapien 3.0.3, torch 2.8.0 (CUDA 12.8 wheels from PyPI).

```
cd benchmarks/ms3-env
uv sync --frozen
export MS_ASSET_DIR=/path/to/ms3-assets   # ManiSkill 3 downloads robot assets here
```

The xArm6 assets are not in the ManiSkill 3 wheel. ManiSkill 3 downloads them into
`MS_ASSET_DIR` on first use (`ManiSkill-XArm6` v0.1.1).

On a machine with a slow connection to PyPI, download the wheels elsewhere, copy them
over and install from that folder only, for example
`uv sync --frozen --no-index --find-links <dir>`; every wheel is still checked against
the sha256 in `uv.lock`.
