# ManiSkill 3 planning environment

ManiSkill 3.0.1's motion planner, mplib 0.1.1, crashes (segmentation fault) as soon as
it builds a planner with numpy 2, which the reference environment in `../ms3-env` has.
This environment is the same apart from numpy < 2 and the packages that need it:
numpy 1.26.4, scipy 1.17.1, contourpy 1.3.3, opencv-python 4.11.0.86. It is only used
to plan (`benchmarks/ms3/run.py grasp_plan`); every other ManiSkill 3 result, including
the replays of the plan, comes from `../ms3-env`.

```
cd benchmarks/ms3-plan-env
uv sync --frozen
export MS_ASSET_DIR=/path/to/ms3-assets
```

Then pass `--ms3-plan-python benchmarks/ms3-plan-env/.venv/bin/python` to
`benchmarks.report` together with `--ms3-python`.
