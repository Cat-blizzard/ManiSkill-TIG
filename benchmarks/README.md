# MS4 consistency and speed benchmarks

These scripts compare ManiSkill 4 (Newton, MuJoCo Warp) with ManiSkill 3.0.1 (SAPIEN,
PhysX CPU and GPU) and write one Markdown report.

## Run

From the repository root, in the MS4 environment:

```
python -m benchmarks.report --suite quick            # about 10 minutes, for every PR
python -m benchmarks.report --suite full             # everything
python -m benchmarks.report --suite quick --gpu 2    # pick the physical GPU
```

The report goes to `../ms4-work/reports/parity-<commit>.md` if that folder exists, else
to `./parity-<commit>.md`; `--out` overrides it. A JSON file with the same name holds
the summary table.

The report only states results: its exit code is non-zero only if a section failed to
run. What fails CI are the tests in `tests/parity`.

## Layout

| Path | What |
|---|---|
| `report.py` | Command entry point |
| `tolerances.py` | Every tolerance and where it comes from |
| `common/` | Record serialization, run information, timing |
| `scenes/` | Scene definitions, written once with MS4 builders |
| `layers/` | MS4 runs and comparisons, one module per report section |
| `ms3/` | The ManiSkill 3 side; runs inside a ManiSkill 3 environment |
| `reference/ms3-3.0.1/` | Stored ManiSkill 3 results and `MANIFEST.json` |
| `ms3-env/` | `pyproject.toml` and `uv.lock` of the ManiSkill 3 environment |

## The ManiSkill 3 side

ManiSkill 3 and ManiSkill 4 are both the package `mani_skill`, so they cannot share an
environment. Scenes are exported as JSON (`common/records_io.py`); `ms3/run.py` rebuilds
them in SAPIEN and writes its results to files. Robots and URDF files are loaded on both
sides by each version's own URDF loader.

Without `--ms3-python` the report reads the stored results in `reference/ms3-3.0.1`. To
run the ManiSkill 3 side live, or to record new reference data:

```
cd benchmarks/ms3-env && uv sync --frozen          # once
python -m benchmarks.report --suite full \
    --ms3-python benchmarks/ms3-env/.venv/bin/python --record-ms3
```

`--record-ms3` rewrites the reference files and `MANIFEST.json`. Commit reference data
changes on their own, with the reason in the message.
