"""Independent entry point for a CPU-only replay, including a destructive private copy."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.slow
def test_relocated_pickcube_and_negative_control(tmp_path: Path):
    pytest.importorskip("newton")
    pytest.importorskip("mujoco_warp")
    root = Path(__file__).parents[2]
    out = tmp_path / "experiment"
    cmd = [
        sys.executable,
        "-m",
        "examples.assets.reproduce_pickcube",
        "--out",
        str(out),
    ]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(root), os.getenv("PYTHONPATH", "")]),
        "MS_ASSET_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "TMPDIR": str(tmp_path),
    }

    def run(*args: str, success: bool = True) -> str:
        p = subprocess.run(
            [*cmd, *args],
            env=env,
            cwd=tmp_path,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=300,
        )
        assert (p.returncode == 0) == success, p.stdout[-3000:]
        return p.stdout

    run()
    summaries = json.loads((out / "comparison.json").read_text())
    assert summaries["compiled_solver"] == "SolverMuJoCo"
    assert len(summaries["source_context"]["package_python_sha256"]) == 64
    assert summaries["worlds"] == 2 and not summaries["vision"]
    assert summaries["max_abs_state_error"] <= 2e-5
    assert summaries["rebuild"]["previous_build"] == 0
    assert not summaries["rebuild"]["topology_changed"]
    assert summaries["rebuild"]["positive_io"] is None
    assert summaries["negative_control"]["path"] == "table.glb"
    assert "expected SHA-256" in summaries["negative_control"]["errors"][0]
    assert len(summaries["captures"]) == 2
    assert all(row["files"] is None for row in summaries["read_windows"])
    result = run("--verify")
    assert (
        json.loads(result.splitlines()[-1])["comparison_sha256"]
        == summaries["comparison_sha256"]
    )
    assert "FileExistsError" in run(success=False)
    for side in ("original", "relocated"):
        data = json.loads((out / side / "run.json").read_text())
        assert data["metadata"]["verified_original_before_build"] == (
            side == "relocated"
        )
        assert str(tmp_path) not in json.dumps(data)
    from mani_skill.asset_manager._io import digest

    # A consistent outer checksum cannot replace evidence for the exact byte flip.
    index = out / "comparison.json"
    original_index = index.read_bytes()
    summaries.pop("comparison_sha256")
    summaries["negative_control"]["changed_sha256"] = "0" * 64
    summaries["comparison_sha256"] = digest(summaries)
    index.write_text(json.dumps(summaries))
    assert "invalid negative control" in run("--verify", success=False)
    index.write_bytes(original_index)
    samples = out / "relocated/samples.npz"
    samples.write_bytes(samples.read_bytes() + b"changed")
    assert "sample file SHA-256" in run("--verify", success=False)
