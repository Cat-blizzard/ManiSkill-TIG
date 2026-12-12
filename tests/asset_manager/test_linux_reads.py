"""Optional Linux integration test, limited to a newly launched private child."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from examples.assets.linux_reads import _rows, trace_python
from mani_skill.asset_manager import AssetManager, verify_run


def test_positive_completed_reads_only():
    start, stop, target = Path("/begin"), Path("/end"), Path("/example")
    data = b"""
10 read(2</example>, ""..., 12) = 12
10 write(3</begin>, ""..., 1) = 1
10 read(2</example>, "", 5) = 0
10 read(2</example>, "", 1) = -1 EIO (error)
10 pread64(2</example>, ""..., 1, 2) = 1
11 readv(7</example>,  <unfinished ...>
12 read(4</unrelated>, ""..., 3) = 3
11 <... readv resumed>""..., 4) = 4
10 read(2</example>,  <unfinished ...>
12 write(4</end>, ""..., 1) = 1
10 <... read resumed>""..., 4) = 4
"""
    assert _rows(data, (target,), start, stop) == {target: 5}
    with pytest.raises(RuntimeError, match="incomplete"):
        _rows(data, (target,), stop, start)


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux strace")
def test_actual_reads_exclude_scanner(tmp_path: Path):
    tool = shutil.which("strace")
    if tool is None:
        pytest.skip("strace not installed")
    check = subprocess.run(
        [tool, "-qq", "-o", os.devnull, sys.executable, "-c", "pass"],
        capture_output=True,
        check=False,
    )
    if check.returncode:
        pytest.skip("tracing a private child is unavailable on this runner")
    out = tmp_path / "observations.json"
    code = """
import os,sys
from pathlib import Path
from examples.assets.linux_reads import LinuxReads
from mani_skill.asset_manager import AssetRecorder
r=AssetRecorder(history=True,read_observer=LinuxReads())
r.load("table",lambda asset: None)
r.load("table",lambda asset:asset.path.open("rb").close())
def small(asset):
    with asset.path.open("rb",buffering=0) as stream:
        return os.pread(stream.fileno(),7,9)
assert len(r.load("table",small))==7
r.load("table",lambda asset:asset.path.read_bytes())
r.save_run(Path(sys.argv[1]))
"""
    assert trace_python(["-c", code, str(out)]) == 0
    verify_run(out).require_match()
    data = json.loads(out.read_text())
    assert [
        sum(f["bytes"] for f in event["observed_reads"]) for event in data["events"]
    ] == [
        0,
        0,
        7,
        AssetManager().resolve("table").stat().st_size,
    ]
    assert data["resources"][0]["read"] == "positive_io"
    assert data["resources"][0]["io_at"] == [2, 3]
