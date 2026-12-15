"""Check benchmark comparisons and attribution offline, without requiring a GPU."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from benchmarks.vision.matrix import cases
from benchmarks.vision.trace import RANGES, summarize


def test_benchmark_controls() -> None:
    """The scaling, copy and execution sweeps should change only the named variable."""
    gpu = {case.name: case for case in cases("cuda")}
    reference = gpu["rgbd-64"]
    for n in [1, 16, 64, 128, 256]:
        name = f"rgbd-{n}"
        assert gpu[name] == replace(reference, name=name, worlds=n)
    for mode in ["rgb", "depth", "segmentation", "pointcloud"]:
        assert gpu[mode] == replace(reference, name=mode, mode=mode)
    assert gpu["owned"] == replace(reference, name="owned", copy=True)
    assert gpu["eager-display"] == replace(reference, name="eager-display", graph=False)
    assert gpu["eager-both"] == replace(
        reference, name="eager-both", graph=False, eager_physics=True
    )
    assert {c.views for c in gpu.values()} == {1, 2, 3}
    assert not any(c.graph for s in ("cpu", "osmesa") for c in cases(s))


def test_trace_attribution(tmp_path: Path) -> None:
    """Match launches by calling thread and region, then follow async correlations."""
    db = tmp_path / "events.sqlite"
    con = sqlite3.connect(db)
    try:
        con.executescript("""
            CREATE TABLE StringIds(id, value);
            CREATE TABLE ENUM_CUDA_MEMCPY_OPER(id,label);
            CREATE TABLE NVTX_EVENTS(text,textId,start,end,globalTid);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(nameId,correlationId,start,end,globalTid);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(correlationId,copyKind,bytes);
            INSERT INTO StringIds VALUES (1,'cudaMemcpyAsync'), (2,'cudaStreamSynchronize');
            INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (3,'Device-to-Host');
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(1,5000,4,9,99);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (5000,3,777);
        """)
        index = 0
        for zone in sorted(RANGES):
            for _ in range(5):
                start = index * 10
                con.execute(
                    "INSERT INTO NVTX_EVENTS VALUES(?,NULL,?,?,7)",
                    (zone, start, start + 10),
                )
                if zone in ("vision.action_to_host", "vision.numpy"):
                    size = 16 * (8 * 4 if zone.endswith("host") else 64 * 64 * 7)
                    con.execute(
                        "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(1,?,?,?,7)",
                        (index, start + 1, start + 5),
                    )
                    con.execute(
                        "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(?,3,?)",
                        (index, size),
                    )
                elif zone == "vision.explicit_wait":
                    con.execute(
                        "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(2,?,?,?,7)",
                        (index, start, start + 3),
                    )
                index += 1
        con.commit()
        rows = summarize(db)
        assert rows["vision.action_to_host"]["memcpy_bytes"] == {"Device-to-Host": 2560}
        assert rows["vision.explicit_wait"]["host_api_ns"] == {
            "cudaStreamSynchronize": 15
        }
        assert rows["vision.borrow"]["api"] == {}
        con.execute("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE bytes=512")
        con.commit()
        with pytest.raises(ValueError, match="volume"):
            summarize(db)
    finally:
        con.close()


def test_retired_camera_resources() -> None:
    """Observe old rigs and sources through rebuild, duplicate close, reopen and recreation."""
    from benchmarks.vision.stability import exercise

    report = exercise(
        device="cpu", renderer="newton", worlds=1, steps=2, cycles=1, graph=False
    )
    assert report["stable_buffers_checked"] == 4
    assert report["collected_wrappers"] == 2
    assert report["retired_bindings"] == 4
    samples = report["samples"]
    assert samples[-1]["stage"] == "released"
    assert all(s["fd_count"] > 0 for s in samples)
    for stage in ("rebound", "closed", "released"):
        values = [s for s in samples if s["stage"] == stage]
        assert values
        for row in values:
            for key in (
                "source",
                "camera",
                "recording",
                "display_model",
                "sensor",
                "recording_model",
                "recording_sensor",
            ):
                assert row["alive"][key] == 0
