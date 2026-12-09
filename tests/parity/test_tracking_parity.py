# M1's three-way tracking, drawer and force limit results, rerun in the benchmark
# framework: MS4 now, ManiSkill 3 PhysX from the stored references. Every number of M1
# report 3.3-3.5 must come out as the report printed it, except the known differences of
# benchmarks/layers/m1_tracking.py, whose stated alternative must hold, and the numbers
# it only records.

from pathlib import Path

import pytest

from benchmarks.layers import m1_drawer, m1_force_limit, m1_tracking
from benchmarks.report import REFERENCE_DIR, Context
from benchmarks.tolerances import TRACKING_FLAG


def _context(tmp_path: Path) -> Context:
    return Context(
        suite="quick",
        work_dir=tmp_path,
        reference_dir=REFERENCE_DIR,
        ms3_python=None,
        record_ms3=False,
        gpu=None,
    )


@pytest.mark.gpu_sim
def test_tracking_reproduces_the_m1_report(tmp_path: Path) -> None:
    comparisons, _ = m1_tracking.compare_with_m1(_context(tmp_path), full=False)
    names = {c.name for c in comparisons}
    assert {n for n, k in m1_tracking.KNOWN.items() if not k.full_only} <= names
    assert set(m1_tracking.RECORDED) <= names
    assert not set(m1_tracking.RECORDED) & set(m1_tracking.KNOWN)
    unexplained = [
        (c.name, c.printed, c.value)
        for c in comparisons
        if not c.recorded and not c.same and not c.explained
    ]
    assert unexplained == []
    for c in comparisons:
        known = c.known
        if known is not None and known.pinned:
            assert not c.same, f"{c.name} now matches M1's report; update KNOWN"


@pytest.mark.gpu_sim
def test_drawer_reproduces_the_m1_report(tmp_path: Path) -> None:
    section = m1_drawer.run(_context(tmp_path))
    statuses = {check.name: check.status for check in section.checks}
    assert set(statuses.values()) == {"pass"}, statuses


@pytest.mark.gpu_sim
def test_force_limit_reproduces_the_m1_report(tmp_path: Path) -> None:
    section = m1_force_limit.run(_context(tmp_path))
    statuses = {check.name: check.status for check in section.checks}
    assert set(statuses.values()) == {"pass"}, statuses


@pytest.mark.gpu_sim
def test_one_gpu_world_tracks_as_the_cpu(tmp_path: Path) -> None:
    # The full suite's world counts (Goal 5 design 2.5), on the shortest sequence:
    # one MS4 GPU world against the MS4 CPU within M1's flag.
    context = _context(tmp_path)
    cpu = m1_tracking.run_ms4(context, "panda", "S1", "cpu")
    gpu = m1_tracking.run_ms4(context, "panda", "S1", "cuda", worlds=1)
    diff = abs(gpu.qpos - cpu.qpos)
    assert diff[:, :7].max() <= TRACKING_FLAG["revolute"].value
    assert diff[:, 7:].max() <= TRACKING_FLAG["prismatic"].value
    assert gpu.spread == 0.0
