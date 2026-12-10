"""A successful replay keeps warning counts after its verbose output is deleted."""

from pathlib import Path

import pytest

from benchmarks.common.workers import (
    Job,
    SolverWarnings,
    count_solver_warnings,
    run_jobs,
)


def test_jobs_keep_each_workers_stdout_and_stderr_warning_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = tmp_path / "emit_worker.py"
    module.write_text(
        "import json, sys\n"
        "cfg = json.load(open(sys.argv[2]))\n"
        "for i in range(cfg['linesearch']):\n"
        "    print('linesearch iterations limit reached - please increase ls_iterations')\n"
        "    print('To disable the print warning: m.opt.warn_overflow')\n"
        "for i in range(cfg['solver']):\n"
        "    print('solver iterations limit reached', file=sys.stderr)\n"
        "sys.exit(cfg.get('exit', 0))\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    noisy = Job(module.stem, {"linesearch": 3, "solver": 1})
    quiet = Job(module.stem, {"linesearch": 0, "solver": 0})
    assert run_jobs([noisy, quiet], tmp_path) == [
        SolverWarnings(3, 1),
        SolverWarnings(0, 0),
    ]
    assert not list(tmp_path.glob("job_*.log"))
    assert count_solver_warnings(tmp_path / "missing.log") is None
    failed = Job(module.stem, {"linesearch": 0, "solver": 1, "exit": 2})
    with pytest.raises(RuntimeError, match="solver iterations limit reached"):
        run_jobs([failed], tmp_path)
    assert count_solver_warnings(tmp_path / "job_0.log") == SolverWarnings(0, 1)
