"""Check the lifecycle metrics with synthetic timings and GPU readings."""

import os

import pytest

from tools.qa import stability


def test_lifecycle_metrics() -> None:
    """Keep sampled maximum and signed growth after close distinct."""
    live = dict(rss_mib=50, fds=5)
    first = dict(env_steps_per_s=100, live=live, closed=dict(rss_mib=42, fds=4))
    last = dict(env_steps_per_s=50, live=live, closed=dict(rss_mib=40, fds=5))
    assert stability.metrics([first, last], False) == {
        "median_env_steps_per_s": 75,
        "max_sampled_rss_mib": 50,
        "closed_delta_rss_mib": -2,
        "max_sampled_fds": 5,
        "closed_delta_fds": 1,
    }
    with pytest.raises(ValueError):
        stability.metrics([first], False)
    with pytest.raises(ValueError):
        stability.metrics([first, dict(last, env_steps_per_s=float("nan"))], False)
    with pytest.raises(KeyError, match="vram_mib"):
        stability.metrics([first, last], True)


def test_process_memory_is_device_specific(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject missing PID evidence even if another card reports the same PID."""
    pid = str(os.getpid())
    rows = [["other", pid, "123"], ["selected", "0", "14"], ["selected", pid, "47"]]

    def telemetry(query: str, *, target: str = "--query-gpu") -> list[list[str]]:
        """Serve fixture rows only for the two supported telemetry queries."""
        if target == "--query-compute-apps":
            assert query == "gpu_uuid,pid,used_memory"
            return rows
        assert target == "--query-gpu" and query == "uuid,utilization.gpu"
        return [["selected", "31"]]

    monkeypatch.setattr(stability, "nvidia_smi", telemetry)
    result = stability.gpu_resources("selected")
    assert result["vram_mib"] == 47 and result["other_compute_processes"] == 1
    assert result["gpu_util_pct"] == 31
    rows.pop()
    with pytest.raises(RuntimeError, match="telemetry"):
        stability.gpu_resources("selected")
