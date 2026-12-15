"""Compare the pinned CPU and CUDA rollouts without imposing CPU arithmetic on CUDA."""

import argparse
import json
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np

from tools.qa.pickcube import (
    CASES,
    CONTINUOUS,
    DISCRETE,
    MODES,
    SEEDS,
    evidence_files,
    with_events,
)


class DeviceMetric(TypedDict):
    """Record every boundary while gating only discrete outcomes and clocks."""

    status: Literal["recorded", "fail", "pass"]
    max_abs: float
    per_boundary: list[float]
    per_mode: dict[str, list[float]]


class DeviceReport(TypedDict):
    """Keep the cross-device verdict separate from continuous measurements."""

    discrete_and_clock: Literal["fail", "pass"]
    cases: dict[str, dict[str, DeviceMetric]]


def compare_devices(cpu: Path, cuda: Path) -> DeviceReport:
    """Check identical inputs, events and clocks. Report continuous deltas separately."""
    results: dict[str, dict[str, DeviceMetric]] = {}
    for case in CASES:
        dirs = [cpu / case, cuda / case]
        for folder, device in zip(dirs, ("cpu", "cuda"), strict=True):
            meta = json.loads((folder / "runtime.json").read_text())
            if (meta["device"], meta["case"], meta["seeds"], meta["sha256"]) != (
                device,
                case,
                SEEDS,
                evidence_files(case, folder),
            ):
                raise ValueError(f"mismatched evidence in {folder}")
            if meta.get("modes") != MODES[device]:
                raise ValueError(f"unexpected replay order in {folder}")
        actions = [np.load(d / "actions.npy") for d in dirs]
        np.testing.assert_array_equal(*actions, strict=True)
        with (
            np.load(dirs[0] / "trajectory.npz") as a,
            np.load(dirs[1] / "trajectory.npz") as b,
        ):
            metrics: dict[str, DeviceMetric] = {}
            first, second = with_events(dict(a)), with_events(dict(b))
            for field in (*CONTINUOUS, *DISCRETE):
                # CUDA's second ordinary reset has the same CPU reference as its first.
                cpu_rows, right = first[field], second[field]
                if len(cpu_rows) != len(MODES["cpu"]) or len(right) != len(
                    MODES["cuda"]
                ):
                    raise ValueError(f"{field} missing replays")
                left = cpu_rows[[0, 0, 1, 2]]
                if left.shape != right.shape or left.dtype != right.dtype:
                    raise ValueError(f"{field} layout mismatch")
                delta = np.abs(left.astype(np.float64) - right.astype(np.float64))
                if not np.isfinite(delta).all():
                    raise ValueError(f"{field} has nonfinite values")
                continuous = field in CONTINUOUS
                peaks = delta.reshape(len(delta), delta.shape[1], -1).max(axis=2)
                metrics[field] = {
                    "status": "recorded"
                    if continuous
                    else ("fail" if delta.any() else "pass"),
                    "max_abs": float(delta.max()),
                    "per_boundary": peaks.max(axis=0).tolist(),
                    "per_mode": {
                        mode: values.tolist()
                        for mode, values in zip(MODES["cuda"], peaks, strict=True)
                    },
                }
            results[case] = metrics
    bad = any(m["status"] == "fail" for row in results.values() for m in row.values())
    return {"discrete_and_clock": "fail" if bad else "pass", "cases": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = compare_devices(args.runs / "cpu", args.runs / "cuda")
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    raise SystemExit(int(report["discrete_and_clock"] != "pass"))
