"""Compare the pinned CPU and CUDA rollouts without imposing CPU arithmetic on CUDA."""

import argparse
import json
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np

from tools.qa.pickcube import CASES, CONTINUOUS, SEEDS, evidence_files


class DeviceMetric(TypedDict):
    """Record every boundary while gating only discrete outcomes and clocks."""

    status: Literal["recorded", "fail", "pass"]
    max_abs: float
    per_boundary: list[float]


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
        actions = [np.load(d / "actions.npy") for d in dirs]
        np.testing.assert_array_equal(*actions, strict=True)
        with (
            np.load(dirs[0] / "trajectory.npz") as a,
            np.load(dirs[1] / "trajectory.npz") as b,
        ):
            metrics: dict[str, DeviceMetric] = {}
            for field in (
                *CONTINUOUS,
                "success",
                "terminated",
                "truncated",
                "elapsed",
                "clock",
            ):
                left, right = a[field][0], b[field][0]
                if left.shape != right.shape or left.dtype != right.dtype:
                    raise ValueError(f"{field} layout mismatch")
                delta = np.abs(left.astype(np.float64) - right.astype(np.float64))
                if not np.isfinite(delta).all():
                    raise ValueError(f"{field} has nonfinite values")
                continuous = field in CONTINUOUS
                metrics[field] = {
                    "status": "recorded"
                    if continuous
                    else ("fail" if delta.any() else "pass"),
                    "max_abs": float(delta.max()),
                    "per_boundary": delta.reshape(len(delta), -1).max(axis=1).tolist(),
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
