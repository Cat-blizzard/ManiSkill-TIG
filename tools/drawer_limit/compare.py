"""Pair every Newton drawer replay with its PhysX input and tabulate its output."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def phase_metrics(trace, limits):
    low, high = limits
    threshold = low + 0.75 * (high - low)
    for phase in dict.fromkeys(trace["phase"][1:]):
        selected = trace["phase"] == phase
        q = trace["qpos_m"][selected]
        v = trace["qvel_m_s"][selected]
        # On this fixed prismatic slide the handle speed equals abs(qvel)
        # and angular velocity is zero. MS3 evaluates after every control step.
        ticks = selected[::4]
        open_enough = trace["qpos_m"][::4][ticks] >= threshold
        success = open_enough & (np.abs(trace["qvel_m_s"][::4][ticks]) <= 0.1)
        yield {
            "phase": str(phase),
            "q_min_m": q.min(),
            "q_max_m": q.max(),
            "upper_excess_mm": 1000 * max(0, q.max() - high),
            "lower_excess_mm": 1000 * max(0, low - q.min()),
            "end_q_m": q[-1],
            "end_v_m_s": v[-1],
            "open_to_false_60hz": np.count_nonzero(open_enough[:-1] & ~open_enough[1:]),
            "success_to_false_60hz": np.count_nonzero(success[:-1] & ~success[1:]),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    newton = args.results / "newton-cpu"
    reference = args.results / "reference"
    rows = []
    seen = set()
    for case in json.loads((newton / "summary.json").read_text()):
        protocol, force = case["protocol"], case["force_N"]
        name = {"legacy": "direct-10N", "release": f"unload-{force}N", "idle": "rest"}[
            protocol
        ]
        physx = reference / f"physx_cpu-1-{name}"
        meta = json.loads(physx.with_suffix(".json").read_text())
        settings = case["settings"]
        limits = settings["range_m"]
        np.testing.assert_array_equal(limits, meta["joint_limits_m"])
        np.testing.assert_allclose(
            settings["drawer_mass_kg"], meta["mass_kg"], rtol=1e-6
        )
        np.testing.assert_allclose(settings["dof_damping_Ns_m"], meta["joint_damping"])
        if settings["urdf_sha256"] != meta["urdf_sha256"]:
            raise ValueError("URDF hashes differ")
        with (
            np.load(newton / case["trace"]) as actual,
            np.load(physx.with_suffix(".npz")) as ref,
        ):
            for key in ("t_s", "force_N"):
                np.testing.assert_array_equal(actual[key], ref[key])
            for key in ("qpos_m", "qvel_m_s"):
                np.testing.assert_allclose(actual[key][0], ref[key][0], atol=1e-7)
            # Both producers name their zero-force rest-only trial independently.
            if protocol != "idle":
                np.testing.assert_array_equal(actual["phase"], ref["phase"])
            sources = [(case["config"], actual)]
            if name not in seen:
                sources.append(("physx_cpu", ref))
                seen.add(name)
            for config, trace in sources:
                for metrics in phase_metrics(trace, limits):
                    rows.append(
                        dict(config=config, protocol=protocol, force_N=force, **metrics)
                    )

    with (args.results / "paired.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
