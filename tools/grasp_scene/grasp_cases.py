"""Deterministic loaded-grasp cases for the two frozen Panda plans."""

import argparse
import hashlib
import json
from pathlib import Path

# Offsets along the finger closing axis, in mm, and yaw in degrees. Each positive
# pose is tested with the same three masses. The miss lies outside the swept gripper.
POSES = {
    "center": (0, 0),
    "left6": (-6, 0),
    "right6": (6, 0),
    "yaw30": (0, 30),
    "yaw30_right6": (6, 30),
}
CASES = {
    f"{pose}_{grams}g": (offset, yaw, grams)
    for pose, (offset, yaw) in POSES.items()
    for grams in (32, 64, 128)
}
CASES["miss"] = (100, 0, 64)


def case_spec(case=None):
    spec = json.loads(Path(__file__).with_name("scene.json").read_text())
    if case is None:
        return spec
    offset, yaw, grams = CASES[case]
    spec["cube_spawn_xyz_m"][1] += offset / 1000
    spec["cube_yaw_deg"] = yaw
    spec["cube_density_kg_m3"] = (grams / 1000) / (2 * spec["cube_half_size_m"]) ** 3
    return spec


def case_digest(case):
    data = json.dumps(case_spec(case), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("ms3", "ms4", "ms4a"))
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    args = parser.parse_args()
    if args.backend == "ms3":
        from replay_ms3 import replay_ms3
    else:
        from replay_ms4 import replay

    for case in args.cases:
        for mode in ("steady", "moving"):
            plan = args.plans / f"{mode}.npz"
            out = args.output / case / f"{args.backend}-{mode}.npz"
            if args.backend == "ms3":
                replay_ms3(plan, out, case=case)
            else:
                inertia = 0.1 if args.backend == "ms4a" else 0.0
                replay(case_spec(case), plan, out, inertia, case=case)
            print(f"completed {case} {mode} {args.backend}", flush=True)


if __name__ == "__main__":
    main()
