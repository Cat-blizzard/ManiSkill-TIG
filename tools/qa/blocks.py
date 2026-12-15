"""Run the predeclared QA-08 PickCube blocks on one card, or rehearse on CPU."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import platform
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from tools.qa.exports import ROOT, export, git
from tools.qa.packages import package_evidence
from tools.qa.pickcube import (
    CASES,
    CONTINUOUS,
    DISCRETE,
    MODES,
    PAIRS,
    SEEDS,
    Arrays,
    Verdict,
    compare_cases,
    evidence_files,
    file_sha256,
    with_events,
    worst_status,
)
from tools.qa.reporting import DeviceCheck
from tools.qa.run import reserved

ORDERS = ("ABDC", "BCAD", "CDBA", "DACB")


def describe(field: str, samples: Arrays, device: str) -> dict[str, Any]:
    """Compare the same coordinate across blocks, never pooling states or worlds."""
    if set(samples) != set(CASES) or field not in (*CONTINUOUS, *DISCRETE):
        raise ValueError(f"wrong cases or field for {field}")
    modes = MODES[device]
    count = len(modes) - 2
    ordinary: Arrays = {}
    controls: dict[str, Any] = {}
    reference = samples["A"]
    varied = False
    for case in CASES:
        values = samples[case]
        if (
            values.shape != reference.shape
            or values.shape[:2] != (len(ORDERS), len(modes))
            or values.dtype != reference.dtype
            or not values.size
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"invalid {field} evidence in {case}")
        varied |= not np.all(values == reference[0, 0])
        batch = values.astype(np.float64)
        ordinary[case] = trials = batch[:, :count]
        low, high = trials.min(axis=(0, 1)), trials.max(axis=(0, 1))
        controls[case] = {
            "span_max": float((high - low).max()),
            "outside": {
                name: int(np.count_nonzero((batch[:, i] < low) | (batch[:, i] > high)))
                for i, name in enumerate(modes)
                if i >= count
            },
        }
    contrasts: dict[str, Any] = {}
    for left, right in PAIRS:
        a, b = ordinary[left], ordinary[right]
        delta = b - a
        low = np.maximum(a.min(axis=(0, 1)), b.min(axis=(0, 1)))
        high = np.minimum(a.max(axis=(0, 1)), b.max(axis=(0, 1)))
        contrasts[left + right] = {
            "paired_max": [float(np.abs(block).max()) for block in delta],
            "max_abs_mean_delta": float(np.abs(delta.mean(axis=(0, 1))).max()),
            "disjoint_count": int(np.count_nonzero(low > high)),
            "gap_max": float(np.maximum(low - high, 0).max()),
        }
    status: Verdict = "pass"
    if varied:
        status = "fail" if device == "cpu" or field in DISCRETE else "review"
    return {
        "status": status,
        "observations_per_case": count * len(ORDERS),
        "controls": controls,
        "pairs": contrasts,
    }


def _write(path: Path, data: object) -> None:
    text = json.dumps(data, sort_keys=True, indent=2, allow_nan=False)
    with path.open("x") as handle:
        handle.write(text + "\n")


def pin(path: Path, data: object) -> None:
    """Reject changed inputs on resume and preserve the original record."""
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(f"input changed for {path.name}")
    else:
        _write(path, data)


def pin_device(path: Path, telemetry: str) -> str:
    """Keep changing occupancy in each log, binding all jobs to one physical device."""
    fields = [s.strip() for s in telemetry.split(",")]
    if len(fields) != 5 or not fields[0].startswith("GPU-") or not all(fields):
        raise ValueError("invalid device telemetry")
    pin(path, dict(uuid=fields[0], name=fields[1], driver=fields[2]))
    return fields[0]


def _positions(out: Path) -> list[Path]:
    return [
        out / f"block-{number}" / case
        for number, order in enumerate(ORDERS, 1)
        for case in order
    ]


def _finished(out: Path, device: str) -> list[dict[str, Any]]:
    """Only an unstarted suffix may be resumed. Never retry a failed trial."""
    rows: list[dict[str, Any]] = []
    for index, folder in enumerate(_positions(out)):
        if not folder.exists():
            continue
        if index != len(rows) or not (folder / "trial.json").is_file():
            raise ValueError(f"interrupted or out-of-order trial at {folder}")
        row = json.loads((folder / "trial.json").read_text())
        if (row["index"], row["case"], row["device"]) != (index, folder.name, device):
            raise ValueError("wrong trial order or device")
        if device == "cuda":
            if not (out / "card.json").is_file():
                raise ValueError("missing card identity")
            pin_device(out / "card.json", row["device_check"])
        if row["exit"] == 0:
            runtime = folder / "runtime.json"
            if row["runtime_sha256"] != file_sha256(runtime) or json.loads(
                runtime.read_text()
            )["sha256"] != evidence_files(folder.name, folder):
                raise ValueError(f"trial evidence changed at {folder}")
        rows.append(row)
    return rows


def _launch(args: argparse.Namespace, src: Path, index: int, folder: Path) -> bool:
    """Return False only for a pre-launch block. Record child failures as observations."""
    out: Path = args.out
    telemetry: DeviceCheck = {}
    card = ""
    with ExitStack() as stack:
        if args.device == "cuda":
            try:
                stack.enter_context(reserved(args.gpu, args.lock_dir, telemetry))
                card = pin_device(out / "card.json", telemetry.get("device_check", ""))
            except (
                OSError,
                RuntimeError,
                ValueError,
                subprocess.SubprocessError,
            ) as exc:
                _write(
                    out / f"blocked-{time.time_ns()}.json",
                    dict(index=index, reason=str(exc), **telemetry),
                )
                print(f"Blocked before trial {index}: {exc}")
                return False
        case = folder.name
        folder.mkdir(parents=True)
        env = os.environ.copy()
        for key in ("PYTHONOPTIMIZE", "PYTHONHOME"):
            env.pop(key, None)
        env.update(
            PYTHONPATH=str(src / case),
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONNOUSERSITE="1",
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            CUDA_VISIBLE_DEVICES=card,
            PYOPENGL_PLATFORM="osmesa",
            LIBGL_ALWAYS_SOFTWARE="1",
            GALLIUM_DRIVER="llvmpipe",
            LP_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        command = [
            sys.executable,
            "tools/qa/pickcube.py",
            "run",
            case,
            "--device",
            args.device,
            "--out",
            str(folder),
        ]
        print(f"{index + 1}/16 {folder.parent.name}/{case}", flush=True)
        started = time.time_ns()
        with (folder / "process.log").open("x") as stream:
            child = subprocess.run(
                command,
                cwd=src / case,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        runtime = folder / "runtime.json"
        _write(
            folder / "trial.json",
            dict(
                index=index,
                case=case,
                device=args.device,
                **telemetry,
                started_ns=started,
                ended_ns=time.time_ns(),
                command=command,
                exit=child.returncode,
                runtime_sha256=file_sha256(runtime) if runtime.is_file() else None,
            ),
        )
    return True


def _summarize(out: Path, device: str) -> dict[str, Any]:
    """Produce contrasts after all 16 jobs, not after a favorable partial block."""
    trials = _finished(out, device)
    if len(trials) != len(_positions(out)):
        raise ValueError("incomplete block selection")
    failed = [row["index"] for row in trials if row["exit"] != 0]
    if failed:
        return {"status": "fail", "failed_trials": failed}
    traces: dict[str, list[Arrays]] = {case: [] for case in CASES}
    verdicts: dict[str, Verdict] = {}
    semantic: set[Verdict] = set()
    numeric: set[Verdict] = set()
    first = out / "block-1"
    for block in range(1, len(ORDERS) + 1):
        group = out / f"block-{block}"
        compare_cases(device, group)
        report = json.loads((group / "comparison.json").read_text())
        verdicts[group.name] = report["status"]
        semantic.add(report["semantic_status"])
        numeric.add(report["numeric_status"])
        for case in CASES:
            folder = group / case
            meta = json.loads((folder / "runtime.json").read_text())
            original = json.loads((first / case / "runtime.json").read_text())
            files = ["actions.npy"] + (["assets.json"] if case in "BD" else [])
            if (
                any(meta["sha256"][name] != original["sha256"][name] for name in files)
                or meta["runtime"] != original["runtime"]
            ):
                raise ValueError(f"trial inputs changed at {folder}")
            with np.load(folder / "trajectory.npz", allow_pickle=False) as saved:
                trace = with_events(dict(saved))
            traces[case].append(trace)
            for field in ("state", "body_q", "body_qd", "joint_q", "joint_qd"):
                if not np.array_equal(trace[field][:, 0], traces[case][0][field][:, 0]):
                    semantic.add("fail")
            if case in "CD" and block > 1:
                initial = json.loads((first / "comparison.json").read_text())["frames"]
                for mode, rows in report["frames"].items():
                    for boundary, row in rows.items():
                        if row[case] != initial[mode][boundary][case]:
                            if boundary == "initial" or device == "cpu":
                                semantic.add("fail")
                            else:
                                numeric.add("review")

    metrics: dict[str, dict[str, Any]] = {}
    for field in (*CONTINUOUS, *DISCRETE):
        arrays: Arrays = {
            case: np.stack([trace[field] for trace in group_traces])
            for case, group_traces in traces.items()
        }
        metrics[field] = describe(field, arrays, device)
        (semantic if field in DISCRETE else numeric).add(metrics[field]["status"])
    return {
        "device": device,
        "status": worst_status(semantic | numeric),
        "semantic_status": worst_status(semantic),
        "numeric_status": worst_status(numeric),
        "blocks": verdicts,
        "metrics": metrics,
    }


def execute(args: argparse.Namespace) -> int:
    """Pin the exact source and refuse to mix revisions, interpreters or devices."""
    out: Path = args.out
    if not __debug__ or git("status", "--porcelain"):
        raise ValueError("use a clean checkout and enable assertions")
    if args.resume and not (out / "plan.json").is_file():
        raise ValueError("no recorded plan to resume")
    out.mkdir(parents=True, exist_ok=args.resume)
    with (out / "session.lock").open("a") as lock, TemporaryDirectory() as temp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "summary.json").exists():
            raise FileExistsError("completed block study")
        src = Path(temp) / "sources"
        sources = export(src, args.revision)
        pin(
            out / "plan.json",
            dict(
                sources=sources,
                device=args.device,
                gpu=args.gpu,
                host=platform.node(),
                lock_dir=str(args.lock_dir) if args.lock_dir else None,
                orders=list(ORDERS),
                seeds=SEEDS,
                action_seed=36,
                python=sys.version,
                executable=sys.executable,
                packages=package_evidence()["packages"],
            ),
        )
        completed = len(_finished(out, args.device))
        for index, folder in enumerate(_positions(out)):
            if index >= completed and not _launch(args, src, index, folder):
                return 3
        if git("status", "--porcelain") or sources["qa"] != git("rev-parse", "HEAD"):
            raise ValueError("QA checkout changed during the run")
        result = _summarize(out, args.device)
        _write(out / "summary.json", result)
        print(result["status"], out / "summary.json")
        return {"pass": 0, "review": 2, "fail": 1}[result["status"]]


def main() -> int:
    """A CPU rehearsal cannot substitute for a completed same-card study."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--lock-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.out = args.out.resolve()
    if Path.cwd() != ROOT or args.out.is_relative_to(ROOT):
        parser.error("run from checkout root with results outside the repository")
    if args.device == "cuda":
        if (
            args.gpu is None
            or args.gpu < 0
            or not args.lock_dir
            or not args.lock_dir.is_dir()
        ):
            parser.error("CUDA needs a GPU index and an existing shared lock directory")
        args.lock_dir = args.lock_dir.resolve()
    elif args.gpu is not None or args.lock_dir is not None:
        parser.error("CPU rehearsal takes no GPU options")
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
