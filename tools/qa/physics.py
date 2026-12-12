"""Guard the reviewed 31d901be quick checkpoint and compare new quick reports.

Without report inputs this verifies historical files only. Exit 1 requests
review of a regression or changed evidence. Exit 2 means invalid inputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any, TypeGuard

from benchmarks.common.run_info import REPO
from benchmarks.compare_reports import Report, compare

# The first three text files are tracked at 75836858. The archive is external.
TABLE = "docs/ms4-validation/quick-checks.csv"
PINS = {
    TABLE: "a383466cee1640512b6cecfd8345f47a925bddd1d9aeda3fc352ae1f9174f5e4",
    "benchmarks/tolerances.py": "fb2e4553549414f0710da50327f8700f5ebcdacc9c65b68b69a769228cdd1cd4",
    "benchmarks/reference/ms3-3.0.1/MANIFEST.json": (
        "4002ebbf15224db0980577d84ad22c3c730eed7f89ed0d4aa9b3b3abcc8e4b1e"
    ),
}
QUICK_SHA256 = "921d3f222b8c1b3e40b3facf21b2a857f3728bf700cfe8cc4dcd0d6b30d436e3"


def history() -> dict[str, Any]:
    """Check the reviewed inputs and retain every open historical violation."""
    for name, expected in PINS.items():
        data = (REPO / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"historical input changed: {name}")
    with (REPO / TABLE).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    counts = Counter(row["status"] for row in rows)
    violations = [row for row in rows if row["status"] == "exceeds"]
    return {
        "commit": "31d901be7654a64c8213a9bb6f3e347608b0681e",
        "sha256": QUICK_SHA256,
        "files": PINS,
        "counts": {s: counts[s] for s in ("pass", "exceeds", "recorded", "error")},
        "violations": violations,
        "unexplained": [
            row["name"] for row in violations if not row["explained_by"].strip()
        ],
    }


Record = dict[str, Any]
Measurements = dict[str, dict[str, Record]]
LIMIT = "Layer 2: joint limit impact"


def _object(value: object) -> TypeGuard[Record]:
    """Identify an object decoded from JSON, whose keys are always strings."""
    return isinstance(value, dict)


def _check_limits(runs: dict[str, Record]) -> None:
    """Validate quick limit measurements introduced after the historical run."""
    for label in (
        "MS4 CPU, native solref (0.02 s, 1)",
        "MS4 CPU, ke 1e5, critical",
        "PhysX CPU",
        "PhysX GPU",
    ):
        name = f"1 kg, 0.5 m/s / {label}"
        row = runs.get(name)
        if (
            not row
            or type(row.get("validated_worlds")) is not int
            or row.get("validated_worlds") != 1
            or row.get("samples_per_world") != 481
        ):
            raise ValueError(f"missing or incomplete quick limit measurement: {name}")
        fields = ["overshoot_m", "rebound", "retreat_m"]
        if label.startswith("MS4"):
            fields.append("max_position_spread_m")
        elif row["max_position_spread_m"] is not None:
            raise ValueError(f"unexpected reference spread: {name}")
        if row.get("settled") is True:
            fields.append("settle_s")
        elif row.get("settled") is not False or row["settle_s"] is not None:
            raise ValueError(f"inconsistent settling time: {name}")
        for key in fields:
            value = row.get(key)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(f"invalid {key}: {name}")


def _measurements(path: Path, report: Report) -> Measurements:
    """Read the numerical evidence that the status comparison omits."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != report.sha256:
        raise ValueError(f"{path}: report changed during comparison")
    data = json.loads(raw)
    json.dumps(data, allow_nan=False)
    sections = data.get("measurements")
    if not _object(sections):
        raise ValueError(f"{path}: missing measurement sections")
    measurements: Measurements = {}
    for section, runs in sections.items():
        if (
            not _object(runs)
            or not runs
            or not all(_object(v) and v for v in runs.values())
        ):
            raise ValueError(f"{path}: invalid measurement section: {section}")
        measurements[section] = runs
    selection = data.get("selection")
    if (
        _object(selection)
        and selection.get("limit") == LIMIT
        and LIMIT not in measurements
    ):
        raise ValueError(f"{path}: missing quick limit measurements")
    if LIMIT in measurements:
        _check_limits(measurements[LIMIT])
    return measurements


def _task_payload(run: Record, commit: str) -> Record:
    """Separate only clean embedded source IDs consistent with the report header."""
    payload = deepcopy(run)
    for group in payload.get("runtime_groups", []):
        source = group.get("runtime", {}).get("source")
        if not _object(source):
            continue
        value = source.get("commit")
        if (
            isinstance(value, str)
            and re.fullmatch("[0-9a-f]{40}", value)
            and value.startswith(commit)
            and source.get("package_dirty") is False
        ):
            source["commit"] = "<matched report commit>"
    return payload


def compare_quick(baseline: Path, candidate: Path) -> dict[str, Any]:
    """Require the complete checkpoint and flag changes even within a status.

    A partial report produced with --only also labels itself quick. Pinning the
    raw reference covers the original 68 keys, explanations and replay inputs.
    """
    old, new = Report.read(baseline), Report.read(candidate)
    if old.sha256 != QUICK_SHA256:
        raise ValueError("expected the reviewed quickClose.json from 31d901be")
    if new.sha256 == old.sha256:
        raise ValueError("candidate duplicates the historical report")
    git = new.header["git"]
    if (
        not _object(git)
        or not isinstance(git.get("commit"), str)
        or not git["commit"].strip()
        or git.get("dirty") is not False
    ):
        raise ValueError("expected a clean, identified candidate checkout")
    diff = compare(old, new)
    diff["fixed"] = [
        key
        for key, check in old.checks.items()
        if check.status == "exceeds"
        and key in new.checks
        and new.checks[key].status == "pass"
    ]
    diff["unexplained"] = [
        key
        for key, check in new.checks.items()
        if check.status == "exceeds" and not check.explained_by.strip()
    ]
    diff["review"] = [
        key
        for key, check in new.checks.items()
        if key in old.checks
        and old.checks[key].status == check.status
        and old.checks[key] != check
    ]
    before, after = _measurements(baseline, old), _measurements(candidate, new)
    changes: list[Record] = []
    provenance: list[Record] = []
    added: list[Record] = []
    for section, runs in after.items():
        for name, item in runs.items():
            if name not in before.get(section, {}):
                added.append(dict(section=section, name=name, after=item))
    for section, runs in before.items():
        current = after.get(section)
        if current is None:
            if not diff["failures"]:
                raise ValueError(f"missing measurement section: {section}")
            # A failed benchmark section can have no numerical data. Keep its errors.
            current = {}
        for name, recorded in runs.items():
            if name not in current and not diff["failures"]:
                raise ValueError(f"missing measurement: {section} / {name}")
            if recorded != current.get(name):
                if (
                    section == "Layer 3: task replays"
                    and name in current
                    and _task_payload(recorded, old.header["git"]["commit"])
                    == _task_payload(current[name], git["commit"])
                ):
                    provenance.append(
                        dict(name=name, before=recorded, after=current[name])
                    )
                    continue
                changes.append(
                    {
                        "section": section,
                        "name": name,
                        "before": recorded,
                        "after": current.get(name),
                    }
                )
    diff["measurement_changes"] = changes
    diff["provenance_changes"] = provenance
    diff["added_measurements"] = added
    return diff


def main(argv: list[str] | None = None) -> int:
    """Write a fresh evidence file without overwriting reports or baselines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result: dict[str, Any] = {"status": "history_only"}
    code = 0
    try:
        result["history"] = history()
        if bool(args.baseline) != bool(args.candidate):
            raise ValueError("--baseline and --candidate must be supplied together")
        if args.candidate:
            diff = compare_quick(args.baseline, args.candidate)
            result["diff"] = diff
            if diff["failures"]:
                result["status"], code = "regression", 1
            elif diff["review"] or diff["measurement_changes"]:
                result["status"], code = "review", 1
            else:
                result["status"] = "no_new_regressions"
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        result.update(status="invalid", error=str(error))
        code = 2
    try:
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except OSError as error:
        parser.error(str(error))
    print(f"Physics quick: {result['status']} ({args.out})")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
