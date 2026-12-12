"""Compare two benchmark JSON reports made under the same test conditions.

Exit 0 means no new status regression. It does not certify the numerical
accuracy of recorded rows or existing tolerance violations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeGuard

from benchmarks.report import Check, suite_modules

Key = tuple[str, str]
_CONTEXT = (
    "versions",
    "gpu",
    "ms3",
    "ms3_plans",
    "manifest_sha256",
    "newton_capacity_check",
)


def _object(value: object) -> TypeGuard[dict[str, Any]]:
    # JSON object keys are always strings.
    return isinstance(value, dict)


def _array(value: object) -> TypeGuard[list[Any]]:
    return isinstance(value, list)


@dataclass
class Report:
    suite: str
    header: dict[str, Any]
    checks: dict[Key, Check]
    sha256: str
    selection: dict[str, str] | None
    measurements: dict[Key, Any]

    @classmethod
    def read(cls, path: Path) -> Report:
        """Read a traceable report and validate declared scope against its rows."""
        raw = path.read_bytes()
        obj = json.loads(raw)
        if not _object(obj) or obj.get("suite") not in (
            "quick",
            "full",
            "menagerie",
        ):
            raise ValueError(f"{path}: missing or unknown suite")
        header = obj.get("header")
        if not _object(header) or not all(k in header for k in (*_CONTEXT, "git")):
            raise ValueError(f"{path}: incomplete report header")
        if header["manifest_sha256"] in ("", "none", None):
            raise ValueError(f"{path}: missing reference manifest")
        json.dumps(obj, allow_nan=False)
        rows = obj.get("checks")
        if not _array(rows) or not rows:
            raise ValueError(f"{path}: expected nonempty checks")
        checks: dict[Key, Check] = {}
        for i, row in enumerate(rows):
            if (
                not _object(row)
                or not all(
                    isinstance(row.get(k), str)
                    for k in ("section", "name", "status", "detail", "explained_by")
                )
                or row["status"] not in ("pass", "exceeds", "error", "recorded")
            ):
                raise ValueError(f"{path}: malformed check at index {i}")
            key = (row["section"], row["name"])
            if key in checks or not all(v.strip() for v in key):
                raise ValueError(f"{path}: duplicate or unnamed check {key}")
            checks[key] = Check(
                row["name"], row["status"], row["detail"], row["explained_by"]
            )
        titles = {title for title, _ in checks}
        selection = obj.get("selection")
        if "selection" in obj:
            if (
                not _object(selection)
                or set(selection) != set(suite_modules(obj["suite"]))
                or not all(isinstance(s, str) for s in selection.values())
                or len(selection) != len(titles)
                or set(selection.values()) != titles
            ):
                raise ValueError(f"{path}: partial or invalid {obj['suite']} selection")
        raw_measurements = obj.get("measurements", {})
        if not _object(raw_measurements):
            raise ValueError(f"{path}: expected measurement sections")
        measurements: dict[Key, Any] = {}
        for section, runs in raw_measurements.items():
            if (selection is not None and section not in titles) or not _object(runs):
                raise ValueError(f"{path}: invalid measurement section {section}")
            for name, value in runs.items():
                measurements[section, name] = value
        return cls(
            obj["suite"],
            header,
            checks,
            hashlib.sha256(raw).hexdigest(),
            selection,
            measurements,
        )

    def provenance(self) -> dict[str, Any]:
        return {
            "sha256": self.sha256,
            "git": self.header["git"],
            "checks": len(self.checks),
            "selection": self.selection,
            "measurement_count": len(self.measurements),
        }


def _failure(old: Check | None, new: Check | None) -> str | None:
    if new is None:
        return "missing check"
    if new.status == "error":
        return "execution error"
    if new.status == "exceeds":
        if old is None or old.status != "exceeds":
            return "new tolerance violation"
        if old.explained_by.strip() and not new.explained_by.strip():
            return "lost explanation"
    if new.status == "recorded" and old and old.status in ("pass", "exceeds"):
        return "tolerance removed"
    return None


def compare(baseline: Report, current: Report) -> dict[str, Any]:
    """Gate complete suites and surface raw measurement changes for review."""
    if baseline.suite != current.suite:
        raise ValueError(f"different suites: {baseline.suite} vs {current.suite}")
    # Old report files have no module manifest. A missing section must not
    # pass just because two filtered reports happen to contain the same rows.
    if baseline.selection is None:
        if len({s for s, _ in baseline.checks}) != len(suite_modules(baseline.suite)):
            raise ValueError("incomplete legacy baseline, verify all suite sections")
    elif current.selection is None:
        raise ValueError("candidate lost the module selection manifest")
    elif baseline.selection != current.selection and not any(
        check.status == "error" for check in current.checks.values()
    ):
        raise ValueError("module to section mapping changed")
    mismatch = [k for k in _CONTEXT if baseline.header[k] != current.header[k]]
    if mismatch:
        raise ValueError("different test conditions: " + ", ".join(mismatch))
    failures: list[dict[str, Any]] = []
    changes: list[dict[str, Any]] = []
    existing: list[dict[str, Any]] = []
    for section, name in sorted(baseline.checks.keys() | current.checks.keys()):
        old = baseline.checks.get((section, name))
        new = current.checks.get((section, name))
        if old and old.status == "error":
            raise ValueError(f"incomplete baseline: {section} / {name}")
        record = {
            "section": section,
            "name": name,
            "before": vars(old) if old else None,
            "after": vars(new) if new else None,
        }
        if old != new:
            changes.append(record)
        if reason := _failure(old, new):
            failures.append({"reason": reason, **record})
        if new and old and new.status == old.status == "exceeds":
            existing.append(record)
    evidence: list[dict[str, str]] = []
    for key in sorted(baseline.measurements.keys() | current.measurements.keys()):
        if key not in current.measurements:
            if not failures:
                raise ValueError(f"missing measurement: {key}")
            kind = "missing"
        elif key not in baseline.measurements:
            kind = "added"
        elif baseline.measurements[key] != current.measurements[key]:
            kind = "changed"
        else:
            continue
        evidence.append({"section": key[0], "name": key[1], "kind": kind})
    return {
        "suite": baseline.suite,
        "baseline": baseline.provenance(),
        "candidate": current.provenance(),
        "failures": failures,
        "changes": changes,
        "raw_measurement_changes": evidence,
        "persistent_violations": existing,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument(
        "--out",
        type=Path,
        help="write a JSON diff, including persistent violations and changed details",
    )
    args = p.parse_args(argv)
    try:
        diff = compare(Report.read(args.baseline), Report.read(args.candidate))
        if args.out:
            if args.out.resolve() in (
                args.baseline.resolve(),
                args.candidate.resolve(),
            ):
                p.error("output would overwrite an input")
            args.out.write_text(
                json.dumps(diff, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
    except (OSError, ValueError) as e:
        p.error(str(e))
    for item in diff["failures"]:
        print(f"{item['reason']}: {item['section']} / {item['name']}")
    print(
        f"{len(diff['failures'])} regressions, "
        f"{len(diff['persistent_violations'])} persistent violations, "
        f"{len(diff['changes'])} changed or added/removed checks, "
        f"{len(diff['raw_measurement_changes'])} raw measurement changes"
    )
    return int(bool(diff["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
