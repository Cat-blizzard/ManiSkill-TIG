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

from benchmarks.report import Check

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

    @classmethod
    def read(cls, path: Path) -> Report:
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
        return cls(obj["suite"], header, checks, hashlib.sha256(raw).hexdigest())

    def provenance(self) -> dict[str, Any]:
        return {
            "sha256": self.sha256,
            "git": self.header["git"],
            "checks": len(self.checks),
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
    if baseline.suite != current.suite:
        raise ValueError(f"different suites: {baseline.suite} vs {current.suite}")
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
    return {
        "suite": baseline.suite,
        "baseline": baseline.provenance(),
        "candidate": current.provenance(),
        "failures": failures,
        "changes": changes,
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
        f"{len(diff['changes'])} changed or added/removed checks"
    )
    return int(bool(diff["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
