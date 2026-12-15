"""Compare two benchmark JSON reports made under the same test conditions.

Exit 0 means no new status or scored regression. Unassessed checks retain
only their status gate. Recorded rows and historical misses remain open.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, TypeGuard

from benchmarks.common import physics_scores as physics
from benchmarks.layers import limit
from benchmarks.report import Check, Metric, suite_modules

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


def _metrics(row: dict[str, Any]) -> list[Metric]:
    if "metrics" not in row:
        return []
    raw = row["metrics"]
    if not _array(raw) or not raw or not all(_object(v) for v in raw):
        raise ValueError("expected a nonempty list of metric objects")
    try:
        return sorted((Metric(**item) for item in raw), key=lambda m: m.key)
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"malformed metric: {exc}") from exc


def _recover_limits(
    suite: str,
    header: dict[str, Any],
    checks: dict[Key, Check],
    measurements: dict[Key, Any],
    selection: dict[str, str] | None,
) -> None:
    """Use the raw R2 grid as independent evidence. Earlier runs may lack it."""
    names = {f"MS4 limit, {gains}" for gains in limit.GAINS}
    if not any((limit.TITLE, n) in checks for n in names):
        return
    runs = {
        name: value
        for (section, name), value in measurements.items()
        if section == limit.TITLE
    }
    if (
        not runs
        and selection is None
        and not any(
            check.metrics
            for (section, _), check in checks.items()
            if section == limit.TITLE
        )
    ):
        return
    versions = header["versions"]
    scores = limit.scored_runs(
        suite,
        runs,
        known_version=_object(versions) and versions.get("newton") == "1.8.0",
    )
    for name, values in scores.items():
        check = checks.get((limit.TITLE, name))
        if not check or check.status == "error":
            continue  # The row-level comparison still reports loss or execution failure.
        values.sort(key=lambda m: m.key)
        if check.metrics:
            if check.metrics != values:
                raise ValueError(f"inconsistent structured limit evidence: {name}")
        else:
            # A legacy row can supply its own historic scope, never a new attribution.
            if check.explained_by != limit.GAINS_SCALED:
                values = [replace(m, explained_by="") for m in values]
            check.metrics = values
        if check.explained_by == limit.GAINS_SCALED and any(
            v.failed and not v.explained_by for v in check.metrics
        ):
            # In R2 the whole row was annotated for any stiff failure.
            # Keep that attribution only on the reviewed subcases.
            check.explained_by = ""
        check.validate_metrics()


def _recover_physics(
    suite: str,
    checks: dict[Key, Check],
    measurements: dict[Key, Any],
) -> None:
    """Rescore paired traces when present, including pre-metric R2 reports."""

    def restore(section: str, name: str, values: list[Metric]) -> None:
        check = checks.get((section, name))
        if check is None or check.status == "error":
            return  # Handled by the row gate.
        values.sort(key=lambda m: m.key)
        if check.metrics and check.metrics != values:
            raise ValueError(f"inconsistent physical evidence: {section} / {name}")
        check.metrics = values
        check.validate_metrics()

    tasks: dict[str, Any] = {}
    try:
        for (section, name), run in measurements.items():
            if section == physics.IMPACT_TITLE:
                restore(section, name, physics.impact_scores(run))
            elif section == physics.LOAD_TITLE:
                for index, load in enumerate((0, 50)):
                    restore(
                        section, f"{name} {load} N", physics.load_scores(run, index)
                    )
            elif section == physics.TASK_TITLE:
                tasks[name] = run
        if tasks and suite == "full":
            for name, scores in physics.task_scores(tasks).items():
                restore(physics.TASK_TITLE, name, scores)
    except (TypeError, KeyError, IndexError, OverflowError) as exc:
        raise ValueError(f"invalid physical measurement: {exc}") from exc


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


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
        obj = json.loads(raw, object_pairs_hook=_unique)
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
                row["name"],
                row["status"],
                row["detail"],
                row["explained_by"],
                _metrics(row),
            )
            checks[key].validate_metrics()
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
        _recover_limits(obj["suite"], header, checks, measurements, selection)
        _recover_physics(obj["suite"], checks, measurements)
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
        if (
            old.explained_by.strip()
            and not new.explained_by.strip()
            and not any(m.explained_by for m in old.metrics)
        ):
            # An aggregate explanation may narrow to the original subcases.
            # The scored comparison checks each of those independently.
            return "lost explanation"
    if new.status == "recorded" and old and old.status in ("pass", "exceeds"):
        return "tolerance removed"
    return None


def _summary(rows: list[Metric]) -> dict[str, int | float | None]:
    finite = [v for m in rows if (v := m.excess) is not None]
    return {
        "observations": len(rows),
        "violations": sum(m.failed for m in rows),
        "unsettled": sum(m.unsettled for m in rows),
        "max_excess": max(finite, default=None),
    }


def _worse(before: Metric, after: Metric) -> bool:
    """Zero regression margin. Unsettled is worse than any finite settling time."""
    previous, current = before.excess, after.excess
    return previous is not None and (current is None or current > previous)


@dataclass
class _Scores:
    failures: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    resolved: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    summary: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    unassessed: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])

    def assess(self, key: Key, old: Check | None, new: Check) -> None:
        """Compare each subcase before aggregation so improvements cannot cancel losses."""
        ref = {"section": key[0], "name": key[1]}
        if old is None or not old.metrics:
            if new.status in ("exceeds", "pass"):
                self.unassessed.append(
                    {
                        **ref,
                        "reason": "no baseline metrics",
                        "status": new.status,
                        "candidate_metrics": len(new.metrics),
                    }
                )
            return

        before = {m.key: m for m in old.metrics}
        after = {m.key: m for m in new.metrics}
        groups = {(m.metric, m.unit) for m in old.metrics + new.metrics}
        for metric, unit in sorted(groups):
            self.summary.append(
                {
                    **ref,
                    "metric": metric,
                    "unit": unit,
                    "before": _summary(
                        [m for m in old.metrics if (m.metric, m.unit) == (metric, unit)]
                    ),
                    "after": _summary(
                        [m for m in new.metrics if (m.metric, m.unit) == (metric, unit)]
                    ),
                }
            )
        for identity in sorted(before.keys() | after.keys()):
            a, b = before.get(identity), after.get(identity)
            if (
                a
                and b
                and (a.unit, a.threshold, a.direction)
                != (b.unit, b.threshold, b.direction)
            ):
                raise ValueError(f"incomparable unit or tolerance: {key} / {identity}")
            item = a or b
            assert item is not None
            record = {
                **ref,
                "case": item.case,
                "metric": item.metric,
                "unit": item.unit,
                "before": asdict(a) if a else None,
                "after": asdict(b) if b else None,
                "explanation_applies": bool(
                    a
                    and b
                    and a.failed
                    and b.failed
                    and a.explained_by
                    and a.explained_by == b.explained_by
                ),
            }
            if not b:
                self.failures.append({"reason": "missing metric", **record})
            elif b.failed:
                if not a or not a.failed:
                    self.failures.append({"reason": "new metric violation", **record})
                elif _worse(a, b):
                    self.failures.append({"reason": "worsened violation", **record})
                elif a.explained_by and not b.explained_by:
                    self.failures.append(
                        {"reason": "lost metric explanation", **record}
                    )
            elif a and a.failed:
                self.resolved.append(record)
            elif a is None:
                self.unassessed.append({"reason": "new passing metric", **record})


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
    scores = _Scores()
    for section, name in sorted(baseline.checks.keys() | current.checks.keys()):
        old = baseline.checks.get((section, name))
        new = current.checks.get((section, name))
        if old and old.status == "error":
            raise ValueError(f"incomplete baseline: {section} / {name}")
        record = {
            "section": section,
            "name": name,
            "before": old.record() if old else None,
            "after": new.record() if new else None,
        }
        if new and new.status != "error":
            scores.assess((section, name), old, new)
        if old != new:
            changes.append(record)
        if reason := _failure(old, new):
            failures.append({"reason": reason, **record})
        if new and old and new.status == old.status == "exceeds":
            existing.append(record)
    failures.extend(scores.failures)
    evidence: list[dict[str, str]] = []
    for key in sorted(baseline.measurements.keys() | current.measurements.keys()):
        if key not in current.measurements:
            if not failures:
                raise ValueError(f"missing measurement: {key}")
            kind = "missing"
        elif key not in baseline.measurements:
            kind = "added"
        elif baseline.measurements[key] != current.measurements[key]:
            if key[0] == physics.TASK_TITLE:
                old_run, new_run = baseline.measurements[key], current.measurements[key]
                for field_name in ("seed_order", "reference_sha256"):
                    if (
                        not _object(old_run)
                        or not _object(new_run)
                        or old_run.get(field_name) != new_run.get(field_name)
                    ):
                        raise ValueError(f"different replay {field_name}: {key}")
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
        "metric_summary": scores.summary,
        "resolved_metrics": scores.resolved,
        "unassessed": scores.unassessed,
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
        scope = (
            f" / {item['case']} / {item['metric']} ({item['unit']})"
            if "case" in item
            else ""
        )
        print(f"{item['reason']}: {item['section']} / {item['name']}{scope}")
    print(
        f"{len(diff['failures'])} regressions, "
        f"{len(diff['persistent_violations'])} persistent violations, "
        f"{len(diff['changes'])} changed or added/removed checks, "
        f"{len(diff['raw_measurement_changes'])} raw measurement changes, "
        f"{len(diff['unassessed'])} without paired scores"
    )
    return int(bool(diff["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
