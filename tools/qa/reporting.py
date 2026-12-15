"""Summarize QA receipts and compare only observed results, never inferred passes."""

import json
from collections import Counter
from pathlib import Path
from typing import NotRequired, TypedDict, TypeGuard

from tools.qa.packages import PackageEvidence

EXPECTED_XFAIL = (
    "tests/sim/newton/test_actor.py::test_newton_actor_replication_respects_scene_idxs"
)


class PytestReceipt(TypedDict):
    """Fields consumed from the independent pytest hook."""

    selected: list[str]
    deselected: list[str]
    nodes: dict[str, dict[str, str]]
    warnings: list[dict[str, str]]
    exit: int


class ReceiptSummary(TypedDict):
    """Summarize all selected tests including collection-time issues."""

    counts: dict[str, int]
    warnings: int
    warning_categories: dict[str, int]
    deselected: int
    missing: list[str]
    unexpected: list[str]
    overlap: list[str]
    duplicates: list[str]
    nodes: dict[str, str]
    issues: dict[str, str]
    passed: bool


class DeviceCheck(TypedDict, total=False):
    """Record hardware telemetry if the device lock was available."""

    device_check: str


class Stage(DeviceCheck):
    """A process, an optional pytest result, or an unmet prerequisite."""

    status: str
    severity: str
    log: str
    command: str
    seconds: float
    cwd: NotRequired[str]
    cuda_visible_devices: NotRequired[str]
    pythonpath: NotRequired[list[str]]
    exit: NotRequired[int]
    signal: NotRequired[int]
    render_environment: NotRequired[dict[str, str]]
    receipt: NotRequired[str]
    reason: NotRequired[str]
    counts: NotRequired[dict[str, int]]
    warnings: NotRequired[int]
    warning_categories: NotRequired[dict[str, int]]
    deselected: NotRequired[int]
    missing: NotRequired[list[str]]
    unexpected: NotRequired[list[str]]
    overlap: NotRequired[list[str]]
    duplicates: NotRequired[list[str]]
    nodes: NotRequired[dict[str, str]]
    issues: NotRequired[dict[str, str]]
    passed: NotRequired[bool]


class Sample(TypedDict):
    """Compare lifetime metrics only across identical workloads."""

    workload: dict[str, object]
    metrics: dict[str, float]


class Changes(TypedDict):
    """Separate unresolved and missing evidence from successful repairs."""

    new: list[str]
    persistent: list[str]
    fixed: list[str]
    missing: list[str]
    performance: dict[str, str | dict[str, float]]
    warning_delta: dict[str, int]


class Comparable(TypedDict):
    """Minimum common fields for comparing reports of one profile."""

    schema: int
    profile: str
    status: str
    stages: dict[str, Stage]
    samples: dict[str, Sample]


class Report(Comparable, PackageEvidence):
    """Identify a complete or interrupted run and its evidence."""

    started: str
    commit: str
    branch: str
    changes: str
    host: str
    system: str
    python: str
    cpu: str
    command: str
    uncovered: list[str]
    physics: str
    comparison: str | Changes
    output: str
    integration_commit: NotRequired[str]
    integration: NotRequired[dict[str, dict[str, object]]]
    imported_quick: NotRequired[dict[str, str]]
    previous: NotRequired[str]


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    data: dict[str, object] = {}
    for name, value in pairs:
        if name in data:
            raise ValueError(f"duplicate receipt key {name!r}")
        data[name] = value
    return data


def _object(value: object) -> TypeGuard[dict[str, object]]:
    # JSON decoders construct only string-keyed dictionaries.
    return isinstance(value, dict)


def _array(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _ids(value: object) -> bool:
    return _array(value) and all(isinstance(v, str) and v.strip() for v in value)


def _valid_receipt(data: object) -> TypeGuard[PytestReceipt]:
    if (
        not _object(data)
        or type(data.get("exit")) is not int
        or not _ids(data.get("selected"))
        or not _ids(data.get("deselected"))
    ):
        return False
    nodes, warnings = data.get("nodes"), data.get("warnings")
    if not _object(nodes) or not _array(warnings):
        return False
    outcomes = ("pass", "fail", "error", "skip", "xfail", "xpass")
    for node, row in nodes.items():
        if (
            not node.strip()
            or not _object(row)
            or row.get("status") not in outcomes
            or not all(isinstance(v, str) for v in row.values())
        ):
            raise ValueError(f"invalid pytest outcome for {node!r}")
    for warning in warnings:
        if (
            not _object(warning)
            or not warning.get("category")
            or not all(isinstance(v, str) for v in warning.values())
        ):
            raise ValueError("invalid pytest warning")
    return True


def read_receipt(path: Path) -> PytestReceipt:
    """Validate the evidence boundary before using potentially truncated child output."""
    data: object = json.loads(path.read_text(), object_pairs_hook=_unique)
    if not _valid_receipt(data):
        raise ValueError("invalid receipt fields")
    return data


def receipt(data: PytestReceipt) -> ReceiptSummary:
    """Keep phase-level skips visible and fail closed on incomplete pytest evidence."""
    selected = data["selected"]
    nodes = {name: item["status"] for name, item in data["nodes"].items()}
    missing = sorted(set(selected) - nodes.keys())
    issues = {name: value for name, value in nodes.items() if value != "pass"}
    excluded = data["deselected"]
    unexpected = sorted(nodes.keys() - set(selected))
    overlap = sorted(set(selected).intersection(excluded))
    duplicates = sorted(
        {
            node
            for items in (selected, excluded)
            for node, count in Counter(items).items()
            if count > 1
        }
    )
    complete = bool(selected) and not (missing or unexpected or overlap or duplicates)
    return {
        "counts": dict(Counter(nodes.values())),
        "warnings": len(data["warnings"]),
        "warning_categories": dict(Counter(w["category"] for w in data["warnings"])),
        "deselected": len(data["deselected"]),
        "missing": missing,
        "unexpected": unexpected,
        "overlap": overlap,
        "duplicates": duplicates,
        "nodes": nodes,
        "issues": issues,
        "passed": complete
        and type(data["exit"]) is int
        and data["exit"] == 0
        and all(
            node == EXPECTED_XFAIL and status == "xfail"
            for node, status in issues.items()
        )
        and "pass" in nodes.values(),
    }


def compare(previous: Comparable, current: Comparable) -> Changes:
    """Track changes at the stage and test level, keeping missing tests unresolved."""
    if (
        previous.get("status") == "incomplete"
        or previous["schema"] != current["schema"]
        or previous["profile"] != current["profile"]
    ):
        raise ValueError("use the same profile and schema for comparison")

    def statuses(report: Comparable) -> dict[str, str]:
        """Preserve stage failures even when a process produced no receipt."""
        result: dict[str, str] = {}
        for stage, data in report["stages"].items():
            result[stage] = data["status"]
            for node, status in data.get("nodes", {}).items():
                result[f"{stage}/{node}"] = status
        return result

    old, new = statuses(previous), statuses(current)
    changes: Changes = {
        "new": [],
        "persistent": [],
        "fixed": [],
        "missing": sorted(old.keys() - new.keys()),
        "performance": {},
        "warning_delta": {},
    }
    for key, value in new.items():
        if value != "pass":
            if old.get(key) == value:
                changes["persistent"].append(key)
            else:
                changes["new"].append(key)
        elif key in old and old[key] != "pass":
            changes["fixed"].append(key)
    for name, stage in current["stages"].items():
        earlier = previous["stages"].get(name)
        if earlier and "warnings" in stage and "warnings" in earlier:
            changes["warning_delta"][name] = stage["warnings"] - earlier["warnings"]
    for device, run in current["samples"].items():
        last = previous["samples"].get(device)
        if (
            not last
            or run["workload"] != last["workload"]
            or run["workload"]["shared_gpu"]
        ):
            changes["performance"][device] = "unmatched workload or shared device"
        else:
            changes["performance"][device] = {
                key: value - last["metrics"][key]
                for key, value in run["metrics"].items()
            }
    return changes


def publish(out: Path, report: Report) -> None:
    """Refresh both reports after each stage so interrupted jobs stay incomplete."""
    lines = [
        f"# MS4 QA · {report['profile']} · {report['status']}",
        "",
        f"QA commit `{report['commit']}` · dirty {bool(report['changes'])}",
        *(
            [f"Integration commit `{report['integration_commit']}`"]
            if "integration_commit" in report
            else []
        ),
        "",
        f"{report['host']} · Python {report['python']} · {report['started']}",
        "",
        "## Coverage limits",
        "",
        *[f"- {item}" for item in report["uncovered"]],
        "",
        "## Results",
        "",
        "| Check | Status | pytest outcomes | Warnings | Seconds |",
        "|---|---|---|---:|---:|",
    ]
    for name, stage in report["stages"].items():
        counts = ", ".join(f"{v} {k}" for k, v in stage.get("counts", {}).items())
        lines.append(
            f"| [{name}]({name}.log) | {stage['status']} | {counts} | "
            f"{stage.get('warnings', '—')} | {stage['seconds']:.2f} |"
        )
    for name, stage in report["stages"].items():
        if stage["status"] != "pass" or stage.get("issues"):
            lines.extend(
                [
                    "",
                    f"### {name} · {stage['severity']}",
                    "",
                    f"`{stage['command']}`",
                    "",
                ]
            )
            lines.extend(f"- {s} · `{n}`" for n, s in stage.get("issues", {}).items())
            if reason := stage.get("reason"):
                lines.append(reason)
    for device, item in report.get("integration", {}).items():
        lines.extend(
            [
                "",
                f"## {device} PickCube",
                "",
                f"Semantic checks {item.get('semantic_status', 'incomplete')}. "
                f"Numerical comparison {item.get('numeric_status', 'incomplete')}. "
                f"Trajectory {item.get('trajectory_status', 'incomplete')}. "
                f"C/D frames {item.get('frame_status', 'incomplete')}. "
                f"Camera errors {item.get('camera_errors', {})}. "
                f"[Comparison]({device}/comparison.json) · [Inputs](sources.json)",
            ]
        )
    lines.extend(
        [
            "",
            "## Physical evidence",
            "",
            report["physics"],
            "",
            "## Repeated lifetimes",
            "",
        ]
    )
    for device, sample in report["samples"].items():
        lines.append(f"- {device} · shared GPU {sample['workload']['shared_gpu']}")
        lines.extend(f"  - {key} = {v:.4f}" for key, v in sample["metrics"].items())
    lines.extend(
        [
            "",
            "## Changes",
            "",
            "```json",
            json.dumps(report["comparison"], indent=2),
            "```",
            "",
            "The [report](report.json) describes the runner. Each pytest receipt "
            "records its own interpreter, search path and package resolution.",
            "",
            *(
                f"- [{stage} receipt]({item['receipt']})"
                for stage, item in report["stages"].items()
                if "receipt" in item
            ),
        ]
    )
    for name, content in (
        ("report.md", "\n".join(lines)),
        ("report.json", json.dumps(report, indent=2, allow_nan=False)),
    ):
        tmp = out / (name + ".tmp")
        tmp.write_text(content + "\n")
        tmp.replace(out / name)
