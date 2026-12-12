"""Summarize QA receipts and compare only observed results, never inferred passes."""

import json
from collections import Counter
from pathlib import Path

EXPECTED_XFAIL = (
    "tests/sim/newton/test_actor.py::test_newton_actor_replication_respects_scene_idxs"
)


def receipt(data: dict) -> dict:
    """Keep phase-level skips visible and fail closed on incomplete pytest evidence."""
    selected = data["selected"]
    nodes = {name: item["status"] for name, item in data["nodes"].items()}
    missing = sorted(set(selected) - nodes.keys())
    issues = {name: value for name, value in nodes.items() if value != "pass"}
    complete = bool(selected) and not missing and len(selected) == len(set(selected))
    return {
        "counts": dict(Counter(nodes.values())),
        "warnings": len(data["warnings"]),
        "warning_categories": dict(Counter(w["category"] for w in data["warnings"])),
        "deselected": len(data["deselected"]),
        "missing": missing,
        "nodes": nodes,
        "issues": issues,
        "passed": complete
        and not data["exit"]
        and all(
            node == EXPECTED_XFAIL and status == "xfail"
            for node, status in issues.items()
        )
        and "pass" in nodes.values(),
    }


def compare(previous: dict, current: dict) -> dict:
    """Track changes at the stage and test level, keeping missing tests unresolved."""
    if (
        previous.get("status") == "incomplete"
        or previous["schema"] != current["schema"]
        or previous["profile"] != current["profile"]
    ):
        raise ValueError("use the same profile and schema for comparison")

    def statuses(report: dict) -> dict:
        """Preserve stage failures even when a process produced no receipt."""
        result = {}
        for stage, data in report["stages"].items():
            result[stage] = data["status"]
            for node, status in data.get("nodes", {}).items():
                result[f"{stage}/{node}"] = status
        return result

    old, new = statuses(previous), statuses(current)
    changes = {
        "new": [],
        "persistent": [],
        "fixed": [],
        "missing": sorted(old.keys() - new.keys()),
    }
    for key, value in new.items():
        if value != "pass":
            group = "persistent" if old.get(key) == value else "new"
            changes[group].append(key)
        elif key in old and old[key] != "pass":
            changes["fixed"].append(key)
    changes["performance"] = {}
    changes["warning_delta"] = {
        name: stage["warnings"] - previous["stages"][name]["warnings"]
        for name, stage in current["stages"].items()
        if "warnings" in stage and "warnings" in previous["stages"].get(name, {})
    }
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


def publish(out: Path, report: dict) -> None:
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
            if stage.get("reason"):
                lines.append(stage["reason"])
    for device, item in report.get("integration", {}).items():
        lines.extend(
            [
                "",
                f"## {device} PickCube",
                "",
                f"Trajectory {item.get('trajectory_status', 'incomplete')}. "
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
            "See [JSON](report.json) for source, packages, arguments and evidence files.",
        ]
    )
    for name, content in (
        ("report.md", "\n".join(lines)),
        ("report.json", json.dumps(report, indent=2, allow_nan=False)),
    ):
        tmp = out / (name + ".tmp")
        tmp.write_text(content + "\n")
        tmp.replace(out / name)
