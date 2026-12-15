"""Offline checks for the two independent PickCube captures."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mani_skill.asset_manager import (
    explain_run,
    sha256_file,
    verify_manifest,
    verify_run,
)
from mani_skill.asset_manager._io import canonical, read_json

Record = dict[str, Any]
Arrays = dict[str, NDArray[Any]]
_PHASES = ("initial", "stepped", "partial", "full", "rebuilt", "replayed")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _same(first: NDArray[Any], second: NDArray[Any], label: str) -> None:
    require(
        first.shape == second.shape and first.dtype == second.dtype,
        f"{label} layout changed",
    )
    if first.dtype.kind == "f":
        np.testing.assert_allclose(
            first, second, atol=2e-5, rtol=0, equal_nan=False, err_msg=label
        )
    else:
        np.testing.assert_array_equal(first, second, err_msg=label)


def _samples(location: Path, run: Record) -> Arrays:
    meta = run["metadata"]
    require(
        sha256_file(location) == meta["samples_sha256"], "sample file SHA-256 mismatch"
    )
    with np.load(location, allow_pickle=False) as saved:
        arrays: Arrays = {k: saved[k] for k in saved.files}
    require(
        all(a.dtype.kind in "uibf" and np.isfinite(a).all() for a in arrays.values()),
        "invalid sample values",
    )
    events = run["events"]
    rows: list[Record] = meta["samples"]
    require([row["name"] for row in rows] == list(_PHASES), "sample order changed")
    require(
        [row["generation"] for row in rows] == [0, 0, 0, 0, 1, 1],
        "incorrect sample generations",
    )
    expected = {"action"}
    prior = -1
    fields = {"state", "elapsed"}
    if meta["vision"]:
        fields.update(("rgb", "depth", "pointcloud", "segmentation"))
    for row in rows:
        name, index = row["name"], row["event"]
        require(prior < index < len(events), "sample is not linked to a later event")
        prior = index
        event = events[index]
        require(
            event["details"]["generation"] == row["generation"],
            "wrong native generation",
        )
        active = set(fields)
        if name in ("stepped", "replayed"):
            active.update(("reward", "terminated", "truncated", "success"))
        require(sorted(active) == row["channels"], f"{name} channels differ")
        expected.update(f"{name}_{k}" for k in active)
        clock = event["observation_clock"]
        if clock is not None:
            np.testing.assert_array_equal(
                arrays[name + "_elapsed"], clock["elapsed_steps"]
            )
    require(set(arrays) == expected, "missing or unexpected sample arrays")
    action = run["runtime_configs"][events[0]["runtime_sha256"]]["single_action"]
    require(
        list(arrays["action"].shape) == [2, *action["shape"]]
        and arrays["action"].dtype == action["dtype"] == "float32",
        "action differs from compiled task layout",
    )
    np.testing.assert_array_equal(
        arrays["action"], np.full_like(arrays["action"], 0.025)
    )
    for name, elapsed in zip(
        _PHASES, ([0, 0], [1, 1], [1, 0], [0, 0], [0, 0], [1, 1]), strict=True
    ):
        np.testing.assert_array_equal(arrays[name + "_elapsed"], elapsed)
    for k in fields:
        _same(
            arrays["stepped_" + k][0],
            arrays["partial_" + k][0],
            "unselected world " + k,
        )
        _same(arrays["initial_" + k], arrays["full_" + k], "full reset " + k)
        _same(arrays["initial_" + k], arrays["rebuilt_" + k], "scene rebuild " + k)
    for k in rows[-1]["channels"]:
        _same(arrays["stepped_" + k], arrays["replayed_" + k], "fixed action " + k)
    return arrays


def _case(folder: Path, second: bool) -> tuple[Record, Arrays, Record]:
    verify_manifest(folder / "assets.json").require_match()
    run = read_json(folder / "run.json")
    summary = explain_run(folder / "run.json", run_sha256=run["run_sha256"])
    rebuilds = [e["rebuild"] for e in summary["events"] if e["rebuild"] is not None]
    require(
        len(rebuilds) == 1 and not rebuilds[0]["topology_changed"],
        "expected one reconstruction with identical PickCube builder topology",
    )
    meta = run["metadata"]
    require(meta["closed"] is True, "missing close evidence")
    require(meta["verified_original_before_build"] is second, "wrong replay role")
    require(
        canonical(run["manifest"]) == canonical(read_json(folder / "assets.json")),
        "separate and embedded asset manifests disagree",
    )
    verify_run(
        folder / "preflight.json", run_sha256=meta["preflight_run_sha256"]
    ).require_match()
    preflight = read_json(folder / "preflight.json")
    assets = run["manifest"]["assets"]
    require(
        preflight["manifest"]["assets"] == assets,
        "preflight and build resources disagree",
    )
    trees = {f"{a['id']}@{a['version']}": a["tree_sha256"] for a in assets}
    require(
        meta["trees"] == trees == preflight["metadata"]["trees"],
        "preflight tree mismatch",
    )
    events = run["events"]
    backend = meta["requested_backend"]
    solver = {"newton.steel": "SolverSteel", "newton.mj_warp": "SolverMuJoCo"}[backend]
    for config in run["runtime_configs"].values():
        compiled = config["simulation"]["compiled"]
        require(
            config["env_id"] == "PickCube-v1"
            and config["robot_uid"] == "panda"
            and config["num_envs"] == 2
            and config["control_mode"] == "pd_joint_delta_pos"
            and config["requested"]["physics_backend"] == backend + ":cpu"
            and config["backend"]["physics_backend"] == backend
            and compiled["solver_implementation"] == solver
            and compiled["model_device"] == "cpu",
            "unexpected task, controller or compiled backend",
        )
    bindings = [e["details"]["visual"] for e in events if "visual" in e["details"]]
    require(
        len(bindings) == (2 if meta["visual_parts"] else 0), "missing visual bindings"
    )
    if bindings:
        require(bindings[0] == bindings[1], "decoded parts changed when rebuilding")
    resets = [e["details"]["reset"] for e in events if e["operation"] == "reset"]
    seed = meta["seed"]
    require(
        [(r["seed"], r["worlds"], r["reconfigure_requested"]) for r in resets]
        == [
            (seed, None, False),
            (seed + 1, [1], False),
            (seed, None, False),
            (seed, None, True),
        ],
        "unexpected reset sequence",
    )
    require(
        events[0]["operation"] == "build"
        and (events[1]["operation"] == "bind") == meta["vision"],
        "expected native construction before wrapper binding",
    )
    return run, _samples(folder / "samples.npz", run), rebuilds[0]


def _portable(run: Record) -> list[Record]:
    """The checkout commit can be unknown in a copied package."""
    events = deepcopy(run["events"])
    for event in events:
        runtime = deepcopy(run["runtime_configs"][event.pop("runtime_sha256")])
        runtime.pop("source", None)
        event["runtime"] = runtime
        # Buffer sizes and repeated reads may differ for the same logical I/O.
        for read in event["observed_reads"] or ():
            read.pop("bytes")
        if "visual" in event["details"]:
            event["details"]["visual"].pop("asset_manifest_sha256")
    return events


def compare(out: Path) -> Record:
    """Recheck portable file, runtime, evidence and numerical contracts."""
    original, a, delta = _case(out / "original", False)
    relocated, b, other = _case(out / "relocated", True)
    require(delta == other, "reconstruction evidence differs")
    require(
        original["metadata"]["source_context"]
        == relocated["metadata"]["source_context"],
        "relocated Python code or source revisions changed",
    )
    for key in ("uses", "assets"):
        require(
            original["manifest"][key] == relocated["manifest"][key],
            f"relocated manifest {key} changed",
        )
    require(
        canonical(_portable(original)) == canonical(_portable(relocated)),
        "relocated event evidence or runtime differs",
    )
    require(
        original["resources"] == relocated["resources"],
        "relocated read coverage changed",
    )
    require(a.keys() == b.keys(), "relocated sample keys changed")
    for name in a:
        _same(a[name], b[name], f"relocated {name}")
    first = original["events"][0]
    config = original["runtime_configs"][first["runtime_sha256"]]
    meta = original["metadata"]
    for key in ("io_observer", "trimesh_version"):
        require(meta.get(key) == relocated["metadata"].get(key), f"changed {key}")
    result: Record = {
        "schema": "ms4.assets.pickcube-replay/v1",
        "backend": config["backend"]["physics_backend"],
        "source_context": meta["source_context"],
        "compiled_solver": config["simulation"]["compiled"]["solver_implementation"],
        "worlds": config["num_envs"],
        "vision": meta["vision"],
        "visual_parts": meta["visual_parts"],
        "io_observer": meta["io_observer"],
        "read_windows": [
            {
                "operation": e["operation"],
                "generation": e["details"].get("generation", 0),
                "files": None
                if e["observed_reads"] is None
                else len(e["observed_reads"]),
            }
            for e in original["events"]
        ],
        "unknown_reads": [
            r["path"] for r in original["resources"] if r["read"] == "unknown"
        ],
        "rebuild": delta,
        "resources": len(original["resources"]),
        "samples": len(a),
        "max_abs_state_error": max(
            float(np.max(np.abs(a[k] - b[k]))) for k in a if k.endswith("_state")
        ),
        "all_arrays_exact": all(np.array_equal(a[k], b[k]) for k in a),
        "framework_context_changed": original["manifest"]["framework"]
        != relocated["manifest"]["framework"],
        "captures": [
            {"run_sha256": r["run_sha256"], "manifest_sha256": r["manifest_sha256"]}
            for r in (original, relocated)
        ],
    }

    if meta["io_observer"] == "trimesh.read":
        result["trimesh_version"] = meta["trimesh_version"]
        result["stream_windows"] = [
            {
                "event": i,
                "files": sum("stream_sha256" in row for row in e["observed_reads"]),
                "complete_reads": sum(
                    row.get("complete_reads", 0) for row in e["observed_reads"]
                ),
            }
            for i, e in enumerate(original["events"])
            if e["observed_reads"] is not None
        ]
    return result
