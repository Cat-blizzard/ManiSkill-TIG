"""Intervene once in the first CPU dense assembly for every archived StackCube seed.

Run in a separate process with Newton 1.8.0, MuJoCo Warp 3.17 and Warp 1.19.
The temporary launch hook is process-wide and depends on this exact kernel ABI.
It never permutes geometry, controls or persistent solver state.

    python -m benchmarks.stackcube_assembly --out assembly.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import mujoco_warp as mjw  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import warp as wp
from numpy.typing import NDArray

from benchmarks.common.solver_probe import array_digest
from benchmarks.common.stackcube import set_initial_state
from benchmarks.ms3 import task_success
from benchmarks.scenes import tasks
from benchmarks.scenes.env import ParityEnv
from benchmarks.scenes.physical_replay import recording_inputs, replay_config

Array = NDArray[Any]
TASK = "StackCube-v1"
FIXTURE = "9f7d41edc5cf951e4884dae9687ceea1b5f029af7eb5c1996dcf529c290a563d"
TICK = 514
SHIFT = 12
NV = 27
CONTACT_ELLIPTIC = 7
VERSIONS = {"newton": "1.8.0", "warp-lang": "1.19.0", "mujoco-warp": "3.17.0"}


@contextmanager
def _rotate(
    arrays: list[Array], rows: list[Array], shift: int
) -> Generator[None, None, None]:
    """Permute whole contact terms within each world, even for non-contiguous rows."""
    if any(len(a) != len(rows) for a in arrays):
        raise ValueError("inconsistent world counts")
    originals = [[a[w, ix].copy() for a in arrays] for w, ix in enumerate(rows)]
    try:
        if shift:
            for w, ix in enumerate(rows):
                for a, before in zip(arrays, originals[w], strict=True):
                    a[w, ix] = np.roll(before, shift, axis=0)
        yield
    finally:
        for w, ix in enumerate(rows):
            for a, before in zip(arrays, originals[w], strict=True):
                a[w, ix] = before
                np.testing.assert_array_equal(a[w, ix], before)


def _assemble(d: Any, advance: Callable[[], None], shift: int) -> dict[str, Any]:
    """Read the first M + J^T D J before the solving kernels consume it."""
    if not d.qvel.device.is_cpu:
        raise RuntimeError("the intervention requires synchronous CPU views")
    warp: Any = wp
    tiled = warp.launch_tiled
    sample: dict[str, Any] = {}

    def intercept(*args: Any, **kwargs: Any) -> Any:
        inputs = kwargs.get("inputs", ())
        if sample or len(inputs) != 8 or inputs[4] is not d.efc.J:
            return tiled(*args, **kwargs)
        expected = [d.nefc, d.M, d.efc.J, d.efc.D, d.efc.state]
        if any(x is not y for x, y in zip(inputs[2:7], expected, strict=True)):
            raise RuntimeError("unexpected dense assembly signature")
        counts: Array = d.nefc.numpy()
        types: Array = d.efc.type.numpy()
        if (counts < 0).any() or (counts > types.shape[1]).any():
            raise ValueError("invalid constraint counts")
        arrays: list[Array] = [v.numpy() for v in inputs[4:7]]
        rows = [
            np.flatnonzero(types[w, :n] == CONTACT_ELLIPTIC)
            for w, n in enumerate(counts)
        ]
        sample["rows"] = [len(ix) for ix in rows]
        sample["done"] = inputs[7].numpy().astype(bool).tolist()
        sample["terms"] = [
            array_digest([d.M.numpy()[w], types[w, :n], *(a[w, :n] for a in arrays)])
            for w, n in enumerate(counts)
        ]
        with _rotate(arrays, rows, shift):
            result = tiled(*args, **kwargs)
            h = kwargs["outputs"][0].numpy()
            i, j = np.triu_indices(NV)
            sample["matrix"] = h[:, i, j].copy()
        return result

    with patch.object(wp, "launch_tiled", intercept):
        advance()
    if "matrix" not in sample:
        raise RuntimeError("first dense assembly was not observed")
    sample["qvel"] = d.qvel.numpy().copy()
    if not all(np.isfinite(sample[k]).all() for k in ("matrix", "qvel")):
        raise ValueError("non-finite diagnostic")
    return sample


def _episode(seeds: Sequence[int], shift: int, ordered: bool = False) -> dict[str, Any]:
    rec, data, digest = recording_inputs(TASK, seeds=seeds)
    if digest != FIXTURE or any(len(x) * 4 < TICK for x in data.actions):
        raise RuntimeError("unexpected fixture or incomplete intervention window")
    n = len(seeds)
    env = ParityEnv(
        tasks.replay_scene(rec),
        num_envs=n,
        device="cpu",
        control_mode="pd_joint_pos",
        sim_config=replace(
            replay_config(rec, graph=False), deterministic_contacts=ordered
        ),
    )
    finals: list[dict[str, Array] | None] = [None] * n
    sample: dict[str, Any] = {}
    tick = 0
    hashes = [hashlib.sha256() for _ in seeds]
    lengths = [len(actions) * 4 for actions in data.actions]
    try:
        env.on_episode_start = lambda task: set_initial_state(task, data)
        env.reset()
        if (
            env.get_runtime_config()["simulation"]["compiled"]["deterministic_contacts"]
            != ordered
        ):
            raise RuntimeError(
                "effective collision order does not match the requested mode"
            )
        solver = cast(Any, env.scene.physics_sim)._solver
        d = solver.mjw_data
        if d.nworld != n or solver.mjw_model.nv != NV or solver.mjw_model.is_sparse:
            raise RuntimeError("unexpected model")
        advance = solver._mujoco_warp_step
        warnings = int(mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS)

        def step() -> None:
            nonlocal tick
            tick += 1
            if tick == TICK:
                before: list[Array] = [
                    getattr(d, key).numpy()
                    for key in (
                        "qpos",
                        "qvel",
                        "qacc_warmstart",
                        "ctrl",
                        "qfrc_applied",
                        "xfrc_applied",
                    )
                ]
                sample["input"] = [
                    array_digest([a[w] for a in before]) for w in range(n)
                ]
                sample.update(_assemble(d, advance, shift))
            else:
                advance()
            if (d.overflow.numpy().astype(np.int64) & ~warnings).any():
                raise RuntimeError(f"capacity loss at tick {tick}")
            state = np.concatenate((d.qpos.numpy(), d.qvel.numpy()), axis=1)
            if not np.isfinite(state).all():
                raise ValueError(f"non-finite state at tick {tick}")
            state[state == 0] = 0
            for w, last in enumerate(lengths):
                if tick <= last:
                    hashes[w].update(state[w].tobytes())

        order = list(range(n))
        with patch.object(solver, "_mujoco_warp_step", step):
            tasks._replay_batch(  # pyright: ignore[reportPrivateUsage]
                env,
                tasks.OBJECTS[TASK],
                data,
                tasks.ReplayRun("plain"),
                order,
                order,
                finals,
                [[] for _ in seeds],
            )
    finally:
        env.close()
    if tick != 4 * max(map(len, data.actions)) or any(f is None for f in finals):
        raise RuntimeError("episode incomplete")
    sample["trajectory"] = [h.hexdigest() for h in hashes]
    state = {k: np.stack([f[k] for f in finals if f is not None]) for k in tasks.FINALS}
    for key, a in state.items():
        task_success.require_finite(key, a)
    sample["success"] = task_success.success(TASK, state, data.goal)
    xy = state["final_poses"][:, :, :2].astype(float)
    sample["xy_mm"] = 1000 * np.linalg.norm(xy[:, 0] - xy[:, 1], axis=1)
    return sample


def _compare(
    seeds: Sequence[int], a: dict[str, Any], b: dict[str, Any]
) -> list[dict[str, Any]]:
    for key in ("input", "terms", "rows", "done"):
        if a[key] != b[key]:
            raise ValueError(f"unpaired {key}")
    pairs: list[dict[str, Any]] = []
    for w, seed in enumerate(seeds):
        rows = a["rows"][w]
        active = not a["done"][w] and rows > 0 and SHIFT % rows != 0
        changed = int(np.count_nonzero(a["matrix"][w] != b["matrix"][w]))
        velocity = float(np.max(np.abs(a["qvel"][w] - b["qvel"][w])))
        pairs.append(
            dict(
                seed=seed,
                world=w,
                rows=rows,
                effective=active,
                matrix_changes=changed,
                max_dqvel=velocity,
                input_sha=a["input"][w],
                terms_sha=a["terms"][w],
                native_trajectory=a["trajectory"][w],
                shifted_trajectory=b["trajectory"][w],
                native_mm=float(a["xy_mm"][w]),
                shifted_mm=float(b["xy_mm"][w]),
                native=bool(a["success"][w]),
                shifted=bool(b["success"][w]),
            )
        )
    return pairs


def measure(seeds: Sequence[int], ordered: bool = False) -> dict[str, Any]:
    installed = {k: version(k) for k in VERSIONS}
    if installed != VERSIONS:
        raise RuntimeError(f"unsupported solver ABI {installed!r}")
    groups: dict[str, Any] = {}
    for name, order in (("forward", list(seeds)), ("reverse", list(reversed(seeds)))):
        groups[name] = _compare(
            order, _episode(order, 0, ordered), _episode(order, SHIFT, ordered)
        )
        print(f"{name}: {len(order)} pairs", flush=True)
    return dict(
        versions=installed,
        fixture=FIXTURE,
        tick=TICK,
        shift=SHIFT,
        groups=groups,
        deterministic_contacts=ordered,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(tasks.SEEDS))
    parser.add_argument("--ordered-contacts", action="store_true")
    args = parser.parse_args()
    result = measure(args.seeds, args.ordered_contacts)
    args.out.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
