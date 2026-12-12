"""Ownership, rollback, scene generations and actual CPU readback."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from mani_skill.asset_manager import (
    AssetCache,
    AssetFile,
    AssetManager,
    AssetRecorder,
    AssetRegistry,
    AssetSpec,
    IntegrityError,
    ManifestError,
    verify_run,
)
from mani_skill.asset_manager._io import digest

if TYPE_CHECKING:
    from .conftest import Origin


class Task:
    """Local builder-shaped test double with no simulator dependency."""

    agent = None
    num_envs = 2

    def __init__(self, entry: Path):
        self.entry = entry
        self.log: list[str] = []
        self.scene = self.build()
        self.info: dict[str, Any] = {
            "env_id": "test",
            "num_envs": self.num_envs,
            "backend": {"physics_backend": "newton.fixture"},
            "simulation": {"compiled": {"solver_implementation": "Fixture"}},
            "robot_description_sha256": None,
        }

    def build(self):
        builder = SimpleNamespace(
            collision_records=[], visual_records=[SimpleNamespace(filename=self.entry)]
        )
        sim = SimpleNamespace(
            actors={"object": SimpleNamespace(builder=builder)}, articulations={}
        )
        return SimpleNamespace(physics_sim=sim, render_sim=sim)

    def get_runtime_config(self):
        return self.info

    def reset(self, **kwargs: Any):
        self.log.append("reset")
        if kwargs.get("reconfigure"):
            self.scene = self.build()
        return kwargs, None

    def close(self):
        self.log.append("native.close")


class Owner:
    def __init__(self, env: Task, fail: str = ""):
        self.env = env
        self.fail = fail

    def get_runtime_config(self) -> dict[str, Any]:
        if self.fail == "readback":
            raise RuntimeError("owner readback failed")
        return {**self.env.get_runtime_config(), "vision": {"implementation": "Test"}}

    def reset(self, **kwargs: Any):
        if self.fail == "reset":
            raise RuntimeError("reset failed")
        return self.env.reset(**kwargs)

    def close(self):
        self.env.log.append("owner.close")
        if self.fail == "close":
            raise RuntimeError("owner close failed")
        self.env.close()


@pytest.fixture
def native(tmp_path: Path) -> tuple[AssetManager, Task]:
    entry = tmp_path / "surface.obj"
    entry.write_text("# test\n")
    spec = AssetSpec("item", "a", "Surface", "mesh", entry.name)
    return AssetManager(AssetRegistry([spec], local_root=tmp_path)), Task(entry)


def test_generation_order(native: tuple[AssetManager, Task], tmp_path: Path):
    manager, task = native
    recorder = AssetRecorder(manager, history=True)
    with recorder.environment(lambda: task, "item") as session:
        assert session.owner is task
        assert session.bind(Owner) is session.owner
        with pytest.raises(ManifestError, match="already"):
            session.bind(Owner)
        session.reset(seed=[7], options={"reset_mask": [False, True]})
        session.reset(env_idx=[])
        assert session.generation == 0
        session.reset(seed=9, reconfigure=True)
        assert session.generation == 1
        session.checkpoint()
        runtime = session.owner.get_runtime_config()
    assert task.log == ["reset"] * 3 + ["owner.close", "native.close"]
    with pytest.raises(ManifestError, match="closed"):
        session.reset()
    path = tmp_path / "run.json"
    recorder.save_run(path)
    verify_run(path, manager, runtime_config=runtime).require_match()
    runtime["observation"] = "changed"
    assert "observation" in str(
        verify_run(path, manager, runtime_config=runtime).errors
    )
    data = recorder.run_record()
    assert len(data["runtime_configs"]) == 2
    events = data["events"]
    assert [e["operation"] for e in events] == [
        "build",
        "bind",
        "reset",
        "reset",
        "reset",
        "checkpoint",
    ]
    assert [e["details"]["reset"]["scope"] for e in events[2:5]] == [
        "partial",
        "empty",
        "full",
    ]
    assert events[2]["details"]["reset"]["worlds"] == [1]
    assert events[-1]["details"]["generation"] == 1
    assert "observation" not in path.read_text()


@pytest.mark.parametrize(
    "bad", ["generation", "world", "build", "summary", "runtime", "option"]
)
def test_invalid_lifecycle(native: tuple[AssetManager, Task], tmp_path: Path, bad: str):
    manager, task = native
    recorder = AssetRecorder(manager, history=True)
    with recorder.environment(lambda: task, "item") as session:
        session.reset(env_idx=[1])
    data = recorder.run_record()
    event = data["events"][1]
    details = event["details"]
    if bad == "generation":
        details["generation"] = True
    if bad == "world":
        details["reset"]["worlds"] = [7]
    if bad == "build":
        details["session"] = 1
    if bad == "option":
        details["reset"]["other_option_names"] = "not a list"
    if bad in ("runtime", "summary"):
        cfg = data["runtime_configs"].pop(event["runtime_sha256"])
        cfg["backend"]["physics_backend"] = "unknown"
        key = digest(cfg) if bad == "summary" else event["runtime_sha256"]
        data["runtime_configs"][key] = cfg
        for ev in data["events"]:
            ev["runtime_sha256"] = key
    data.pop("run_sha256")
    data["run_sha256"] = digest(data)
    path = tmp_path / "resealed.json"
    path.write_text(json.dumps(data))
    assert not verify_run(path, manager).ok


@pytest.mark.parametrize(
    "fail", ["factory", "wrapper", "readback", "reset", "close", "consumer"]
)
def test_owner_failure_paths(native: tuple[AssetManager, Task], fail: str):
    manager, task = native
    r = AssetRecorder(manager, history=True)

    def create():
        if fail == "factory":
            raise RuntimeError("factory failed")
        return task

    def bind(t: Task):
        if fail == "wrapper":
            raise RuntimeError("wrapper failed")
        return Owner(t, fail)

    with pytest.raises(RuntimeError, match="failed"):
        with r.environment(create, "item") as session:
            session.bind(bind)
            if fail == "reset":
                session.reset()
            if fail == "consumer":
                raise RuntimeError("consumer failed")
    if fail == "factory":
        assert not task.log
        with pytest.raises(ManifestError, match="no successful"):
            r.run_record()
    else:
        assert task.log == (
            ["native.close"] if fail == "wrapper" else ["owner.close", "native.close"]
        )
        events = r.run_record()["events"]
        assert [e["operation"] for e in events] == (
            ["build"] if fail in ("wrapper", "readback") else ["build", "bind"]
        )


def test_external_rebuild_and_mutation_fail_closed(native: tuple[AssetManager, Task]):
    manager, task = native
    r = AssetRecorder(manager, history=True)
    with r.environment(lambda: task, "item") as session:
        task.reset(reconfigure=True)
        with pytest.raises(ManifestError, match="outside"):
            session.checkpoint()
        with pytest.raises(ManifestError, match="invalidated"):
            session.reset()
    assert task.log[-1] == "native.close"

    def mutate():
        task.entry.write_text("# changed\n")
        return task

    previous = r.run_record()
    with pytest.raises(IntegrityError, match="during load.*surface.obj"):
        with r.environment(mutate, "item"):
            pytest.fail("must not hand out an invalid environment")
    assert previous == r.run_record() and task.log.count("native.close") == 2


def test_observer_failure_after_binding_closes_owner(native: tuple[AssetManager, Task]):
    manager, task = native
    calls = 0

    @contextmanager
    def observe(paths: tuple[Path, ...]) -> Generator[dict[Path, int], None, None]:
        nonlocal calls
        assert task.entry in paths
        calls += 1
        yield {}
        if calls == 2:
            raise RuntimeError("no observation")

    r = AssetRecorder(manager, history=True, read_observer=observe)
    with pytest.raises(RuntimeError, match="no observation"):
        with r.environment(lambda: task, "item") as session:
            session.bind(Owner)
    assert task.log == ["owner.close", "native.close"]
    assert len(r.run_record()["events"]) == 1


def test_remote_lease_through_close(origin: Origin, tmp_path: Path):
    payload = b"# leased"
    url = origin.route("/mesh", payload)
    spec = AssetSpec(
        "item",
        "a",
        "Surface",
        "mesh",
        "mesh.obj",
        origin="remote",
        files=(AssetFile("mesh.obj", hashlib.sha256(payload).hexdigest(), (url,)),),
    )
    cache = AssetCache(tmp_path / "cache", offline=False)
    manager = AssetManager(AssetRegistry([spec]), cache=cache)
    r = AssetRecorder(manager, history=True)
    entry = cache.path(spec)
    ready = threading.Event()

    class Borrower(Task):
        def close(self):
            assert self.entry.read_bytes() == payload
            super().close()

    def evict():
        ready.set()
        return cache.evict(spec)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with r.environment(lambda: Borrower(entry), "item") as session:
            session.bind(Owner)
            future = pool.submit(evict)
            assert ready.wait(timeout=3)
            session.reset(reconfigure=True)
            assert not future.done()
        assert future.result(timeout=3)
    assert not entry.exists() and len(origin.requests) == 1
    record = tmp_path / "run.json"
    r.save_run(record)
    assert not verify_run(record, manager).ok
    assert len(origin.requests) == 1


@pytest.mark.slow
@pytest.mark.parametrize(
    ("backend", "solver"),
    [
        ("newton.mj_warp", "SolverMuJoCo"),
        ("newton.steel", "SolverSteel"),
    ],
)
def test_live_session_on_cpu(backend: str, solver: str, tmp_path: Path):
    pytest.importorskip("newton")
    pytest.importorskip("mujoco_warp")
    import numpy as np

    from mani_skill.envs import make

    def create():
        return make(
            "PickCube-v1",
            num_envs=2,
            physics_backend=backend + ":cpu",
            control_mode="pd_joint_delta_pos",
        )

    r = AssetRecorder(history=True)
    report = tmp_path / "run.json"
    with r.environment(create, "panda", "table") as session:
        env = session.native
        old = env.scene
        session.reset(seed=137)
        action = np.full(env.action_space.shape, 0.025, dtype=np.float32)
        env.step(action)
        initial = env.get_obs()
        assert isinstance(initial, np.ndarray)
        original = initial[0].copy()
        state, _ = session.reset(seed=[129], options={"env_idx": np.array([1])})
        np.testing.assert_array_equal(state[0], original)
        np.testing.assert_array_equal(env.elapsed_steps, [1, 0])
        session.reset(seed=42)
        assert session.generation == 0 and env.scene is old
        session.reset(seed=137, options={"reconfigure": True})
        assert session.generation == 1 and env.scene is not old
        env.step(action)
        rebuilt = env.get_obs()
        assert isinstance(rebuilt, np.ndarray)
        np.testing.assert_allclose(rebuilt[0], original, atol=2e-5, rtol=0)
        session.checkpoint()
        live = env.get_runtime_config()
        r.save_run(report)
        verify_run(report, runtime_config=live).require_match()
    with pytest.raises(RuntimeError, match="closed"):
        env.get_runtime_config()
    run = json.loads(report.read_text())
    events = run["events"]
    assert [e["details"].get("generation", 0) for e in events] == [0, 0, 0, 0, 1, 1]
    assert events[2]["details"]["reset"]["worlds"] == [1]
    assert events[4]["details"]["reset"]["reconfigure_requested"]
    for cfg in run["runtime_configs"].values():
        assert (
            cfg["num_envs"] == 2
            and cfg["requested"]["physics_backend"] == backend + ":cpu"
        )
        assert cfg["backend"]["physics_backend"] == backend
        compiled = cfg["simulation"]["compiled"]
        assert compiled["solver_implementation"] == solver
        assert compiled["model_device"] == "cpu"


@pytest.mark.slow
def test_mjwarp_iteration_summary_readback(tmp_path: Path):
    pytest.importorskip("newton")
    pytest.importorskip("mujoco_warp")
    from inspect import signature

    from mani_skill.envs import make
    from mani_skill.sim.newton.sim import NewtonSimConfig

    if "iteration_warnings" not in signature(NewtonSimConfig).parameters:
        pytest.skip("the asset branch base predates the core iteration monitor")
    options: dict[str, Any] = {"iteration_warnings": "summary", "check_capacity": True}
    r = AssetRecorder(history=True)
    with r.environment(
        lambda: make(
            "PickCube-v1",
            physics_backend="newton.mj_warp:cpu",
            sim_config=NewtonSimConfig(**options),
        ),
        "panda",
        "table",
    ) as session:
        session.native.step(None)
        session.checkpoint()
    data = r.run_record()
    assert len(data["runtime_configs"]) == 2
    key = data["events"][-1]["runtime_sha256"]
    last = data["runtime_configs"][key]
    assert last["requested"]["sim_config"]["iteration_warnings"] == "summary"
    assert last["simulation"]["compiled"]["capacity_check"]
    assert not any(last["simulation"]["compiled"]["iteration_warning_prints"].values())
    assert last["simulation"]["iteration_flags_since_compile"]["world_steps"] > 0
    r.save_run(tmp_path / "run.json")
    verify_run(tmp_path / "run.json").require_match()


@pytest.mark.slow
def test_core_and_recorder_close_different_failure_boundaries():
    pytest.importorskip("newton")
    pytest.importorskip("mujoco_warp")
    from collections.abc import Sequence

    from mani_skill.envs.tasks.pick_cube import PickCube

    retained: list[PickCube] = []

    class Broken(PickCube):
        def _initialize_episode(
            self,
            env_idx: Sequence[int] | None = None,
            options: dict[str, Any] | None = None,
        ) -> None:
            retained.append(self)
            raise RuntimeError("deliberate episode failure")

    def create():
        task = PickCube(physics_backend="newton.mj_warp:cpu")
        retained.append(task)
        return task

    r = AssetRecorder(history=True)
    with pytest.raises(RuntimeError, match="deliberate episode failure"):
        with r.environment(
            lambda: Broken(physics_backend="newton.mj_warp:cpu"),
            "panda",
            "table",
        ):
            pytest.fail("task hooks must run before yielding")
    with pytest.raises(IntegrityError, match="unaccounted files"):
        with r.environment(create, "panda"):
            pytest.fail("builder coverage must be checked before yielding")
    assert len(retained) == 2
    for task in retained:
        with pytest.raises(RuntimeError, match="closed"):
            task.get_runtime_config()
    with pytest.raises(ManifestError, match="no successful"):
        r.manifest()


def test_unpinned_drift_blocked_before_native_rebuild(
    native: tuple[AssetManager, Task],
):
    manager, task = native
    r = AssetRecorder(manager, history=True)
    with r.environment(lambda: task, "item") as session:
        task.entry.write_bytes(b"# newer version\n")
        with pytest.raises(IntegrityError, match="within one experiment.*surface.obj"):
            session.reset(reconfigure=True)
        assert not task.log
    assert task.log == ["native.close"]
    assert len(r.run_record()["events"]) == 1
