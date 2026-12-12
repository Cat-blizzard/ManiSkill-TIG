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
    assert all(
        "observation" not in c
        for c in json.loads(path.read_text())["runtime_configs"].values()
    )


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
    assert len(run["topologies"]) == 1
    native_parts = run["topologies"][events[0]["topology_sha256"]]["parts"]
    fingers = [
        p
        for p in native_parts
        if "finger" in (p["link"] or "") and p["role"] == "visual"
    ]
    assert len(fingers) == 2 and all(f["worlds"] == "all" for f in fingers)
    assert fingers[0]["sources"] == fingers[1]["sources"]
    table = [p for p in native_parts if p["instance"] == "table-workspace"]
    assert any(p["role"] == "visual" and p["sources"] for p in table)
    assert any(p["role"] == "collision" and not p["sources"] for p in table)
    if hasattr(env, "get_observation_clock"):
        clocks = [e["observation_clock"] for e in events]
        assert [c["scene_generation"] for c in clocks] == [1, 1, 1, 1, 2, 2]
        assert clocks[2]["elapsed_steps"] == [1, 0] and clocks[2]["physics_steps"] > 0
        assert clocks[4]["physics_steps"] == 0
    else:
        assert all(e["observation_clock"] is None for e in events)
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


def test_wrapper_that_owns_on_entry_closes_once(native: tuple[AssetManager, Task]):
    manager, task = native
    r = AssetRecorder(manager, history=True)

    def own(env: Task) -> Owner:
        env.close()
        raise ValueError("wrapper construction failed after takeover")

    with pytest.raises(ValueError, match="after takeover"):
        with r.environment(lambda: task, "item") as session:
            session.bind(own, owns_on_entry=True)
    assert task.log == ["native.close"]
    assert len(r.run_record()["events"]) == 1


def test_builder_scope_multiplicity_and_role_protection(
    native: tuple[AssetManager, Task], tmp_path: Path
):
    manager, task = native
    actor = task.scene.physics_sim.actors["object"]
    actor.worlds = (1,)
    actor.is_shared = False
    actor.builder.collision_records = actor.builder.visual_records.copy()
    actor.builder.visual_records *= 2
    r = AssetRecorder(manager, history=True)
    r.observe_environment(task, "item")
    path = tmp_path / "topology.json"
    r.save_run(path)
    verify_run(path, manager).require_match()
    run = r.run_record()
    topo = run["topologies"].pop(run["events"][0]["topology_sha256"])
    parts = topo["parts"]
    assert [(p["role"], p["part"]) for p in parts] == [
        ("visual", 0),
        ("visual", 1),
        ("collision", 0),
    ]
    assert all(
        p["worlds"] == [1] and p["sources"] == parts[0]["sources"] for p in parts
    )
    parts[2]["sources"] = []
    key = digest(topo)
    run["events"][0]["topology_sha256"] = key
    run["topologies"][key] = topo
    run.pop("run_sha256")
    run["run_sha256"] = digest(run)
    path.write_text(json.dumps(run))
    assert "builder file coverage" in str(verify_run(path, manager).errors)


@pytest.mark.parametrize("history", [False, True])
def test_observation_clock_is_a_boundary_not_a_cache_key(
    native: tuple[AssetManager, Task], history: bool
):
    manager, task = native

    class InFlight(Task):
        ticks = 0

        def get_observation_clock(self):
            self.ticks += 1
            return {
                "scene_generation": 1,
                "physics_steps": self.ticks,
                "elapsed_steps": [0, 0],
                "sim_time_seconds": self.ticks / 240,
            }

    in_progress = InFlight(task.entry)
    r = AssetRecorder(manager, history=history)
    with pytest.raises(IntegrityError, match="observation clock changed"):
        r.build_environment(lambda: in_progress, "item")
    assert in_progress.log == ["native.close"]
    with pytest.raises(ManifestError, match="no successful"):
        r.manifest()


def test_explain_interleaved_builds_and_read_scope(
    native: tuple[AssetManager, Task], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from mani_skill.asset_manager import explain_run

    manager, task = native
    task.entry.write_text("mtllib coat.mtl\n")
    (tmp_path / "coat.mtl").write_text("newmtl green\n")
    other = Task(task.entry)
    # Two sessions for the same asset. Compare only each session's own builds.
    windows = iter(
        [{"surface.obj", "coat.mtl"}, set[str](), {"surface.obj"}, {"coat.mtl"}]
    )

    @contextmanager
    def observe(paths: tuple[Path, ...]) -> Generator[dict[Path, int], None, None]:
        names = next(windows)
        yield {path: len(path.read_bytes()) for path in paths if path.name in names}

    r = AssetRecorder(manager, history=True, read_observer=observe)
    original = task.build

    def with_collision():
        scene = original()
        actor = scene.physics_sim.actors["object"]
        actor.builder.collision_records.append(SimpleNamespace(filename=task.entry))
        return scene

    with (
        r.environment(lambda: task, "item") as a,
        r.environment(lambda: other, "item@a") as b,
    ):
        monkeypatch.setattr(task, "build", with_collision)
        a.reset(reconfigure=True)
        b.reset(reconfigure=True)
    path = tmp_path / "two.json"
    r.save_run(path)
    digest = r.run_record()["run_sha256"]
    report = explain_run(path, manager, run_sha256=digest)
    assert report["run_sha256"] == digest
    assert report["assets"][0]["asset"] == "item@a"
    assert len(report["resources"]) == 2
    first, second, third, fourth = report["events"]
    assert first["requests"] == [{"requested": "item", "resolved": "item@a"}]
    assert (
        second["runtime"]["solver"] == "Fixture" and second["runtime"]["device"] is None
    )
    assert third["rebuild"]["previous_build"] == 0
    assert third["rebuild"]["topology_changed"] is True
    item = {"asset": "item@a", "path": "surface.obj"}
    side = {"asset": "item@a", "path": "coat.mtl"}
    assert third["rebuild"]["builder_added"] == [{**item, "role": "collision_mesh"}]
    assert third["rebuild"]["positive_io"] == {
        "both_windows": [item],
        "earlier_only": [side],
        "later_only": [],
    }
    assert fourth["rebuild"]["previous_build"] == 1
    assert fourth["rebuild"]["topology_changed"] is False
    assert fourth["rebuild"]["positive_io"]["later_only"] == [side]
    with pytest.raises(ManifestError, match="run SHA-256"):
        explain_run(path, manager, run_sha256="0" * 64)
    task.entry.write_text("mtllib coat.mtl\n# mutation\n")
    with pytest.raises(ManifestError, match="surface.obj"):
        explain_run(path, manager)


def test_explain_without_observer_and_cli(
    native: tuple[AssetManager, Task],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    from mani_skill.asset_manager.__main__ import main

    manager, task = native
    r = AssetRecorder(manager, history=True)
    with r.environment(lambda: task, "item") as session:
        session.reset(reconfigure=True)
        session.reset(reconfigure=True)
    record = tmp_path / "example.json"
    r.save_run(record)
    catalog = tmp_path / "catalog.json"
    catalog.write_text(manager.registry.dumps())
    args = [
        "--catalog",
        str(catalog),
        "--local-root",
        str(tmp_path),
        "explain-run",
        str(record),
    ]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["events"][-1]["rebuild"]["previous_build"] == 1
    assert report["events"][-1]["rebuild"]["positive_io"] is None
    assert report["events"][0]["positive_io_files"] is None
    assert report["resources"][0]["read"] == "unknown"
    assert main(args + ["--manifest-sha256", "f" * 64]) == 1
    assert "manifest SHA-256 link" in capsys.readouterr().err


@pytest.mark.slow
@pytest.mark.parametrize("backend", ["newton.mj_warp:cpu", "newton.steel:cpu"])
def test_failure_boundary_and_snapshot_recovery(
    backend: str, monkeypatch: pytest.MonkeyPatch
):
    """A failed solver has a configuration, but cannot issue a live observation."""
    pytest.importorskip("newton")
    pytest.importorskip("mujoco_warp")
    from mani_skill.envs import BaseEnv, make

    if not hasattr(BaseEnv, "get_observation_clock"):
        pytest.skip("the selected core predates the public observation clock")
    r = AssetRecorder(history=True)
    minimal = AssetRecorder()

    def factory():
        return make("PickCube-v1", num_envs=2, physics_backend=backend)

    with r.environment(factory, "panda", "table") as session:
        raw: Any = session.native
        sim = raw.scene.physics_sim
        if not hasattr(sim, "_interrupted_step"):
            pytest.skip("the selected coordinator predates interrupted-step detection")
        session.reset(seed=137)
        saved = raw.capture_episode()
        state = r.run_record()
        # The coordinator's fault-injection seam is used only in this CPU test.
        # Always execute the real solve, then interrupt the first returning tick.
        advance = sim._integrate_tick

        def interrupt():
            advance()
            raise RuntimeError("injected after the first solve")

        def fail():
            with monkeypatch.context() as scope:
                scope.setattr(sim, "_integrate_tick", interrupt)
                with pytest.raises(RuntimeError, match="injected"):
                    session.owner.step(None)

        fail()
        for recorder in (minimal, r):
            with pytest.raises(RuntimeError, match="interrupted"):
                recorder.observe_environment(raw, "panda", "table")
        assert r.run_record() == state
        with pytest.raises(ManifestError, match="no successful"):
            minimal.manifest()
        raw.restore_episode(saved)
        minimal.observe_environment(raw, "panda", "table")
        session.checkpoint()
        assert (
            r.run_record()["events"][-1]["observation_clock"]
            == state["events"][-1]["observation_clock"]
        )
        fail()
        session.reset(seed=137, reconfigure=True)
        assert session.generation == 1
        assert len(r.run_record()["events"]) == 4


def test_equal_manifest_cannot_identify_world_configuration(
    native: tuple[AssetManager, Task], tmp_path: Path
):
    """The same model on two and four worlds shares v1 bytes but no runtime pin."""
    manager, two = native
    four = Task(two.entry)
    four.num_envs = four.info["num_envs"] = 4
    records: list[dict[str, Any]] = []
    for task in (two, four):
        recorder = AssetRecorder(manager, history=True)
        with recorder.environment(lambda env=task: env, "item") as session:
            session.reset(seed=137)
        records.append(recorder.run_record())
    a, b = records
    assert a["manifest"] == b["manifest"]
    assert a["run_sha256"] != b["run_sha256"]
    path = tmp_path / "two.json"
    path.write_text(json.dumps(a))
    verify_run(path, manager, manifest_sha256=b["manifest_sha256"]).require_match()
    assert "num_envs" in str(verify_run(path, manager, runtime_config=four.info).errors)
    assert "run SHA-256" in str(
        verify_run(path, manager, run_sha256=b["run_sha256"]).errors
    )


@pytest.mark.parametrize(
    "field",
    [
        "elapsed_steps",
        "physics_steps",
        "sim_time_seconds",
        "scene_generation",
        "partial_scope",
        "partial_seed",
        "partial_rebuild",
        "missing_reset_field",
        "request_name",
        "extra_request",
        "changed_request_spelling",
        "duplicate_bind",
        "checkpoint_reads",
        "unlinked_topology",
    ],
)
def test_resealed_history_preserves_operation_invariants(
    native: tuple[AssetManager, Task], tmp_path: Path, field: str
):
    """Structural validation must survive a rewritten outer checksum."""
    manager, task = native

    class Timed(Task):
        def get_observation_clock(self):
            return {
                "scene_generation": 1,
                "elapsed_steps": [0, 0],
                "physics_steps": 0,
                "sim_time_seconds": 0.0,
            }

    r = AssetRecorder(manager, history=True)
    with r.environment(lambda: Timed(task.entry), "item") as session:
        session.bind(Owner)
        session.reset(seed=[12], env_idx=[0])
        session.checkpoint()
    data = r.run_record()
    build, bind, reset, check = data["events"]
    clock = reset["observation_clock"]
    details = reset["details"]["reset"]
    if field in clock:
        clock[field] = {
            "elapsed_steps": [0],
            "physics_steps": False,
            "sim_time_seconds": -1,
            "scene_generation": 2,
        }[field]
    elif field == "partial_scope":
        details["scope"] = "full"
    elif field == "partial_seed":
        details["seed"] = [1, 2]
    elif field == "partial_rebuild":
        details["reconfigure_requested"] = True
    elif field == "missing_reset_field":
        details.pop("worlds")
    elif field == "request_name":
        build["requests"][0]["requested"] = "different"
    elif field == "extra_request":
        bind["requests"][0]["source"] = "unsupported"
    elif field == "changed_request_spelling":
        # A valid spelling for the same asset cannot replace the original request.
        reset["requests"][0]["requested"] = "item@a"
    elif field == "duplicate_bind":
        check["operation"] = "bind"
    elif field == "checkpoint_reads":
        check["observed_reads"] = []
    elif field == "unlinked_topology":
        extra: dict[str, Any] = {"worlds": 1, "parts": []}
        data["topologies"][digest(extra)] = extra
    else:
        raise AssertionError(field)
    data.pop("run_sha256")
    data["run_sha256"] = digest(data)
    path = tmp_path / "resealed.json"
    path.write_text(json.dumps(data))
    report = verify_run(path, manager)
    assert not report.ok
    assert "run SHA-256" not in str(report.errors)
