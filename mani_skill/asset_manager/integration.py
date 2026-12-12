"""Opt-in imports through the existing public MS4 loaders and CPU builders."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from ._formats import USD_LAYERS
from .errors import IntegrityError, ResourceError
from .manager import AssetManager, ResolvedAsset
from .model import AssetRef
from .registry import Selection
from .resources import ResourceGraph

if TYPE_CHECKING:
    from mani_skill.envs.scene import ManiSkillScene

_MODELS = {".urdf", ".xml", ".mjcf", ".usdz", *USD_LAYERS}
_VISUALS = {".obj", ".ply", ".stl", ".glb", ".gltf"}
_SOLVERS = {"newton.mj_warp": "SolverMuJoCo", "newton.steel": "SolverSteel"}


@dataclass(frozen=True)
class ParsedModel:
    """The loader's unmodified builder mapping and any parser-owned source hashes."""

    asset: AssetRef
    data: Mapping[str, Any]
    source_sha256: dict[str, str]


def parse_model(
    asset: ResolvedAsset, *, scene: ManiSkillScene | None = None
) -> ParsedModel:
    """Parse one resolved model. Mesh reads may be deferred until builder.build()."""
    spec = asset.spec
    path = str(asset.path)
    suffix = asset.path.suffix.lower()
    if suffix == ".urdf":
        from mani_skill.sim.core.loaders.urdf import URDFLoader

        urdf = URDFLoader(scene=scene)
        result = urdf.parse(
            path,
            srdf_file=str(asset.root / spec.srdf) if spec.srdf else None,
            package_dir=str(asset.root / spec.package_dir)
            if spec.package_dir
            else None,
        )
        return ParsedModel(spec.ref, result, urdf.source_sha256.copy())
    if suffix in {".xml", ".mjcf"}:
        from mani_skill.sim.core.loaders.mjcf import MJCFLoader

        return ParsedModel(spec.ref, MJCFLoader(scene=scene).parse(path), {})
    if suffix in USD_LAYERS or suffix == ".usdz":
        from mani_skill.sim.core.loaders.usd import USDLoader

        return ParsedModel(spec.ref, USDLoader(scene=scene).parse(path), {})
    raise ResourceError(f"no MS4 description loader for {spec.entrypoint}")


def check_description(graph: ResourceGraph, hashes: Mapping[str, str]) -> None:
    """Compare the hashes observed by URDFLoader or BaseAgent with this graph."""
    by_name = {f.path: f.sha256 for f in graph.files}
    expected = {"urdf": by_name[graph.entrypoint]}
    for link in graph.references:
        if link.parent == graph.entrypoint and link.role == "srdf":
            expected["srdf"] = by_name[link.child]
    if expected != hashes:
        raise IntegrityError(
            f"{graph.asset}: parser read different XML bytes, expected {expected}, got {hashes}"
        )


@dataclass
class BackendEvidence:
    """Detached diagnostics. No parser digest or parameter origin is inferred."""

    stage: str = "admission"
    inspected_tree_sha256: str | None = None
    entrypoint: str | None = None
    entrypoint_sha256: str | None = None
    source_sha256: dict[str, str] | None = None
    parsed_collisions: tuple[dict[str, Any], ...] | None = None
    scene_compile: Literal["not_called", "raised", "returned", "unknown"] = "not_called"
    reported_solver: str | None = None
    model_device: str | None = None


@dataclass(frozen=True)
class BackendCheck:
    """Evidence from a single CPU scene compilation, without changing task defaults."""

    asset: AssetRef
    backend: str
    status: Literal[
        "compiled", "stepped", "excluded", "unsupported", "unavailable", "failed"
    ]
    detail: str
    solver: str | None = None
    tree_sha256: str | None = None
    evidence: BackendEvidence | None = field(default=None, hash=False)


_GROUPS = (
    ("static_actor_builders", "build_static"),
    ("kinematic_actor_builders", "build_kinematic"),
    ("actor_builders", "build"),
    ("articulation_builders", "build"),
)


def _parameters(params: Mapping[str, object] | None) -> dict[str, Any] | None:
    """Preserve zero and empty maps. Never stringify unknown values as facts."""
    if not isinstance(params, Mapping):
        return None

    def number(value: object) -> bool:
        return type(value) is int or type(value) is float and math.isfinite(value)

    result: dict[str, Any] = {}
    for key, value in params.items():
        if number(value):
            result[key] = value
        elif isinstance(value, (tuple, list)):
            items = cast(Sequence[object], value)
            result[key] = list(items) if all(map(number, items)) else None
        else:
            result[key] = None
    return result


def _collisions(parsed: ParsedModel) -> tuple[dict[str, Any], ...] | None:
    """Capture the actual parser output before even the first builder can fail."""
    rows: list[dict[str, Any]] = []
    for group, _ in _GROUPS:
        for builder, entity in enumerate(parsed.data.get(group, ())):
            links = getattr(entity, "link_builders", None)
            for index, link in enumerate((entity,) if links is None else links):
                records = getattr(link, "collision_records", None)
                if records is None:
                    return None  # Incomplete view, not evidence of an empty set.
                for part, record in enumerate(records):
                    rows.append(
                        {
                            "group": group,
                            "builder": builder,
                            "link": None if links is None else index,
                            "part": part,
                            "name": getattr(record, "name", None),
                            "engine_params": _parameters(
                                getattr(record, "engine_params", None)
                            ),
                            # No public loader maps a record to a specific USD opinion
                            # or distinguishes authored MJCF values from defaults.
                            "parameter_origin": "unknown",
                        }
                    )
    return tuple(rows)


def _build(
    asset: ResolvedAsset,
    graph: ResourceGraph,
    scene: ManiSkillScene,
    trace: BackendEvidence | None,
) -> None:
    if asset.path.suffix.lower() in _VISUALS:
        if trace is not None:
            trace.stage = "build"
        builder = scene.create_actor_builder()
        builder.add_visual_from_file(filename=str(asset.path))
        builder.build_static(name="asset_visual")
        return
    if trace is not None:
        trace.stage = "parse"
    parsed = parse_model(asset, scene=scene)
    if asset.path.suffix.lower() == ".urdf":
        check_description(graph, parsed.source_sha256)
        if trace is not None:
            trace.source_sha256 = parsed.source_sha256.copy()
    if trace is not None:
        trace.parsed_collisions = _collisions(parsed)
        trace.stage = "build"
    count = 0
    for group, method in _GROUPS:
        for item in parsed.data.get(group, ()):
            getattr(item, method)(name=item.name or f"entity_{count}")
            count += 1
    if not count:
        raise ResourceError(f"{asset.spec.ref} contains no builders")


def _readback(
    compiled: Mapping[str, Any], backend: str, trace: BackendEvidence | None
) -> str:
    solver, device = compiled.get("solver_implementation"), compiled.get("model_device")
    if trace is not None:
        trace.reported_solver = solver if isinstance(solver, str) else None
        trace.model_device = device if isinstance(device, str) else None
    if solver != _SOLVERS[backend] or device != "cpu":
        raise RuntimeError(f"unexpected backend readback {solver} on {device}")
    return str(solver)


def _close(owner: Any, trace: BackendEvidence | None) -> None:
    try:
        owner.close()
    except Exception:
        if trace is not None:
            trace.stage = "close"
        raise


def _compile(
    asset: ResolvedAsset,
    graph: ResourceGraph,
    backend: str,
    trace: BackendEvidence | None,
) -> str:
    from mani_skill.envs.scene import ManiSkillScene
    from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig
    from mani_skill.sim.newton.steel import SteelSimConfig

    config = SteelSimConfig() if backend == "newton.steel" else NewtonSimConfig()
    sim = NewtonSim(num_envs=1, cfg=config, physics_device="cpu", render_device="cpu")
    try:
        _build(asset, graph, ManiSkillScene(physics_sim=sim, render_sim=sim), trace)
        if trace is not None:
            trace.stage = "compile"
        try:
            sim.compile_physical_scene()
        except Exception:
            if trace is not None:
                trace.scene_compile = "raised"
            raise
        if trace is not None:
            trace.scene_compile = "returned"
            trace.stage = "readback"
        return _readback(sim.get_runtime_config()["compiled"], backend, trace)
    finally:
        _close(sim, trace)


def _step_agent(
    asset: ResolvedAsset,
    graph: ResourceGraph,
    backend: str,
    trace: BackendEvidence | None,
) -> str:
    import numpy as np

    from mani_skill.envs import make

    if trace is not None:
        # The factory owns its parse and compile calls. Don't reparse a substitute.
        trace.stage = "create"
        trace.scene_compile = "unknown"
    env = make(
        "Empty-v1",
        robot_uids=asset.spec.id,
        physics_backend=f"{backend}:cpu",
        obs_mode="none",
    )
    try:
        agent = env.agent
        if (
            agent is None
            or not agent.urdf_path
            or not asset.path.samefile(agent.urdf_path)
        ):
            raise IntegrityError(
                f"{asset.spec.ref}: registered agent loaded another file"
            )
        if trace is not None:
            trace.stage = "reset"
        env.reset(seed=123)
        if trace is not None:
            trace.stage = "step"
        env.step(None)
        if trace is not None:
            trace.stage = "readback"
        config = env.get_runtime_config()
        hashes: dict[str, str] = config["robot_description_sha256"] or {}
        check_description(graph, hashes)
        if trace is not None:
            trace.source_sha256 = dict(hashes)
        solver = _readback(config["simulation"]["compiled"], backend, trace)
        if not np.isfinite(cast(Any, agent.robot.qpos).numpy()).all():
            raise RuntimeError("non-finite joint positions after a control step")
        return solver
    finally:
        _close(env, trace)


def check_backend(
    manager: AssetManager,
    selection: Selection,
    backend: str,
    *,
    agent: bool = False,
    evidence: bool = False,
) -> BackendCheck:
    """Check a selected model with the requested Newton solver on CPU.

    Default probes compile the unmodified description. With agent=True the registered
    robot also loads its normal controller in Empty-v1, resets and steps once. Dependencies
    are inspected and checked for declared restrictions, never placed arbitrarily into
    the probe scene. Invalid or missing assets raise normal asset errors.

    With evidence=True retain inspected hashes, observed parser values and the actual
    compile boundary even on rejection. A scan alone never certifies parser reads.
    """
    plan = manager.registry.plan(selection)
    spec = plan[-1]
    trace = BackendEvidence() if evidence else None
    if backend not in _SOLVERS:
        return BackendCheck(
            spec.ref,
            backend,
            "unsupported",
            "no CPU probe for this backend",
            evidence=trace,
        )
    for item in plan:
        if item.backends and backend not in item.backends:
            return BackendCheck(
                spec.ref,
                backend,
                "excluded",
                f"{item.ref} excludes {backend}",
                evidence=trace,
            )
    suffix = Path(spec.entrypoint).suffix.lower()
    if agent and (
        spec.origin != "builtin" or spec.kind != "robot" or suffix != ".urdf"
    ):
        return BackendCheck(
            spec.ref,
            backend,
            "unsupported",
            "agent mode needs a built-in URDF robot",
            evidence=trace,
        )
    if suffix not in _MODELS | _VISUALS:
        return BackendCheck(
            spec.ref, backend, "unsupported", f"no builder for {suffix}", evidence=trace
        )
    with manager.acquire(selection) as assets:
        graphs = tuple(manager.scanner.scan(a) for a in assets)
        graph = graphs[-1]
        if trace is not None:
            trace.stage = "setup"
            trace.inspected_tree_sha256 = graph.tree_sha256
            trace.entrypoint = graph.entrypoint
            trace.entrypoint_sha256 = next(
                f.sha256 for f in graph.files if f.path == graph.entrypoint
            )
        try:
            probe = _step_agent if agent else _compile
            solver = probe(assets[-1], graph, backend, trace)
        except ImportError as exc:
            result = BackendCheck(
                spec.ref, backend, "unavailable", str(exc), evidence=trace
            )
        except IntegrityError:
            raise
        except Exception as exc:
            result = BackendCheck(
                spec.ref,
                backend,
                "failed",
                f"{type(exc).__name__}: {exc}",
                evidence=trace,
            )
        else:
            if trace is not None:
                trace.stage = "complete"
            scope = (
                "static visual only"
                if suffix in _VISUALS
                else "description and builders"
            )
            result = BackendCheck(
                spec.ref,
                backend,
                "stepped" if agent else "compiled",
                "Empty-v1, default controller, one CPU control step"
                if agent
                else scope,
                solver,
                graph.tree_sha256,
                trace,
            )
        if trace is not None or result.solver is not None:
            if tuple(manager.scanner.scan(a) for a in assets) != graphs:
                raise IntegrityError(
                    f"{spec.ref}: resources changed during compilation"
                )
        return result
