"""Opt-in imports through the existing public MS4 loaders and CPU builders."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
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


def _build(asset: ResolvedAsset, graph: ResourceGraph, scene: ManiSkillScene) -> None:
    if asset.path.suffix.lower() in _VISUALS:
        builder = scene.create_actor_builder()
        builder.add_visual_from_file(filename=str(asset.path))
        builder.build_static(name="asset_visual")
        return
    parsed = parse_model(asset, scene=scene)
    if asset.path.suffix.lower() == ".urdf":
        check_description(graph, parsed.source_sha256)
    count = 0
    for group, method in (
        ("static_actor_builders", "build_static"),
        ("kinematic_actor_builders", "build_kinematic"),
        ("actor_builders", "build"),
        ("articulation_builders", "build"),
    ):
        for item in parsed.data.get(group, ()):
            getattr(item, method)(name=item.name or f"entity_{count}")
            count += 1
    if not count:
        raise ResourceError(f"{asset.spec.ref} contains no builders")


def _compile(asset: ResolvedAsset, graph: ResourceGraph, backend: str) -> str:
    from mani_skill.envs.scene import ManiSkillScene
    from mani_skill.sim.newton.sim import NewtonSim, NewtonSimConfig
    from mani_skill.sim.newton.steel import SteelSimConfig

    config = SteelSimConfig() if backend == "newton.steel" else NewtonSimConfig()
    sim = NewtonSim(num_envs=1, cfg=config, physics_device="cpu", render_device="cpu")
    try:
        _build(asset, graph, ManiSkillScene(physics_sim=sim, render_sim=sim))
        sim.compile_physical_scene()
        compiled = sim.get_runtime_config()["compiled"]
        solver = str(compiled["solver_implementation"])
        if solver != _SOLVERS[backend] or compiled["model_device"] != "cpu":
            raise RuntimeError(
                f"unexpected backend readback {solver} on {compiled['model_device']}"
            )
        return solver
    finally:
        sim.close()


def _step_agent(asset: ResolvedAsset, graph: ResourceGraph, backend: str) -> str:
    import numpy as np

    from mani_skill.envs import make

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
        env.reset(seed=123)
        env.step(None)
        config = env.get_runtime_config()
        check_description(graph, config["robot_description_sha256"] or {})
        compiled = config["simulation"]["compiled"]
        solver = str(compiled["solver_implementation"])
        if solver != _SOLVERS[backend] or compiled["model_device"] != "cpu":
            raise RuntimeError(f"unexpected agent backend {solver}")
        if not np.isfinite(cast(Any, agent.robot.qpos).numpy()).all():
            raise RuntimeError("non-finite joint positions after a control step")
        return solver
    finally:
        env.close()


def check_backend(
    manager: AssetManager, selection: Selection, backend: str, *, agent: bool = False
) -> BackendCheck:
    """Check a selected model with the requested Newton solver on CPU.

    Default probes compile the unmodified description. With agent=True the registered
    robot also loads its normal controller in Empty-v1, resets and steps once. Dependencies are
    inspected and checked for declared restrictions, never placed arbitrarily
    into the probe scene. Invalid or missing assets raise normal asset errors.
    """
    plan = manager.registry.plan(selection)
    spec = plan[-1]
    if backend not in _SOLVERS:
        return BackendCheck(
            spec.ref, backend, "unsupported", "no CPU probe for this backend"
        )
    for item in plan:
        if item.backends and backend not in item.backends:
            return BackendCheck(
                spec.ref, backend, "excluded", f"{item.ref} excludes {backend}"
            )
    suffix = Path(spec.entrypoint).suffix.lower()
    if agent and (
        spec.origin != "builtin" or spec.kind != "robot" or suffix != ".urdf"
    ):
        return BackendCheck(
            spec.ref, backend, "unsupported", "agent mode needs a built-in URDF robot"
        )
    if suffix not in _MODELS | _VISUALS:
        return BackendCheck(
            spec.ref, backend, "unsupported", f"no builder for {suffix}"
        )
    with manager.acquire(selection) as assets:
        graphs = tuple(manager.scanner.scan(a) for a in assets)
        graph = graphs[-1]
        try:
            probe = _step_agent if agent else _compile
            solver = probe(assets[-1], graph, backend)
        except ImportError as exc:
            return BackendCheck(spec.ref, backend, "unavailable", str(exc))
        except IntegrityError:
            raise
        except Exception as exc:
            return BackendCheck(
                spec.ref, backend, "failed", f"{type(exc).__name__}: {exc}"
            )
        if tuple(manager.scanner.scan(a) for a in assets) != graphs:
            raise IntegrityError(f"{spec.ref}: resources changed during compilation")
        if agent:
            return BackendCheck(
                spec.ref,
                backend,
                "stepped",
                "Empty-v1, default controller, one CPU control step",
                solver,
                graph.tree_sha256,
            )
        scope = (
            "static visual only" if suffix in _VISUALS else "description and builders"
        )
        return BackendCheck(
            spec.ref, backend, "compiled", scope, solver, graph.tree_sha256
        )
