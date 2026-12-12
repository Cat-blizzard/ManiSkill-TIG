"""Read MS4's compiled Newton visuals and poses without accessing its solver."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any, cast
from weakref import ref

import newton
import numpy as np
import warp as wp
from numpy.typing import NDArray

from .scene import Body, Kind, Mesh, PartOrigin, Scene, SceneFrame, Vec3, Visual

if TYPE_CHECKING:
    from mani_skill.envs.base_env import BaseEnv

_KINDS: dict[newton.GeoType, Kind] = {
    newton.GeoType.BOX: "box",
    newton.GeoType.SPHERE: "sphere",
    newton.GeoType.CYLINDER: "cylinder",
    newton.GeoType.CAPSULE: "capsule",
    newton.GeoType.PLANE: "plane",
    newton.GeoType.MESH: "mesh",
}


def _mesh(source: Any) -> Mesh:
    """Retain one validated, independent geometry copy per distinct mesh."""
    return Mesh(
        source.vertices,
        source.indices,
        source.normals,
        source.uvs,
        source.texture,
        source.texture_transform,
    )


def _vector(row: NDArray[Any]) -> Vec3:
    """Read a three-component value without borrowing a mutable model buffer."""
    return float(row[0]), float(row[1]), float(row[2])


def _part_records(sim: Any) -> dict[str, tuple[tuple[str, PartOrigin], ...]]:
    """Mirror the compiler's visible-record order within one actor or link."""
    records: dict[str, tuple[tuple[str, PartOrigin], ...]] = {}

    def add(instance: str, link: str | None, builder: Any) -> None:
        owner = instance if link is None else f"{instance}/{link}"
        if owner in records:
            raise ValueError(f"ambiguous visual owner {owner!r}")
        records[owner] = tuple(
            (
                type(record).__name__,
                PartOrigin(
                    instance,
                    link,
                    i,
                    record.name or None,
                    getattr(record, "filename", None) or None,
                ),
            )
            for i, record in enumerate(builder.visual_records)
        )

    for key, actor in sim.actors.items():
        add(key, None, actor.builder)
    for key, articulation in sim.articulations.items():
        for link in articulation.builder.link_builders:
            add(key, link.link_name, link)
    return records


def _describe(sim: Any, reserved_labels: tuple[tuple[str, int], ...]) -> Scene:
    """Extract visible geometry once. Only this adapter knows Newton's packed IDs."""
    model = sim.model
    if model.particle_count or model.tri_count:
        raise NotImplementedError(
            "a rigid scene source cannot discard deformable geometry"
        )
    worlds = int(model.world_count)
    bodies = tuple(
        Body(int(world), str(name))
        for world, name in zip(model.body_world.numpy(), model.body_label, strict=True)
    )
    # Query static owner rows once per compiled topology. Older MS4 snapshots
    # predate the read-only accessor. Keep that fallback inside this adapter.
    static: dict[int, str] = {}
    for name, actor in sim.actors.items():
        if actor.is_static:
            accessor = getattr(actor, "static_shape_indices", None)
            rows = (
                accessor()
                if accessor is not None
                else actor._shape_indices.numpy().ravel()
            )
            for index in rows:
                static[int(index)] = str(name)
    flags = model.shape_flags.numpy()
    parents = model.shape_body.numpy()
    shape_world = model.shape_world.numpy()
    kinds = model.shape_type.numpy()
    scale = model.shape_scale.numpy()
    colors = model.shape_color.numpy()
    meshes: dict[int, Mesh] = {}
    records = _part_records(sim)
    seen: Counter[tuple[int, str]] = Counter()
    visuals: list[Visual] = []
    for i in np.flatnonzero(flags & int(newton.ShapeFlags.VISIBLE)):
        geo = newton.GeoType(kinds[i])
        if geo not in _KINDS:
            raise NotImplementedError(f"unsupported visible geometry {geo.name}")
        parent = int(parents[i])
        label = bodies[parent].name if parent >= 0 else static.get(int(i))
        if not label:
            raise ValueError(f"visible shape {i} has no known owner")
        mesh = None
        if geo == newton.GeoType.MESH:
            src = model.shape_source[i]
            if id(src) not in meshes:
                meshes[id(src)] = _mesh(src)
            mesh = meshes[id(src)]
        world = int(shape_world[i])
        ordinal = seen[world, label]
        seen[world, label] += 1
        origin = None
        if label in records:
            candidates = records[label]
            expected_kind = _KINDS[geo].capitalize() + "VisualRecord"
            if ordinal >= len(candidates) or candidates[ordinal][0] != expected_kind:
                raise ValueError(
                    f"unexpected visual part for {label!r} in world {world}"
                )
            origin = candidates[ordinal][1]
        visuals.append(
            Visual(
                world,
                label,
                _KINDS[geo],
                _vector(scale[i]),
                _vector(colors[i]),
                int(i),
                parent,
                mesh,
                origin,
            )
        )
    for (world, name), count in seen.items():
        if name in records and count != len(records[name]):
            raise ValueError(f"missing visual parts for {name!r} in world {world}")
    return Scene(
        worlds,
        bodies,
        tuple(visuals),
        int(model.shape_count),
        reserved_labels=reserved_labels,
    )


class NewtonSource:
    """Read-only bridge to one live MS4 Newton model. Rebind on reconfiguration."""

    def __init__(
        self, env: BaseEnv, *, reserved_labels: tuple[tuple[str, int], ...] = ()
    ) -> None:
        """Export topology from an initialized environment without taking ownership."""
        from mani_skill.sim.newton.sim import NewtonSim

        sim = getattr(env.scene, "physics_sim", None)
        if not isinstance(sim, NewtonSim) or not hasattr(sim, "model"):
            raise ValueError("expected an open Newton environment")
        self._sim: Any = cast(Any, sim)
        self._model = ref(self._sim.model)
        self._device = self._sim.model.device
        self._scene = _describe(self._sim, reserved_labels)

    @property
    def scene(self) -> Scene:
        """Return the immutable render description."""
        return self._scene

    @property
    def device(self) -> wp.Device:
        """Return the pose device independently of the chosen rendering device."""
        return self._device

    def is_current(self, env: BaseEnv) -> bool:
        """Test simulator and model identity, including in-place scene recompiles."""
        model = self._model()
        return (
            model is not None
            and getattr(env.scene, "physics_sim", None) is self._sim
            and getattr(self._sim, "model", None) is model
        )

    def read(self) -> SceneFrame:
        """Read current transforms after reset, restore, control or a single physics step."""
        model: Any = self._model()
        if model is None or getattr(self._sim, "model", None) is not model:
            raise RuntimeError("scene closed or reconfigured, bind sensors again")
        boundary = getattr(self._sim, "check_observation_boundary", None)
        if boundary is not None:
            boundary()
        elif self._sim._inside_control_step:
            raise RuntimeError("capture requires a committed physics boundary")
        return SceneFrame(
            self.scene,
            self._sim.state.body_q,
            model.shape_transform,
            self._sim.sim_time,
        )
