"""Read MS4's compiled Newton visuals and poses without accessing its solver."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast
from weakref import ref

import newton
import numpy as np
import warp as wp
from numpy.typing import NDArray

from .scene import Body, Kind, Mesh, Scene, SceneFrame, Vec3, Visual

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


def _freeze(value: Any, dtype: Any = None) -> NDArray[Any]:
    """Own CPU geometry independently of the source and its writable flags."""
    array = np.array(value, dtype=dtype, copy=True, order="C")
    array.setflags(write=False)
    return array


def _mesh(source: Any) -> Mesh:
    """Retain material and geometry data once per distinct mesh, excluding device handles."""
    texture = source.texture
    if texture is not None and not isinstance(texture, str):
        texture = _freeze(texture)
    return Mesh(
        _freeze(source.vertices, np.float32),
        _freeze(source.indices, np.int32),
        None if source.normals is None else _freeze(source.normals, np.float32),
        None if source.uvs is None else _freeze(source.uvs, np.float32),
        texture,
        _freeze(source.texture_transform, np.float32),
    )


def _vector(row: NDArray[Any]) -> Vec3:
    """Read a three-component value without borrowing a mutable model buffer."""
    return float(row[0]), float(row[1]), float(row[2])


def _describe(sim: Any) -> Scene:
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
    # Static actors lack body IDs. MS4 currently exposes these rows only on
    # the backend binding. Query them once, never from the capture hot path.
    static: dict[int, str] = {}
    for name, actor in sim.actors.items():
        if actor.is_static:
            for index in actor._shape_indices.numpy().ravel():
                static[int(index)] = str(name)
    flags = model.shape_flags.numpy()
    parents = model.shape_body.numpy()
    shape_world = model.shape_world.numpy()
    kinds = model.shape_type.numpy()
    scale = model.shape_scale.numpy()
    colors = model.shape_color.numpy()
    meshes: dict[int, Mesh] = {}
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
        visuals.append(
            Visual(
                int(shape_world[i]),
                label,
                _KINDS[geo],
                _vector(scale[i]),
                _vector(colors[i]),
                int(i),
                parent,
                mesh,
            )
        )
    return Scene(worlds, bodies, tuple(visuals), int(model.shape_count))


class NewtonSource:
    """Read-only bridge to one live MS4 Newton model. Rebind on reconfiguration."""

    def __init__(self, env: BaseEnv) -> None:
        """Export topology from an initialized environment without taking ownership."""
        from mani_skill.sim.newton.sim import NewtonSim

        sim = env.scene.physics_sim
        if not isinstance(sim, NewtonSim) or not hasattr(sim, "model"):
            raise ValueError("expected an open Newton environment")
        self._sim: Any = cast(Any, sim)
        self._model = ref(self._sim.model)
        self._device = self._sim.model.device
        self._scene = _describe(self._sim)

    @property
    def scene(self) -> Scene:
        """Return the immutable render description."""
        return self._scene

    @property
    def device(self) -> wp.Device:
        """Return the pose device independently of the chosen rendering device."""
        return self._device

    def read(self) -> SceneFrame:
        """Read current transforms after reset, restore, control or a single physics step."""
        model: Any = self._model()
        if model is None or getattr(self._sim, "model", None) is not model:
            raise RuntimeError("scene closed or reconfigured, bind sensors again")
        if self._sim._inside_control_step:
            raise RuntimeError("capture requires a committed physics boundary")
        return SceneFrame(
            self.scene,
            self._sim.state.body_q,
            model.shape_transform,
            self._sim.sim_time,
        )
