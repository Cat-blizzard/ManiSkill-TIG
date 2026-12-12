"""Render an isolated visual model with Newton 1.8's headless Warp camera."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Self

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorCamera
from scipy.spatial.transform import Rotation  # pyright: ignore[reportMissingTypeStubs]

from . import _kernels
from .camera import Camera
from .output import CHANNELS, CameraFrame, Channel, select_names, validate_request
from .scene import Mesh, Scene, SceneFrame, Visual

# Warp's runtime array factories and launch signatures are dynamically typed.
_warp: Any = wp
_TYPES = {
    "box": newton.GeoType.BOX,
    "plane": newton.GeoType.PLANE,
    "sphere": newton.GeoType.SPHERE,
    "capsule": newton.GeoType.CAPSULE,
    "cylinder": newton.GeoType.CYLINDER,
    "mesh": newton.GeoType.MESH,
}


@dataclass(frozen=True, slots=True)
class Appearance:
    """Renderer-only sRGB textures, directional illumination and shadows."""

    textures: bool = True
    shadows: bool = False
    light_direction: tuple[float, float, float] | None = None
    light_color: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        """Reject nonfinite light settings before launching a rendering kernel."""
        for vector in (self.light_direction, self.light_color):
            if vector is not None and (
                len(vector) != 3 or not np.isfinite(vector).all()
            ):
                raise ValueError("light vectors require three finite values")
        if (
            self.light_direction is not None
            and np.linalg.norm(self.light_direction) < 1e-9
        ):
            raise ValueError("zero light direction")
        if self.light_color is not None and min(self.light_color) < 0:
            raise ValueError("light radiance must be nonnegative")


def _upload_mesh(mesh: Mesh) -> newton.Mesh:
    """Create fresh Newton geometry, never finalizing a mesh owned by the solver."""
    return newton.Mesh(
        mesh.vertices,
        mesh.indices,
        normals=mesh.normals,
        uvs=mesh.uvs,
        texture=mesh.texture,
        compute_inertia=False,
        texture_transform=(
            mesh.texture_transform
            if mesh.texture_transform is not None
            else ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        ),
    )


def _compile(scene: Scene, device: wp.Device) -> tuple[newton.Model, list[Visual]]:
    """Build only visible geometry. Every pose will be supplied in world space."""
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(
        density=0.0,
        collision_group=0,
        has_shape_collision=False,
        has_particle_collision=False,
        is_visible=True,
    )
    groups: list[list[Visual]] = [[] for _ in range(scene.worlds + 1)]
    for item in scene.visuals:
        groups[item.world].append(item)  # The last group holds world -1.
    meshes: dict[Mesh, newton.Mesh] = {}
    surfaces = {s.world: s for s in scene.surfaces}
    ordered: list[Visual] = []

    def add_shapes(destination: newton.ModelBuilder, items: list[Visual]) -> None:
        """Resolve meshes and colours once for each distinct visual template."""
        for item in items:
            mesh = None
            if item.mesh is not None:
                if item.mesh not in meshes:
                    meshes[item.mesh] = _upload_mesh(item.mesh)
                mesh = meshes[item.mesh]
            destination.add_shape(
                body=-1,
                type=_TYPES[item.kind],
                src=mesh,
                cfg=cfg,
                is_static=True,
                scale=wp.vec3(*item.scale),
                color=wp.vec3(*item.color),
            )

    def signature(items: list[Visual]) -> tuple[tuple[Any, ...], ...]:
        """Include geometry and appearance. Live transforms and IDs are gathered separately."""
        return tuple((v.kind, v.scale, v.color, v.mesh) for v in items)

    # ModelBuilder.add_shape computes mesh radii on the host. Reuse those
    # reductions when every local world has identical visible geometry.
    first = signature(groups[0])
    homogeneous = (
        not surfaces
        and first
        and all(signature(group) == first for group in groups[1:-1])
    )
    if homogeneous and scene.worlds > 1:
        template = newton.ModelBuilder()
        add_shapes(template, groups[0])
        builder.replicate(template, copy_count=scene.worlds, spacing=(0.0, 0.0, 0.0))
        add_shapes(builder, groups[-1])
        ordered = [item for group in groups for item in group]
        return builder.finalize(device=device), ordered

    for world, items in enumerate(groups):
        if world < scene.worlds:
            builder.begin_world()
            if not items and world not in surfaces:
                # Newton infers world membership from entities. Keep empty rows
                # with a shapeless visual anchor when only shared geometry is visible.
                builder.add_body(is_kinematic=True, label="__empty_view__")
            if world in surfaces:
                surface = surfaces[world]
                offset = builder.particle_count
                count = len(surface.rest)
                # Render-only vertices. No mass, integrator or contact pipeline.
                builder.add_particles(
                    pos=[wp.vec3(*row) for row in surface.rest],
                    vel=[wp.vec3(0.0)] * count,
                    mass=[0.0] * count,
                )
                triangles = surface.faces + offset
                builder.add_triangles(
                    triangles[:, 0],
                    triangles[:, 1],
                    triangles[:, 2],
                    color=surface.color,
                )
        add_shapes(builder, items)
        ordered.extend(items)
        if world < scene.worlds:
            builder.end_world()
    return builder.finalize(device=device), ordered


class _View:
    """Persistent calibration, packed scratch and output buffers for one camera."""

    def __init__(
        self,
        scene: Scene,
        camera: Camera,
        device: wp.Device,
        channels: Sequence[Channel],
    ) -> None:
        """Allocate channels selectively. Every exposed pixel uses axial depth gating."""
        self.camera = camera
        self.device = device
        cal = camera.intrinsics
        self.dims = (scene.worlds, cal.height, cal.width)
        self.mounts = _warp.array(
            scene.mounts(camera.mount), dtype=wp.int32, device=device
        )
        self.local = wp.transform(
            wp.vec3(*camera.pose[:3, 3]),
            wp.quat(*Rotation.from_matrix(camera.pose[:3, :3]).as_quat()),
        )
        self.poses = _warp.empty(scene.worlds, dtype=wp.transformf, device=device)
        self.matrices = _warp.empty(
            (scene.worlds, 4, 4), dtype=wp.float32, device=device
        )
        axial = cal.rays() * (1.0, -1.0, -1.0)
        norms = np.linalg.norm(axial, axis=-1, keepdims=True)
        self.max_distance = float(cal.far * norms.max() * 1.001)
        bundle = np.zeros((cal.height, cal.width, 1, 2, 3), np.float32)
        bundle[:, :, 0, 1] = axial / norms
        self.rays = _warp.array(bundle, dtype=wp.vec3f, device=device)
        self.color = (
            _warp.empty(self.dims, dtype=wp.uint32, device=device)
            if "rgb" in channels
            else None
        )
        self.z = _warp.empty(self.dims, dtype=wp.float32, device=device)
        self.ids = (
            _warp.empty(self.dims, dtype=wp.uint32, device=device)
            if "segmentation" in channels
            else None
        )
        self.flags = sum(1 << CHANNELS.index(c) for c in channels)
        self.buffers: dict[Channel, Any] = {}
        for key in channels:
            width = 3 if key in ("rgb", "pointcloud") else 1
            dtype = {"rgb": wp.uint8, "segmentation": wp.int32}.get(key, wp.float32)
            self.buffers[key] = _warp.empty(
                (*self.dims, width), dtype=dtype, device=device
            )

    def render(
        self,
        sensor: SensorCamera,
        state: newton.State,
        bodies: Any,
        labels: Any,
        surface_labels: Any,
        time: float,
        copy: bool,
    ) -> CameraFrame:
        """Launch one view per world and optionally detach results on the same device."""
        _warp.launch(
            _kernels.place_cameras,
            dim=self.dims[0],
            device=self.device,
            inputs=[bodies, self.mounts, self.local, self.poses, self.matrices],
        )
        sensor.update(
            state,
            self.poses,
            self.rays,
            color_image=self.color,
            forward_depth_image=self.z,
            shape_index_image=self.ids,
            sync_deformables=False,
        )
        cal = self.camera.intrinsics
        _warp.launch(
            _kernels.unpack,
            dim=self.dims,
            device=self.device,
            inputs=[
                self.color,
                self.z,
                self.ids,
                labels,
                surface_labels,
                self.rays,
                self.poses,
                cal.near,
                cal.far,
                self.flags,
                *(self.buffers.get(c) for c in CHANNELS),
            ],
        )
        return self.output(time, copy)

    def output(self, time: float, copy: bool) -> CameraFrame:
        """Attach the live clock outside graph capture and optionally own the arrays."""
        matrices = _warp.clone(self.matrices) if copy else self.matrices
        data: dict[Channel, Any] = {
            k: _warp.clone(v) if copy else v for k, v in self.buffers.items()
        }
        return CameraFrame(self.camera, time, matrices, data)


class NewtonRenderer:
    """Offscreen camera renderer with a private model, BVH and device buffers.

    Bind once to the topology of a source. Capture after each completed step,
    reset or restore. Use the same Warp stream as physics. For cross-device
    transfers this class synchronizes the source and destination explicitly.
    """

    def __init__(
        self,
        scene: Scene,
        cameras: Sequence[Camera],
        *,
        device: str | wp.Device = "cpu",
        channels: Sequence[Channel] = CHANNELS,
        appearance: Appearance | None = None,
        use_cuda_graph: bool = False,
    ) -> None:
        """Allocate visual resources on the requested render device, without a viewer."""
        validate_request(cameras, channels)
        if appearance is None:
            appearance = Appearance()
        if not scene.visuals and not scene.surfaces:
            raise ValueError("the scene has no visible geometry")
        self.device = wp.get_device(device)
        if use_cuda_graph and (not self.device.is_cuda or scene.surfaces):
            raise ValueError("visual graph replay requires a rigid CUDA scene")
        self.scene = scene
        self.use_cuda_graph = use_cuda_graph
        self._graph: Any = None
        self._graph_inputs: tuple[Any, Any] | None = None
        self._staging: dict[str, Any] = {}
        with wp.ScopedDevice(self.device):
            self._views = {
                c.name: _View(scene, c, self.device, channels) for c in cameras
            }
            model, ordered = _compile(scene, self.device)
            self._model: newton.Model | None = model
            self._state: newton.State | None = model.state()
            self._parents = _warp.array(
                [v.parent for v in ordered], dtype=wp.int32, device=self.device
            )
            self._indices = _warp.array(
                [v.pose_index for v in ordered], dtype=wp.int32, device=self.device
            )
            ids = scene.labels
            self._labels = _warp.array(
                [ids[v.name] for v in ordered], dtype=wp.int32, device=self.device
            )
            surface_ids = np.zeros(scene.worlds, np.int32)
            for surface in scene.surfaces:
                surface_ids[surface.world] = ids[surface.name]
            self._surface_labels = _warp.array(
                surface_ids, dtype=wp.int32, device=self.device
            )
            textures = appearance.textures and "rgb" in channels
            config = SensorCamera.RenderConfig(
                enable_textures=textures,
                enable_shadows=appearance.shadows,
                enable_particles=False,
                enable_fast_math=False,
                max_distance=max(v.max_distance for v in self._views.values()),
            )
            self._sensor: SensorCamera | None = SensorCamera(
                model, default_render_config=config, load_textures=textures
            )
            if "rgb" in channels:
                direction = appearance.light_direction
                self._sensor.create_default_light(
                    enable_shadows=appearance.shadows,
                    direction=None if direction is None else wp.vec3f(*direction),
                    color=appearance.light_color,
                )

    def _poses(self, key: str, source: Any) -> Any:
        """Reuse a pose buffer across captures, including split CPU/CUDA placements."""
        if source.device == self.device:
            return source
        if key not in self._staging:
            self._staging[key] = _warp.empty_like(source, device=self.device)
        target = self._staging[key]
        _warp.copy(target, source)
        return target

    def capture(
        self,
        frame: SceneFrame,
        *,
        copy: bool = True,
        names: Sequence[str] | None = None,
    ) -> dict[str, CameraFrame]:
        """Sample all selected views after refitting the visual scene exactly once.

        With copy=False, consumers must finish with the borrowed buffers before
        the next capture into those cameras. The default makes device-local copies.
        """
        if self._model is None or self._sensor is None or self._state is None:
            raise RuntimeError("renderer is closed")
        if frame.scene is not self.scene:
            raise ValueError("frame belongs to a different scene, rebind the renderer")
        selected = select_names(self._views, names)
        if self.use_cuda_graph and selected == tuple(self._views):
            return self._replay(frame, copy)
        return self._render(frame, selected, copy)

    def _replay(self, frame: SceneFrame, copy: bool) -> dict[str, CameraFrame]:
        """Capture once for stable pose storage. Rebind when the source replaces a buffer."""
        bodies: Any = frame.body_poses
        shapes: Any = frame.shape_poses
        if bodies.device != self.device:
            raise ValueError("visual graph replay requires poses on the render device")
        if self._graph_inputs is None or (
            bodies.ptr != self._graph_inputs[0].ptr
            or shapes.ptr != self._graph_inputs[1].ptr
        ):
            names = tuple(self._views)
            # Warm all Warp specializations and allocate any lazy internal scratch.
            self._render(frame, names, False)
            with wp.ScopedCapture(device=self.device) as capture:
                self._render(frame, names, False)
            self._graph = capture.graph
            self._graph_inputs = (bodies, shapes)
        wp.capture_launch(self._graph)
        return {
            name: view.output(frame.time, copy) for name, view in self._views.items()
        }

    def _render(
        self, frame: SceneFrame, selected: tuple[str, ...], copy: bool
    ) -> dict[str, CameraFrame]:
        """Issue the eager kernels, optionally inside a Warp capture scope."""
        assert (
            self._model is not None
            and self._state is not None
            and self._sensor is not None
        )
        source: Any = frame.body_poses
        if source.device != self.device and source.device.is_cuda:
            wp.synchronize_device(source.device)
        bodies = self._poses("bodies", frame.body_poses)
        shapes = self._poses("shapes", frame.shape_poses)
        if frame.vertices is not None:
            state: Any = self._state
            _warp.copy(state.particle_q, frame.vertices)
        if source.device != self.device and self.device.is_cuda:
            wp.synchronize_device(self.device)
        if self.scene.visuals:
            _warp.launch(
                _kernels.place_visuals,
                dim=len(self.scene.visuals),
                device=self.device,
                inputs=[
                    bodies,
                    shapes,
                    self._parents,
                    self._indices,
                    self._model.shape_transform,
                ],
            )
            self._model.bvh_refit_shapes(self._state)
        if frame.vertices is not None:
            self._model.bvh_refit_particles(self._state)
            self._sensor.sync_deformable_meshes(self._state)
        return {
            name: self._views[name].render(
                self._sensor,
                self._state,
                bodies,
                self._labels,
                self._surface_labels,
                frame.time,
                copy,
            )
            for name in selected
        }

    def close(self) -> None:
        """Release owned resources. Previously detached image arrays stay usable."""
        self._graph = None
        self._graph_inputs = None
        self._sensor = self._state = self._model = None
        self._labels = self._surface_labels = self._indices = self._parents = None
        self._views.clear()
        self._staging.clear()

    def __enter__(self) -> Self:
        """Enter the rendering scope."""
        if self._model is None:
            raise RuntimeError("renderer is closed")
        return self

    def __exit__(self, *exc: object) -> None:
        """Release visual resources on normal or exceptional exit."""
        self.close()
