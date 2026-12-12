"""Draw calibrated pinhole batches on a dedicated, software-only Linux OSMesa context."""

from __future__ import annotations

import ctypes
import importlib
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from .camera import Camera, Matrix, change_optical_frame
from .output import CHANNELS, CameraFrame, Channel, select_names, validate_request
from .scene import Appearance, Scene, SceneFrame, Visual, host_poses

# Each context owns one FBO and private geometry buffers. Varying reciprocal
# clip w provides forward metres independently of nonlinear window depth.
_VERTEX = """#version 330 core
layout(location=0) in vec3 p;
layout(location=1) in vec3 n;
layout(location=2) in vec2 uv;
uniform mat4 model;
uniform mat4 worldToEye;
uniform mat4 projection;
uniform float clipEpsilon;
out vec3 position;
out vec3 normal;
out vec2 texel;
void main() {
    vec4 world = model * vec4(p, 1.0);
    position = world.xyz;
    normal = transpose(inverse(mat3(model))) * n;
    texel = vec2(uv.x, 1.0 - uv.y);
    gl_Position = projection * worldToEye * world;
    // Let geometry closer than the sensor minimum occlude distant objects.
    // The near test is applied to the first hit in the fragment shader.
    gl_Position.z = gl_Position.w - 2.0 * clipEpsilon;
}
"""
_FRAGMENT = """#version 330 core
in vec3 position;
in vec3 normal;
in vec2 texel;
uniform vec2 rangeZ;
uniform vec3 albedo;
uniform vec3 incoming;
uniform vec3 radiance;
uniform int instanceId;
uniform bool textured;
uniform sampler2D diffuse;
layout(location=0) out vec4 color;
layout(location=1) out float depth;
layout(location=2) out int label;
void main() {
    float z = 1.0 / gl_FragCoord.w;
    if (z > rangeZ.y) discard;
    gl_FragDepth = 0.5 * z / rangeZ.y;
    vec3 face = cross(dFdx(position), dFdy(position));
    vec3 N = dot(normal,normal) > 1e-12 ? normalize(normal) : normalize(face);
    if (dot(N,face) < 0.0) N = -N;
    vec3 srgb = textured ? texture(diffuse, texel).rgb * albedo : albedo;
    vec3 light = vec3(0.30) + radiance * max(0.0, dot(N,-incoming));
    color = vec4(srgb * pow(light, vec3(1.0 / 2.2)), 1.0);
    depth = z;
    label = instanceId;
    if (z < rangeZ.x) {
        color = vec4(0.0);
        depth = 0.0;
        label = 0;
    }
}
"""


@dataclass(frozen=True, slots=True)
class _Draw:
    """An indexed primitive and the optional texture belonging to its context."""

    vao: int
    count: int
    texture: int


def _triangles(item: Visual) -> tuple[NDArray[np.float32], NDArray[np.uint32]]:
    """Interleave position, normal and UV. Primitive dimensions are applied at draw time."""
    mesh = item.mesh
    if mesh is not None:
        vertices = np.zeros((len(mesh.vertices), 8), np.float32)
        vertices[:, :3] = mesh.vertices
        if mesh.normals is not None:
            vertices[:, 3:6] = mesh.normals
        if mesh.uvs is not None:
            vertices[:, 6:] = mesh.uvs
            if mesh.texture_transform is not None:
                t = mesh.texture_transform
                vertices[:, 6:] = mesh.uvs @ t[:, :2].T + t[:, 2]
        return vertices, mesh.indices.astype(np.uint32)
    if item.kind == "box":
        # Six counterclockwise quads on a unit half-extent box. Flat normals
        # come from the derivatives of the interpolated world coordinates.
        vertices = np.zeros((8, 8), np.float32)
        vertices[:, :3] = [(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]
        quads = np.array(
            [
                (0, 2, 3, 1),
                (4, 5, 7, 6),
                (0, 1, 5, 4),
                (2, 6, 7, 3),
                (0, 4, 6, 2),
                (1, 3, 7, 5),
            ],
            np.uint32,
        )
        return vertices, quads[:, [0, 1, 2, 0, 2, 3]].flatten()
    if item.kind == "plane":
        vertices = np.zeros((4, 8), np.float32)
        vertices[:, :2] = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        return vertices, np.array([0, 1, 2, 0, 2, 3], np.uint32)
    raise NotImplementedError(f"OSMesa cannot rasterize {item.kind!r}")


class OSMesaRenderer:
    """Independent CPU rasterizer for registered meshes, boxes and planes.

    Set PYOPENGL_PLATFORM=osmesa before importing PyOpenGL. This backend
    requires Mesa with GLSL 3.30 and takes the current context on the calling
    thread. Use it from one dedicated thread. Images are always owned NumPy
    arrays. There is no graphics display, solver, CUDA context or GUI.
    """

    device = "cpu"

    def __init__(
        self,
        scene: Scene,
        cameras: Sequence[Camera],
        *,
        channels: Sequence[Channel] = CHANNELS,
        appearance: Appearance | None = None,
    ) -> None:
        """Compile immutable resources once, allocating an offscreen context on demand."""
        validate_request(cameras, channels)
        self.scene = scene
        self._channels = tuple(channels)
        self._cameras = {camera.name: camera for camera in cameras}
        self._mounts = {c.name: scene.mounts(c.mount) for c in cameras}
        self._appearance = appearance or Appearance()
        if not scene.visuals or scene.surfaces or self._appearance.shadows:
            raise NotImplementedError("OSMesa requires rigid visuals without shadows")
        if any(c.intrinsics.lens is not None for c in cameras):
            raise NotImplementedError("OSMesa accepts linear pinhole lenses only")
        for item in scene.visuals:
            if item.kind not in ("box", "plane", "mesh"):
                raise NotImplementedError(f"OSMesa cannot rasterize {item.kind!r}")
        if os.environ.get("PYOPENGL_PLATFORM") != "osmesa":
            raise RuntimeError("set PYOPENGL_PLATFORM=osmesa before starting Python")
        try:
            self._gl: Any = importlib.import_module("OpenGL.GL")
            self._mesa: Any = importlib.import_module("OpenGL.osmesa")
        except (ImportError, AttributeError, OSError) as exc:
            raise ImportError("OSMesa needs PyOpenGL and a system libOSMesa") from exc

        self._thread = threading.get_ident()
        self._scratch = np.empty((1, 1, 4), np.uint8)
        self._context: Any = self._mesa.OSMesaCreateContextExt(
            self._mesa.OSMESA_RGBA, 0, 0, 0, None
        )
        if not self._context:
            raise RuntimeError("could not create an OSMesa context")
        try:
            self._current()
            self._prepare(cameras)
        except Exception:
            self.close()
            raise

    def _current(self) -> None:
        """Bind this renderer after another camera or recording context was used."""
        if self._context is None:
            raise RuntimeError("renderer is closed")
        if threading.get_ident() != self._thread:
            raise RuntimeError("use the OSMesa renderer on its creating thread")
        if not self._mesa.OSMesaMakeCurrent(
            self._context, self._scratch, self._gl.GL_UNSIGNED_BYTE, 1, 1
        ):
            raise RuntimeError("could not bind OSMesa")

    def _prepare(self, cameras: Sequence[Camera]) -> None:
        """Allocate typed render targets and reuse one mesh across identical instances."""
        gl = self._gl
        self.driver: str = gl.glGetString(gl.GL_RENDERER).decode("utf-8")
        shaders: Any = importlib.import_module("OpenGL.GL.shaders")
        program = shaders.compileProgram(
            shaders.compileShader(_VERTEX, gl.GL_VERTEX_SHADER),
            shaders.compileShader(_FRAGMENT, gl.GL_FRAGMENT_SHADER),
        )
        gl.glUseProgram(program)
        self._uniform: dict[str, int] = {
            key: gl.glGetUniformLocation(program, key)
            for key in (
                "model",
                "worldToEye",
                "projection",
                "clipEpsilon",
                "rangeZ",
                "albedo",
                "incoming",
                "radiance",
                "instanceId",
                "textured",
                "diffuse",
            )
        }
        app = self._appearance
        incoming = app.light_direction or (-1.0, 1.0, -1.0)
        gl.glUniform3fv(
            self._uniform["incoming"],
            1,
            np.asarray(incoming, np.float32) / np.linalg.norm(incoming),
        )
        gl.glUniform3f(self._uniform["radiance"], *(app.light_color or (1, 1, 1)))
        gl.glUniform1i(self._uniform["diffuse"], 0)
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_DITHER)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, gl.glGenFramebuffers(1))
        targets = (
            (gl.GL_COLOR_ATTACHMENT0, gl.GL_RGBA8),
            (gl.GL_COLOR_ATTACHMENT1, gl.GL_R32F),
            (gl.GL_COLOR_ATTACHMENT2, gl.GL_R32I),
            (gl.GL_DEPTH_ATTACHMENT, gl.GL_DEPTH_COMPONENT32F),
        )
        width = max(cam.intrinsics.width for cam in cameras)
        height = max(cam.intrinsics.height for cam in cameras)
        for attachment, storage in targets:
            handle = gl.glGenRenderbuffers(1)
            gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, handle)
            gl.glRenderbufferStorage(gl.GL_RENDERBUFFER, storage, width, height)
            gl.glFramebufferRenderbuffer(
                gl.GL_FRAMEBUFFER, attachment, gl.GL_RENDERBUFFER, handle
            )
        gl.glDrawBuffers(3, [key for key, _ in targets[:3]])
        if gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("OSMesa could not allocate a typed framebuffer")

        cache: dict[object, _Draw] = {}
        self._draws: list[tuple[Visual, _Draw]] = []
        self._labels = self.scene.labels
        for item in self._appearance.apply(self.scene).visuals:
            key = item.mesh or item.kind
            if key not in cache:
                cache[key] = self._upload(item)
            self._draws.append((item, cache[key]))

    def _upload(self, item: Visual) -> _Draw:
        """Upload indexed triangles and optional sRGB texels without solver handles."""
        gl = self._gl
        vertices, indices = _triangles(item)
        vao = gl.glGenVertexArrays(1)
        gl.glBindVertexArray(vao)
        # VBO offsets are integers, never client-memory pointers. PyOpenGL's
        # high-level wrapper keeps them alive under fresh OSMesa pointer keys
        # that do not compare equal at cleanup, leaking every attribute on rebind.
        attrib_pointer = importlib.import_module(
            "OpenGL.raw.GL.VERSION.GL_2_0"
        ).glVertexAttribPointer
        for target, data in (
            (gl.GL_ARRAY_BUFFER, vertices),
            (gl.GL_ELEMENT_ARRAY_BUFFER, indices),
        ):
            gl.glBindBuffer(target, gl.glGenBuffers(1))
            gl.glBufferData(target, data.nbytes, data, gl.GL_STATIC_DRAW)
        for index, size, offset in ((0, 3, 0), (1, 3, 12), (2, 2, 24)):
            gl.glEnableVertexAttribArray(index)
            attrib_pointer(
                index, size, gl.GL_FLOAT, gl.GL_FALSE, 32, ctypes.c_void_p(offset)
            )
        texture = 0
        mesh = item.mesh
        if (
            "rgb" in self._channels
            and self._appearance.textures
            and mesh is not None
            and mesh.texture is not None
            and mesh.uvs is not None
        ):
            texels = mesh.texture
            if (
                isinstance(texels, str)
                or texels.dtype != np.uint8
                or texels.ndim != 3
                or texels.shape[-1] not in (3, 4)
            ):
                raise NotImplementedError(
                    "OSMesa requires decoded RGB or RGBA uint8 textures"
                )
            texture = gl.glGenTextures(1)
            gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
            fmt = gl.GL_RGBA if texels.shape[-1] == 4 else gl.GL_RGB
            gl.glTexImage2D(
                gl.GL_TEXTURE_2D,
                0,
                gl.GL_RGB8,
                texels.shape[1],
                texels.shape[0],
                0,
                fmt,
                gl.GL_UNSIGNED_BYTE,
                texels,
            )
        return _Draw(vao, len(indices), texture)

    def _matrix(self, key: str, matrix: Matrix) -> None:
        """Upload a column-vector transform from row-major host storage."""
        self._gl.glUniformMatrix4fv(
            self._uniform[key],
            1,
            self._gl.GL_FALSE,
            np.ascontiguousarray(matrix.T, np.float32),
        )

    def _draw_world(
        self, world: int, pose: Matrix, distance: float, bodies: Matrix, shapes: Matrix
    ) -> None:
        """Draw only shared and selected-world records into a freshly cleared FBO."""
        gl = self._gl
        zeros = np.zeros(4, np.float32)
        gl.glClearBufferfv(gl.GL_COLOR, 0, zeros)
        gl.glClearBufferfv(gl.GL_COLOR, 1, zeros)
        gl.glClearBufferiv(gl.GL_COLOR, 2, np.zeros(4, np.int32))
        gl.glClear(gl.GL_DEPTH_BUFFER_BIT)
        self._matrix("worldToEye", np.linalg.inv(change_optical_frame(pose)))
        for item, draw in self._draws:
            if item.world not in (-1, world):
                continue
            model = shapes[item.pose_index].copy()
            if item.parent >= 0:
                model = bodies[item.parent] @ model
            if item.kind == "plane":
                # Cover the finite camera frustum even for an infinite plane
                # whose model origin is far from this camera's position.
                gl.glEnable(gl.GL_CULL_FACE)
                local_eye = (pose[:3, 3] - model[:3, 3]) @ model[:3, :3]
                for axis in (0, 1):
                    if item.scale[axis] == 0:
                        model[:3, 3] += model[:3, axis] * local_eye[axis]
                        model[:3, axis] *= distance
                    else:
                        model[:3, axis] *= item.scale[axis] / 2
            else:
                gl.glDisable(gl.GL_CULL_FACE)
                model[:3, :3] *= item.scale
            self._matrix("model", model)
            gl.glUniform3f(self._uniform["albedo"], *item.color)
            gl.glUniform1i(self._uniform["instanceId"], self._labels[item.name])
            gl.glUniform1i(self._uniform["textured"], int(draw.texture != 0))
            gl.glBindTexture(gl.GL_TEXTURE_2D, draw.texture)
            gl.glBindVertexArray(draw.vao)
            gl.glDrawElements(gl.GL_TRIANGLES, draw.count, gl.GL_UNSIGNED_INT, None)

    def _render(
        self, camera: Camera, bodies: Matrix, shapes: Matrix, time: float
    ) -> CameraFrame:
        """Read typed targets in top-left order and reconstruct optional world points."""
        gl = self._gl
        cal = camera.intrinsics
        w, h, n = cal.width, cal.height, self.scene.worlds
        poses = np.empty((n, 4, 4), np.float64)
        out: dict[Channel, NDArray[Any]] = {}
        rgb = np.empty((h, w, 3), np.uint8)
        depth = np.empty((h, w, 1), np.float32)
        ids = np.empty((h, w, 1), np.int32)
        if "rgb" in self._channels:
            out["rgb"] = np.empty((n, h, w, 3), np.uint8)
        if "depth" in self._channels:
            out["depth"] = np.empty((n, h, w, 1), np.float32)
        if "segmentation" in self._channels:
            out["segmentation"] = np.empty((n, h, w, 1), np.int32)
        if "pointcloud" in self._channels:
            out["pointcloud"] = np.empty((n, h, w, 3), np.float32)
        rays = cal.rays()
        distance = 1.01 * cal.far * float(np.linalg.norm(rays, axis=-1).max())
        gl.glViewport(0, 0, w, h)
        self._matrix("projection", cal.projection_gl)
        gl.glUniform1f(self._uniform["clipEpsilon"], min(1e-6, cal.near * 0.01))
        gl.glUniform2f(self._uniform["rangeZ"], cal.near, cal.far)
        for world, parent in enumerate(self._mounts[camera.name]):
            pose = camera.world_pose(bodies[parent] if parent >= 0 else None)
            poses[world] = pose
            self._draw_world(world, pose, distance, bodies, shapes)
            if "rgb" in out:
                gl.glReadBuffer(gl.GL_COLOR_ATTACHMENT0)
                gl.glReadPixels(0, 0, w, h, gl.GL_RGB, gl.GL_UNSIGNED_BYTE, rgb)
                out["rgb"][world] = rgb[::-1]
            if "depth" in out or "pointcloud" in out:
                gl.glReadBuffer(gl.GL_COLOR_ATTACHMENT1)
                gl.glReadPixels(0, 0, w, h, gl.GL_RED, gl.GL_FLOAT, depth)
                z = depth[::-1]
                if "depth" in out:
                    out["depth"][world] = z
                if "pointcloud" in out:
                    xyz = (rays * z) @ pose[:3, :3].T + pose[:3, 3]
                    out["pointcloud"][world] = np.where(z > 0.0, xyz, 0.0)
            if "segmentation" in out:
                gl.glReadBuffer(gl.GL_COLOR_ATTACHMENT2)
                gl.glReadPixels(0, 0, w, h, gl.GL_RED_INTEGER, gl.GL_INT, ids)
                out["segmentation"][world] = ids[::-1]
        return CameraFrame(camera, time, poses, out)

    def capture(
        self,
        frame: SceneFrame,
        *,
        copy: bool = True,
        names: Sequence[str] | None = None,
    ) -> dict[str, CameraFrame]:
        """Read committed poses once. OSMesa always owns its host output even with copy=False."""
        self._current()
        if frame.scene is not self.scene:
            raise ValueError("frame belongs to a different scene, rebind the renderer")
        selected = select_names(self._cameras, names)
        bodies, shapes = host_poses(frame.body_poses), host_poses(frame.shape_poses)
        return {
            name: self._render(self._cameras[name], bodies, shapes, frame.time)
            for name in selected
        }

    def close(self) -> None:
        """Destroy the private context and release its buffers and textures."""
        if self._context is None:
            return
        if threading.get_ident() != self._thread:
            raise RuntimeError("close OSMesa on its creating thread")
        try:
            self._current()
            self._mesa.OSMesaMakeCurrent(None, None, self._gl.GL_UNSIGNED_BYTE, 0, 0)
        finally:
            self._mesa.OSMesaDestroyContext(self._context)
            self._context = None
            self._cameras.clear()

    def __enter__(self) -> Self:
        """Use the renderer in the current scope."""
        self._current()
        return self

    def __exit__(self, *exc: object) -> None:
        """Release even when the simulation failed."""
        self.close()
