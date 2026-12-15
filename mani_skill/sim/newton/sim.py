# Defines the Newton simulation backend and its construction entry points.

import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generator, Literal, Sequence, cast, get_args

import newton
import numpy as np
import warp as wp
from newton.viewer import ViewerBase
from numpy.typing import NDArray

from mani_skill.sim.core.base_sim import (
    RENDER_MODES,
    BaseSim,
    BaseSimConfig,
    GeometrySource,
)
from mani_skill.sim.core.builders.actor import ActorBuilder
from mani_skill.sim.core.builders.articulation import ArticulationBuilder
from mani_skill.sim.core.builders.records import DEFAULT_COLLISION_BITS
from mani_skill.sim.core.entities.actor import Actor
from mani_skill.sim.core.entities.link import Link
from mani_skill.sim.core.utils.worlds import scene_indices, world_indices
from mani_skill.sim.newton.builders.actor import (
    add_collision_records,
    add_visual_records,
    body_mass_kwargs,
    pose_record_to_transform,
)
from mani_skill.sim.newton.builders.articulation import compile_articulation
from mani_skill.sim.newton.builders.mujoco_attributes import SceneModelBuilder
from mani_skill.sim.newton.contact_query import pairwise_contact_forces
from mani_skill.sim.newton.entities.actor import NewtonActor
from mani_skill.sim.newton.entities.articulation import NewtonArticulation, NewtonLink
from mani_skill.sim.newton.reset_kernels import (
    invalidate_world_contact_forces,
    restore_world_rows,
)
from mani_skill.sim.newton.snapshot import NewtonSnapshot, episode_buffers
from mani_skill.sim.newton.steel import (
    SteelAdapter,
    SteelSimConfig,
    validate_steel_records,
)
from mani_skill.utils.logging import logger

if TYPE_CHECKING:
    from mani_skill.sim.newton.capacity import CapacityMonitor

VIEWER_BACKENDS = Literal["gl", "rtx", "viser"]
MUJOCO_INTEGRATORS = Literal["euler", "rk4", "implicit", "implicitfast", "discrete"]

IntArray = np.ndarray[Any, np.dtype[np.int64]]


def _int_numpy(array: wp.array[Any] | None) -> IntArray:
    """Copy an integer Warp array of the model to a NumPy int64 array."""
    assert array is not None
    return np.asarray(cast(np.ndarray[Any, Any], array.numpy()), dtype=np.int64)


@dataclass(frozen=True)
class NewtonSimConfig(BaseSimConfig):
    """Configure the Newton simulation backend."""

    viewer_backend: VIEWER_BACKENDS = "rtx"
    contacts_per_world: int = 1024
    """Rigid contact budget of one parallel world. The collision pipeline allocates this
    many contacts for every world, and MuJoCo Warp uses it as its per-world ``nconmax``."""
    use_cuda_graph: bool = True
    """On a CUDA device, capture one control step (collision detection and the physics
    steps) as a CUDA graph and replay it. Turn off to launch the kernels one by one, for
    example to time the parts of a step or to check that the graph changes no result."""
    collide_every_substep: bool = False
    """Detect contacts before every physics step instead of once per control step. The
    contacts then follow bodies that move fast within a control step, at the cost of
    one collision detection per physics step."""
    correct_static_surface_slip: bool = False
    """Experimental normal response for boxes sliding on world-attached planes or
    boxes with three elliptic contact rows. Evaluated with per-physics-step detection."""
    solver_iterations: int = 30
    """Maximum Newton iterations per physics step."""
    line_search_iterations: int = 10
    """Maximum iterations in each Newton line search."""
    constraint_rows_per_world: int | None = None
    """MuJoCo Warp's per-world constraint row capacity (``njmax``). None lets Newton size
    it from the compiled model."""
    check_capacity: bool | None = None
    """Raise if collision or solver workspace capacity is exceeded. None enables
    checking only when ``MANISKILL_NEWTON_CHECK_CAPACITY=1`` (used by the benchmarks)."""

    integrator: MUJOCO_INTEGRATORS = "implicitfast"
    """Time integration method forwarded to Newton's MuJoCo Warp solver."""
    solver_tolerance: float | None = None
    """Solver tolerance. None preserves the backend default. MuJoCo Warp 3.17
    clamps requests below 1e-6, so explicit incompatible requests are rejected."""
    line_search_tolerance: float | None = None
    """MuJoCo line search termination tolerance. None keeps the Newton default."""
    iteration_warnings: Literal["backend", "summary"] = "backend"
    """Keep MJWarp's prints or collect iteration-limit flags in the runtime report
    without per-hit printing. Summary mode requires capacity monitoring."""
    deterministic_contacts: bool = False
    """Request stable Newton collision ordering. This does not order MuJoCo Warp
    reductions or guarantee identical trajectories."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.viewer_backend not in get_args(VIEWER_BACKENDS):
            raise ValueError(f"Invalid viewer backend: {self.viewer_backend}")
        if type(self.contacts_per_world) is not int or self.contacts_per_world <= 0:
            raise ValueError("contacts_per_world must be a positive integer")
        for key in (
            "use_cuda_graph",
            "collide_every_substep",
            "deterministic_contacts",
            "correct_static_surface_slip",
            "check_capacity",
        ):
            flag = getattr(self, key)
            if key == "check_capacity" and flag is None:
                continue
            if type(flag) is not bool:
                raise ValueError(f"{key} must be a boolean")
        if self.correct_static_surface_slip and not self.collide_every_substep:
            raise ValueError(
                "correct_static_surface_slip requires collide_every_substep=True"
            )
        if self.iteration_warnings not in ("backend", "summary"):
            raise ValueError("iteration_warnings must be 'backend' or 'summary'")
        if self.iteration_warnings == "summary" and self.check_capacity is False:
            raise ValueError(
                "iteration_warnings='summary' requires check_capacity=True"
            )
        integrators = get_args(MUJOCO_INTEGRATORS)
        if self.integrator not in integrators:
            raise ValueError(f"integrator must be one of {', '.join(integrators)}")
        rows = self.constraint_rows_per_world
        if rows is not None and (type(rows) is not int or rows <= 0):
            raise ValueError(
                "constraint_rows_per_world must be a positive integer or None"
            )
        for name in ("solver_iterations", "line_search_iterations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("solver_tolerance", "line_search_tolerance"):
            value = getattr(self, name)
            if value is not None and (
                type(value) not in (int, float)
                or not 0 <= value <= float(np.finfo(np.float32).max)
                or (value > 0 and np.float32(value) == 0)
            ):
                raise ValueError(
                    f"{name} must be a finite non-negative float32 or None"
                )


def _collide(first: tuple[int, int], second: tuple[int, int]) -> bool:
    """Apply MuJoCo's contype and conaffinity rule to two shapes."""
    return bool(first[0] & second[1] or second[0] & first[1])


def _colliding_shapes(mb: newton.ModelBuilder) -> list[int]:
    colliding = int(newton.ShapeFlags.COLLIDE_SHAPES)
    return [
        shape for shape in range(mb.shape_count) if mb.shape_flags[shape] & colliding
    ]


def _filter_collision_bits(
    mb: newton.ModelBuilder, collision_bits: dict[int, tuple[int, int]]
) -> None:
    """Filter the template shape pairs that the collision masks keep apart.

    Only pairs with a non-default shape are checked, so scenes whose shapes all have
    the default masks get no new filter pairs. Pairs Newton never collides (two shapes
    of one body, two static shapes) are skipped.
    """
    if not collision_bits:
        return
    shape_body = mb.shape_body
    for first in sorted(collision_bits):
        if not mb.shape_flags[first] & int(newton.ShapeFlags.COLLIDE_SHAPES):
            continue
        for second in _colliding_shapes(mb):
            if second == first or (second in collision_bits and second < first):
                continue
            if shape_body[first] == shape_body[second]:
                continue
            if not _collide(
                collision_bits[first],
                collision_bits.get(second, DEFAULT_COLLISION_BITS),
            ):
                mb.add_shape_collision_filter_pair(first, second)


def _filter_shared_collision_bits(
    mb: newton.ModelBuilder,
    template_bits: dict[int, tuple[int, int]],
    template_shape_count: int,
    num_envs: int,
    shared_bits: dict[int, tuple[int, int]],
) -> None:
    """Filter pairs of a shared static shape and a replicated template shape.

    Shared static shapes are global, so a pair filtered in one world is filtered in all.
    """
    if not shared_bits or not (
        template_bits
        or any(bits != DEFAULT_COLLISION_BITS for bits in shared_bits.values())
    ):
        return
    colliding = int(newton.ShapeFlags.COLLIDE_SHAPES)
    for ground, ground_bits in shared_bits.items():
        if not mb.shape_flags[ground] & colliding:
            continue
        for shape in range(template_shape_count):
            if _collide(ground_bits, template_bits.get(shape, DEFAULT_COLLISION_BITS)):
                continue
            for world in range(num_envs):
                index = world * template_shape_count + shape
                if mb.shape_flags[index] & colliding:
                    mb.add_shape_collision_filter_pair(index, ground)


def _filter_body_exclusions(
    mb: newton.ModelBuilder,
    shapes_by_builder: dict[ActorBuilder, list[tuple[int, bool]]],
    shapes_per_world: int,
    num_envs: int,
) -> None:
    """Resolve builder exclusions to shape pairs in each world.

    Each shape index is either template-local or a global index for a shared
    static shape. World-local shapes can be disabled in some replicas.
    """
    colliding = int(newton.ShapeFlags.COLLIDE_SHAPES)
    done: set[ActorBuilder] = set()
    pairs: set[tuple[int, int]] = set()
    for body, shapes in shapes_by_builder.items():
        done.add(body)
        for other in body.collision_exclusions - done:
            for second, second_shared in shapes_by_builder.get(other, ()):
                for first, first_shared in shapes:
                    worlds = 1 if first_shared and second_shared else num_envs
                    for world in range(worlds):
                        offset = world * shapes_per_world
                        a = first if first_shared else first + offset
                        b = second if second_shared else second + offset
                        if (
                            mb.shape_body[a] != mb.shape_body[b]
                            and mb.shape_flags[a] & colliding
                            and mb.shape_flags[b] & colliding
                        ):
                            pairs.add((min(a, b), max(a, b)))
    for first, second in sorted(pairs):
        mb.add_shape_collision_filter_pair(first, second)


class NewtonSim(BaseSim):
    """The Newton simulation backend."""

    id: str = "newton"
    physics_device: str | None
    render_device: str | None
    actors: dict[str, NewtonActor]
    state: newton.State
    _next_state: newton.State
    articulations: dict[str, NewtonArticulation]
    _viewer: ViewerBase | None
    """The viewer for the Newton scene."""

    def __init__(
        self,
        num_envs: int = 1,
        cfg: BaseSimConfig | None = None,
        render_mode: RENDER_MODES | None = None,
        physics_device: str | None = None,
        render_device: str | None = None,
    ) -> None:
        if render_mode == "rgb_array":
            raise NotImplementedError(
                "Newton does not provide rgb_array rendering. Use render_mode=None or 'human'."
            )
        if render_mode not in (None, "human"):
            raise ValueError(f"Unsupported render_mode {render_mode!r}")
        if cfg is not None and not isinstance(cfg, (NewtonSimConfig, SteelSimConfig)):
            if type(cfg) is not BaseSimConfig:
                raise TypeError(
                    "Newton requires NewtonSimConfig, SteelSimConfig or BaseSimConfig"
                )
            cfg = NewtonSimConfig(
                spacing=cfg.spacing,
                sim_freq=cfg.sim_freq,
                control_freq=cfg.control_freq,
            )
        super().__init__(
            num_envs,
            cfg or NewtonSimConfig(),
            render_mode,
            physics_device,
            render_device if render_device is not None else physics_device,
        )
        if self.physics_device != self.render_device:
            raise ValueError("Newton physics and rendering must use the same device")
        if self.physics_device is not None and self.physics_device.startswith("cuda:"):
            if int(self.physics_device.split(":")[1]) >= wp.get_cuda_device_count():
                raise ValueError(
                    f"Requested device {self.physics_device} is unavailable"
                )

        self.scene_mb = newton.ModelBuilder()
        # NOTE (stao): following dummy root is necessary for Newton to work with Mujoco
        root_body = self.scene_mb.add_link(label="__root__")
        root_joint = self.scene_mb.add_joint_fixed(
            -1, root_body, label="__root_joint__"
        )
        self.scene_mb.add_articulation([root_joint])
        self._compiled = False
        self._control_step_graph = None
        self._model_token = object()
        self._inside_control_step = False
        self._interrupted_step = False
        self._steel: SteelAdapter | None = None
        self._capacity_monitor: CapacityMonitor | SteelAdapter | None = None
        self._check_capacity_after_control_step = True
        self._geometry_sources: dict[str, tuple[GeometrySource, ...]] = {}

    def close(self) -> None:
        """Release the viewer once and detach owned resources even if it fails."""
        viewer, self._viewer = self._viewer, None
        try:
            if viewer is not None:
                viewer.close()
        finally:
            self._release_scene()

    def _release_scene(self) -> None:
        """Invalidate active bindings without mutating Newton's or the user's meshes."""
        self._compiled = False
        self._control_step_graph = None
        self._capacity_monitor = None
        self._steel = None
        for name in (
            "_solver",
            "_collision_pipeline",
            "_contacts",
            "control",
            "_next_state",
            "state",
            "model",
            "scene_mb",
        ):
            if hasattr(self, name):
                delattr(self, name)
        for actor in self.actors.values():
            actor.release_template()
        for articulation in self.articulations.values():
            articulation.release_template()
        self.actors.clear()
        self.articulations.clear()
        self._geometry_sources.clear()

    @staticmethod
    def _geometry_inputs(
        builder: ActorBuilder,
        instance: str,
        link: str | None,
        worlds: Literal["shared", "all"] | tuple[int, ...],
        *,
        build_physics: bool,
        build_render: bool,
    ) -> tuple[GeometrySource, ...]:
        """Freeze only the records consumed by this build, before builder reuse."""
        parts: list[GeometrySource] = []
        roles: tuple[Literal["visual", "collision"], ...] = ("visual", "collision")
        for role in roles:
            if role == "visual":
                if not build_render:
                    continue
                records = builder.visual_records
            else:
                if not build_physics:
                    continue
                records = builder.collision_records
            for index, record in enumerate(records):
                path = getattr(record, "filename", None)
                parts.append(
                    GeometrySource(
                        instance=instance,
                        link=link,
                        worlds=worlds,
                        role=role,
                        part=index,
                        record_type=type(record).__name__,
                        name=record.name or None,
                        filename=os.path.abspath(path) if path else None,
                    )
                )
        return tuple(parts)

    def get_geometry_sources(self) -> tuple[GeometrySource, ...]:
        """Return source order within each owner without reading device buffers."""
        self.check_observation_boundary()
        return tuple(
            part
            for group in (self.actors, self.articulations)
            for key in sorted(group)
            for part in self._geometry_sources[key]
        )

    def add_actor_builder(
        self,
        builder: ActorBuilder,
        *,
        build_physics: bool = True,
        build_render: bool = True,
    ) -> NewtonActor:
        """Compile an actor description into the Newton scene template.

        Args:
            builder: Backend-neutral actor description to compile.
            build_physics: Whether to compile collision and physical data.
            build_render: Whether to compile visual data.

        Returns:
            Newton actor bound to the resulting body.
        """
        if self._compiled:
            raise RuntimeError("cannot add an actor after the scene is compiled")
        if builder.name in self.actors or builder.name in self.articulations:
            raise ValueError(f"an entity named {builder.name!r} already exists")
        if builder.scene_idxs is not None:
            worlds = scene_indices(builder.scene_idxs, self.num_envs)
            if builder.body_type != "static" and worlds != list(range(self.num_envs)):
                raise NotImplementedError(
                    "dynamic and kinematic actors require all worlds"
                )
        actor_model_builder = newton.ModelBuilder()
        # A static actor owns no body: its shapes are attached to the world, and the
        # NewtonActor places them at the actor's initial pose.
        if builder.body_type != "static" and build_physics:
            # A prescribed mocap pose has no dynamic DOFs. Newton emits a MuJoCo
            # mocap root for a massless kinematic body. Lock its inertia so collision
            # shapes cannot turn it into a movable mass held by a soft weld.
            mass: dict[str, Any] = (
                {"lock_inertia": True}
                if builder.body_type == "kinematic" and builder.mocap
                else body_mass_kwargs(builder.mass_properties)
            )
            body_index = actor_model_builder.add_body(
                xform=pose_record_to_transform(builder.initial_pose),
                label=builder.name or None,
                is_kinematic=builder.body_type != "dynamic",
                **mass,
            )
        else:
            body_index = -1
        collision_bits: dict[int, tuple[int, int]] = {}
        if build_physics:
            if isinstance(self.cfg, SteelSimConfig):
                validate_steel_records(builder)
            collision_bits = add_collision_records(
                actor_model_builder, body_index, builder
            )
        if build_render:
            add_visual_records(actor_model_builder, body_index, builder)

        actor = NewtonActor(self, actor_model_builder, builder, body_index)
        actor.collision_bits = collision_bits
        self._geometry_sources[builder.name] = self._geometry_inputs(
            builder,
            builder.name,
            None,
            "shared"
            if actor.is_shared
            else ("all" if actor.worlds is None else actor.worlds),
            build_physics=build_physics,
            build_render=build_render,
        )
        self.actors[builder.name] = actor
        return actor

    def add_articulation_builder(
        self,
        builder: ArticulationBuilder,
        *,
        fix_root_link: bool,
        build_mimic_joints: bool = True,
        build_physics: bool = True,
        build_render: bool = True,
    ) -> NewtonArticulation:
        """Compile an articulation description into the Newton scene template.

        Args:
            builder: Validated backend-neutral articulation description.
            fix_root_link: Whether the root link is fixed to the world.
            build_mimic_joints: Whether to compile the recorded mimic relationships.
            build_physics: Whether to compile collision and physical data.
            build_render: Whether to compile visual data.

        Returns:
            Newton articulation bound to the compiled data after scene compilation.

        Raises:
            RuntimeError: If the scene is already compiled.
            ValueError: If the name is already used.
            NotImplementedError: If the articulation is restricted to some environments.
        """
        if self._compiled:
            raise RuntimeError("cannot add an articulation after the scene is compiled")
        if builder.name in self.articulations or builder.name in self.actors:
            raise ValueError(f"an entity named {builder.name!r} already exists")
        if builder.scene_idxs is not None and scene_indices(
            builder.scene_idxs, self.num_envs
        ) != list(range(self.num_envs)):
            raise NotImplementedError(
                "Articulations restricted to some environments (heterogeneous worlds) "
                "are not implemented yet; planned for milestone M6."
            )
        steel = isinstance(self.cfg, SteelSimConfig)
        if steel:
            for link in builder.link_builders:
                validate_steel_records(link)
        compiled = compile_articulation(
            builder,
            steel=steel,
            fix_root_link=fix_root_link,
            build_mimic_joints=build_mimic_joints,
            build_physics=build_physics,
            build_render=build_render,
        )
        articulation = NewtonArticulation(self, builder, compiled)
        self._geometry_sources[builder.name] = tuple(
            part
            for link in builder.link_builders
            for part in self._geometry_inputs(
                link,
                builder.name,
                link.link_name,
                "all",
                build_physics=build_physics,
                build_render=build_render,
            )
        )
        self.articulations[builder.name] = articulation
        return articulation

    def notify_model_changed(self, flags: int) -> None:
        """Tell the solver that model arrays were edited in place.

        Args:
            flags: ``newton.ModelFlags`` describing the edited arrays.
        """
        solver = getattr(self, "_solver", None)
        if solver is not None:
            self._model_token = object()
            solver.notify_model_changed(flags)

    def _add_articulations_to_template(
        self,
        collision_bits: dict[int, tuple[int, int]],
        excluded_shapes: dict[ActorBuilder, list[tuple[int, bool]]],
    ) -> dict[str, dict[str, list[int]]]:
        """Merge every articulation into the scene template.

        The template offsets are read just before each merge, so each articulation's
        template indices are exact rather than inferred.

        Args:
            collision_bits: Receives the non-default collision masks of the merged
                shapes, by template shape index.
            excluded_shapes: Receives the template shape indices of links that have
                collision exclusions connecting them to other builders.

        Returns:
            Template-world indices of every articulation's links, joints, active-joint
            coordinates and DOFs, and of the articulation itself.
        """
        template: dict[str, dict[str, list[int]]] = {}
        for name, articulation in self.articulations.items():
            mb = articulation.mb
            body0 = len(self.scene_mb.body_q)
            joint0 = self.scene_mb.joint_count
            coord0 = self.scene_mb.joint_coord_count
            dof0 = self.scene_mb.joint_dof_count
            articulation0 = self.scene_mb.articulation_count
            shape0 = self.scene_mb.shape_count
            self.scene_mb.add_builder(mb)
            compiled = articulation.compiled
            for shape, bits in compiled.collision_bits.items():
                collision_bits[shape0 + shape] = bits
            for link, body in zip(
                articulation.builder.link_builders, compiled.link_bodies, strict=True
            ):
                if link.collision_exclusions:
                    excluded_shapes.setdefault(link, []).extend(
                        (shape0 + shape, False)
                        for shape in mb.body_shapes.get(body, ())
                    )
            active = [compiled.joints[index] for index in compiled.active_joints]
            template[name] = {
                "bodies": [body0 + body for body in compiled.link_bodies],
                "joints": [joint0 + joint.joint for joint in compiled.joints],
                "coords": [coord0 + joint.coord for joint in active],
                "dofs": [dof0 + joint.dof for joint in active],
                "articulation": [articulation0],
            }
        return template

    def _bind_articulations(
        self,
        template: dict[str, dict[str, list[int]]],
        device: str | None,
    ) -> None:
        """Bind every articulation to its global indices and check them.

        Global index = start of the world + template index. Every world is checked to
        hold as many entities as the template, and every link and joint label is checked
        in every world, so a wrong offset fails here instead of silently reading another
        body. The axes of a multi-axis joint share one Newton joint and its label.

        Args:
            template: Template indices returned by ``_add_articulations_to_template``.
            device: Device of the Newton model.

        Raises:
            RuntimeError: If the compiled model does not have the expected layout.
        """
        if not self.articulations:
            return
        model = self.model
        worlds = np.arange(self.num_envs)
        starts: dict[str, IntArray] = {}
        template_counts = {
            "bodies": len(self.scene_mb.body_q),
            "joints": self.scene_mb.joint_count,
            "coords": self.scene_mb.joint_coord_count,
            "dofs": self.scene_mb.joint_dof_count,
            "articulation": self.scene_mb.articulation_count,
        }
        for key, array in (
            ("bodies", model.body_world_start),
            ("joints", model.joint_world_start),
            ("coords", model.joint_coord_world_start),
            ("dofs", model.joint_dof_world_start),
            ("articulation", model.articulation_world_start),
        ):
            start = _int_numpy(array)
            counts = start[1 : self.num_envs + 1] - start[: self.num_envs]
            if not np.all(counts == template_counts[key]):
                raise RuntimeError(
                    f"compiled worlds do not hold {template_counts[key]} {key} each: "
                    f"{sorted(set(counts.tolist()))}"
                )
            starts[key] = start[worlds].reshape(-1, 1)

        body_labels: list[str] = model.body_label
        joint_labels: list[str] = model.joint_label
        for name, articulation in self.articulations.items():
            indices: dict[str, IntArray] = {
                key: starts[key] + np.asarray(values, dtype=np.int64).reshape(1, -1)
                for key, values in template[name].items()
            }
            compiled = articulation.compiled
            expected_bodies = [f"{name}/{link}" for link in compiled.link_names]
            expected_joints = [joint.label for joint in compiled.joints]
            for world in range(self.num_envs):
                bodies = [body_labels[int(i)] for i in indices["bodies"][world]]
                joints = [joint_labels[int(i)] for i in indices["joints"][world]]
                if bodies != expected_bodies or joints != expected_joints:
                    raise RuntimeError(
                        f"articulation {name!r} has unexpected bodies or joints in world "
                        f"{world}: {bodies} / {joints}"
                    )
            articulation.bind(
                link_bodies=indices["bodies"],
                joint_indices=indices["joints"],
                coords=indices["coords"],
                dofs=indices["dofs"],
                articulations=indices["articulation"].reshape(-1),
                device=device or "cpu",
            )

    def _bind_static_actors(
        self,
        template_shape_index: dict[str, int],
        shared_shape_index: dict[str, int],
        device: str | None,
    ) -> None:
        """Bind every static actor to its compiled shapes and check them.

        A static actor built for every environment has one copy of its shapes in every
        world, at the start of the world plus its template index. A shared static
        actor has a single global copy.

        Args:
            template_shape_index: First template shape of every replicated static actor.
            shared_shape_index: First global shape of every shared static actor.
            device: Device of the Newton model.

        Raises:
            RuntimeError: If a static actor's shapes are not where they are expected.
        """
        model = self.model
        shape_world_start = _int_numpy(model.shape_world_start)
        shape_world = _int_numpy(model.shape_world)
        shape_body = _int_numpy(model.shape_body)
        for name, actor in self.actors.items():
            if not actor.is_static:
                continue
            count = len(actor.mb.shape_type)
            local = np.arange(count, dtype=np.int64).reshape(1, -1)
            if name in template_shape_index:
                worlds = (
                    np.arange(self.num_envs, dtype=np.int64)
                    if actor.worlds is None
                    else np.array(actor.worlds, dtype=np.int64)
                )
                indices = (
                    shape_world_start[worlds].reshape(-1, 1)
                    + template_shape_index[name]
                    + local
                )
                expected_world = np.repeat(worlds.reshape(-1, 1), count, axis=1)
            else:
                indices = shared_shape_index[name] + local
                expected_world = np.full_like(indices, -1)
            if count and (
                not np.array_equal(shape_world[indices], expected_world)
                or np.any(shape_body[indices] != -1)
            ):
                raise RuntimeError(
                    f"static actor {name!r} does not own world-attached shapes at the "
                    "expected indices"
                )
            actor.bind_static(indices, device)

    def _compile_scene(self, device: str | None) -> None:
        """Replicate and finalize the scene template on one device.

        Args:
            device: Warp device on which to create the Newton model and state.
        """
        if self._compiled:
            return

        # Actor builders are merged after the scene's dummy root and any earlier actors,
        # so each actor's local body index is shifted by the bodies already present.
        template_body_index: dict[str, int] = {}
        template_articulation_index: dict[str, int] = {}
        template_shape_index: dict[str, int] = {}
        template_bits: dict[int, tuple[int, int]] = {}
        excluded_shapes: dict[ActorBuilder, list[tuple[int, bool]]] = {}
        for name, actor in self.actors.items():
            if not actor.is_shared:
                body_offset = len(self.scene_mb.body_q)
                articulation_offset = self.scene_mb.articulation_count
                shape_offset = self.scene_mb.shape_count
                self.scene_mb.add_builder(actor.mb)
                for shape, bits in actor.collision_bits.items():
                    template_bits[shape_offset + shape] = bits
                if actor.builder.collision_exclusions:
                    excluded_shapes.setdefault(actor.builder, []).extend(
                        (shape_offset + shape, False)
                        for shape in range(actor.mb.shape_count)
                    )
                if actor.body_index >= 0:
                    template_body_index[name] = body_offset + actor.body_index
                    template_articulation_index[name] = articulation_offset
                elif actor.is_static:
                    template_shape_index[name] = shape_offset
        articulation_template = self._add_articulations_to_template(
            template_bits, excluded_shapes
        )
        _filter_collision_bits(self.scene_mb, template_bits)
        template_shape_count = self.scene_mb.shape_count
        final_model_builder = SceneModelBuilder()
        if isinstance(self.cfg, SteelSimConfig):
            newton.solvers.SolverSteel.register_custom_attributes(final_model_builder)

        # Replicate the scene template once per environment. All worlds stay at the origin:
        # Newton never collides shapes of different worlds, so environment-local poses equal
        # simulation poses. ``cfg.spacing`` only separates the worlds in the viewer.
        final_model_builder.replicate(
            self.scene_mb,
            copy_count=self.num_envs,
            spacing=(0.0, 0.0, 0.0),
        )
        shared_shape_index: dict[str, int] = {}
        shared_bits: dict[int, tuple[int, int]] = {}
        for name, actor in self.actors.items():
            if actor.is_shared:
                shape_offset = final_model_builder.shape_count
                final_model_builder.add_builder(actor.mb)
                shared_shape_index[name] = shape_offset
                for shape in range(actor.mb.shape_count):
                    shared_bits[shape_offset + shape] = actor.collision_bits.get(
                        shape, DEFAULT_COLLISION_BITS
                    )
                if actor.builder.collision_exclusions:
                    excluded_shapes.setdefault(actor.builder, []).extend(
                        (shape_offset + shape, True)
                        for shape in range(actor.mb.shape_count)
                    )
            elif actor.is_static and actor.worlds is not None:
                # MJWarp requires identical geometry layouts. Keep a slot in each
                # world, but only selected worlds have visible/collidable shapes.
                for world in set(range(self.num_envs)).difference(actor.worlds):
                    start = world * template_shape_count + template_shape_index[name]
                    for index in range(start, start + actor.mb.shape_count):
                        final_model_builder.shape_flags[index] = 0
        _filter_shared_collision_bits(
            final_model_builder,
            template_bits,
            template_shape_count,
            self.num_envs,
            shared_bits,
        )
        _filter_body_exclusions(
            final_model_builder, excluded_shapes, template_shape_count, self.num_envs
        )
        self.model = final_model_builder.finalize_scene(device)
        if self.render_mode == "human":
            self._setup_viewer()

        body_world_start = _int_numpy(self.model.body_world_start)
        articulation_world_start = _int_numpy(self.model.articulation_world_start)
        worlds = range(self.num_envs)
        for name, actor in self.actors.items():
            if name in template_body_index:
                indices = [
                    int(body_world_start[world]) + template_body_index[name]
                    for world in worlds
                ]
                articulations = [
                    int(articulation_world_start[world])
                    + template_articulation_index[name]
                    for world in worlds
                ]
            else:
                # Static actors are attached to the world and own no body.
                indices = []
                articulations = []
            actor.set_body_indices(wp.array(indices, dtype=wp.int32, device=device))
            actor.set_articulation_indices(
                wp.array(articulations, dtype=wp.int32, device=device)
            )
        self._bind_static_actors(template_shape_index, shared_shape_index, device)
        self._bind_articulations(articulation_template, device)

        self.state = self.model.state()
        if self.can_physics():
            params = self.cfg
            assert isinstance(params, (NewtonSimConfig, SteelSimConfig))
            contact_max = params.contacts_per_world
            # The collision pipeline's budget covers all worlds; MuJoCo's nconmax is per world.
            self.model.rigid_contact_max = contact_max * self.num_envs
            self._collision_pipeline = newton.CollisionPipeline(
                self.model,
                reduce_contacts=True,
                rigid_contact_max=contact_max * self.num_envs,
                broad_phase="nxn",
                deterministic=(
                    params.deterministic_solve
                    if isinstance(params, SteelSimConfig)
                    else params.deterministic_contacts
                ),
            )
            self._next_state = self.model.state()
            self.control = self.model.control()
            self._contacts = self._collision_pipeline.contacts()
            if isinstance(params, SteelSimConfig):
                self._steel = SteelAdapter(
                    self.model, self._contacts, self.articulations, params
                )
                self._solver = self._steel.solver
                if params.check_capacity:
                    self._capacity_monitor = self._steel
            else:
                self._solver = newton.solvers.SolverMuJoCo(
                    self.model,
                    solver="newton",
                    integrator=params.integrator,
                    iterations=params.solver_iterations,
                    ls_iterations=params.line_search_iterations,
                    tolerance=params.solver_tolerance,
                    ls_tolerance=params.line_search_tolerance,
                    nconmax=contact_max,
                    # Let Newton size constraint rows from contact dimensions, joint
                    # constraints and the busiest world's collision topology by default.
                    njmax=params.constraint_rows_per_world,
                    cone="elliptic",
                    impratio=50.0,
                    use_mujoco_cpu=False,
                    use_mujoco_contacts=False,
                )
                # put_model() may change an option after the MuJoCo source model
                # has accepted it. Read the arrays used by the actual Warp solver.
                opt: Any = self._solver.mjw_model.opt
                for name, requested, array in (
                    ("solver_tolerance", params.solver_tolerance, opt.tolerance),
                    (
                        "line_search_tolerance",
                        params.line_search_tolerance,
                        opt.ls_tolerance,
                    ),
                ):
                    if requested is not None:
                        actual = array.numpy()
                        if not np.all(actual == np.float32(requested)):
                            raise ValueError(
                                f"Requested {name}={requested:g} but MuJoCo Warp compiled "
                                f"[{actual.min():g}, {actual.max():g}]. Omit the setting "
                                "to keep the backend default or choose a supported value."
                            )
                if params.correct_static_surface_slip:
                    from mani_skill.sim.newton.surface_contact import (
                        install_surface_slip_correction,
                    )

                    install_surface_slip_correction(self._solver.mjw_model)
                check_capacity = params.check_capacity
                if check_capacity is None:
                    raw = os.environ.get("MANISKILL_NEWTON_CHECK_CAPACITY", "0")
                    if raw not in ("0", "1"):
                        raise ValueError(
                            "MANISKILL_NEWTON_CHECK_CAPACITY must be 0 or 1"
                        )
                    check_capacity = raw == "1"
                if params.iteration_warnings == "summary" and not check_capacity:
                    raise ValueError(
                        "iteration_warnings='summary' requires check_capacity=True"
                    )
                if check_capacity:
                    from mani_skill.sim.newton.capacity import CapacityMonitor

                    self._capacity_monitor = CapacityMonitor(
                        self._solver,
                        self.num_envs,
                        self._contacts.rigid_contact_max,
                        summarize_iterations=params.iteration_warnings == "summary",
                    )
        newton.eval_fk(
            self.model,
            self.model.joint_q,  # pyright: ignore[reportArgumentType]
            self.model.joint_qd,  # pyright: ignore[reportArgumentType]
            self.state,
        )
        use_cuda_graph = (
            self.cfg.use_cuda_graph
            if isinstance(self.cfg, (NewtonSimConfig, SteelSimConfig))
            else True
        )
        if self.physics_device is not None:  # equivalent to self.can_physics()
            if self.physics_device[:4] == "cuda" and use_cuda_graph:
                # _control_step, not control_step: capturing runs no physics, so the
                # simulation time must not advance.
                with wp.ScopedCapture() as capture:
                    self._control_step()
                self._control_step_graph = capture.graph

        self._compiled = True

    def compile_render_scene(self) -> None:
        """Finalize the Newton scene on the rendering device."""
        self._compile_scene(self.render_device)

    def can_render(self) -> bool:
        """Return whether the Newton rendering scaffold can render."""
        return self.render_device is not None

    def _setup_viewer(self) -> None:
        assert isinstance(self.cfg, (NewtonSimConfig, SteelSimConfig))
        if self.cfg.viewer_backend == "gl":
            from newton.viewer import ViewerGL

            self._viewer = ViewerGL()
        elif self.cfg.viewer_backend == "rtx":
            from newton.viewer import ViewerRTX

            self._viewer = ViewerRTX()
        elif self.cfg.viewer_backend == "viser":
            from newton.viewer import ViewerViser

            self._viewer = ViewerViser()
        else:
            raise ValueError(f"Invalid viewer backend: {self.cfg.viewer_backend}")
        self._viewer.set_model(self.model)
        self._viewer.set_world_offsets((self.cfg.spacing, self.cfg.spacing, 0.0))

    def render_human(self) -> ViewerBase:
        """Render the Newton scene for human viewing."""
        self.check_observation_boundary()
        if self._viewer is None:
            if self.render_mode is None:
                logger.warning(
                    "Render mode is not set, might not support applying forces interactively."
                )
            self._setup_viewer()
        assert self._viewer is not None

        self._viewer.begin_frame(self.sim_time)
        self._viewer.log_state(self.state)
        self._viewer.end_frame()
        return self._viewer

    def compile_physical_scene(self) -> None:
        """Finalize the Newton scene on the physics device."""
        self._compile_scene(self.physics_device)

    def _contact_bodies(self, entity: Actor | Link) -> tuple[wp.array2d[wp.int32], int]:
        backend: object = entity.physics_actor if isinstance(entity, Actor) else entity
        if isinstance(backend, NewtonLink) and backend.articulation.sim is self:
            return backend.articulation.link_body_indices, backend.index
        if isinstance(backend, NewtonActor) and backend.sim is self:
            if backend.is_static:
                raise NotImplementedError("Contact queries require actors with a body")
            bodies: Any = backend.body_indices
            return cast(wp.array2d[wp.int32], bodies.reshape((self.num_envs, 1))), 0
        raise ValueError("Contact query entities must belong to this Newton simulation")

    def get_pairwise_contact_forces(
        self, first: Actor | Link, second: Actor | Link
    ) -> NDArray[np.float32]:
        """Return the last-step force per world for two links or actors with bodies."""
        # Substep probes sample the completed tick from inside a control step.
        # Once control returns to the caller, reject interrupted intervals.
        if not self._inside_control_step:
            self.check_observation_boundary()
        first_bodies = self._contact_bodies(first)
        second_bodies = self._contact_bodies(second)
        assert self.model.shape_body is not None
        if self._steel is not None:
            return self._steel.pairwise(first_bodies, second_bodies, self.num_envs)
        return pairwise_contact_forces(
            self._solver,
            self.model.shape_body,
            first_bodies,
            second_bodies,
            self.num_envs,
        )

    def check_reset_boundary(
        self, env_idx: Sequence[int], *, reconfigure: bool = False
    ) -> None:
        super().check_reset_boundary(env_idx, reconfigure=reconfigure)
        # A Steel reset clears per-world flags. A rebuild also destroys the
        # cumulative monitor on other solvers. Report pending loss before either.
        if (
            len(env_idx)
            and not self._check_capacity_after_control_step
            and (self._steel is not None or reconfigure)
        ):
            self.check_capacity()

    def reset_episode(self, env_idx: Sequence[int]) -> None:
        """Discard the previous episode's solver history, inputs and contact forces."""
        selected_ids = world_indices(env_idx, self.num_envs)
        # Direct simulator callers have no BaseEnv preflight.
        self.check_reset_boundary(env_idx)
        if len(selected_ids) == 0:
            return
        warp: Any = wp
        mask: wp.array[wp.bool] | None = None
        device = self.model.device
        if len(selected_ids) != self.num_envs:
            # Newton reserves the final mask entry for global objects.
            selected = np.zeros(self.num_envs + 1, dtype=np.bool_)
            selected[selected_ids] = True
            mask = warp.array(selected, dtype=wp.bool, device=device)
        # The task initializes poses and velocities after this call.
        self._solver.reset(self.state, world_mask=mask, flags=0)
        controls = ("joint_f", "joint_act", "joint_target_q", "joint_target_qd")
        for field in controls:
            values = getattr(self.control, field)
            if values is None or values.size == 0:
                continue
            initial = getattr(self.model, field)
            if mask is None:
                warp.copy(values, initial)
            else:
                width = values.size // self.num_envs
                warp.launch(
                    restore_world_rows,
                    dim=values.size,
                    inputs=[mask, initial, values, width],
                    device=device,
                )
        if self._steel is not None:
            self._steel.clear(mask)
            return
        data = self._solver.mjw_data
        assert data is not None
        if mask is None:
            data.time.zero_()
            data.nacon.zero_()
            self._contacts.clear()
        else:
            warp.launch(
                restore_world_rows,
                dim=self.num_envs,
                inputs=[mask, None, data.time, 1],
                device=device,
            )
            # Both backends pack all worlds' contacts into shared buffers. Keep
            # sibling contacts addressable until collision detection rebuilds them.
            warp.launch(
                invalidate_world_contact_forces,
                dim=data.contact.worldid.shape[0],
                inputs=[
                    mask,
                    data.nacon,
                    data.contact.worldid,
                    data.contact.efc_address,
                ],
                device=device,
            )

    def check_observation_boundary(self) -> None:
        """Only the complete control interval has a committed clock and state."""
        if not self._compiled:
            raise RuntimeError("observation requires a compiled scene")
        if self._inside_control_step:
            raise RuntimeError("capture requires a committed physics boundary")
        if self._interrupted_step:
            raise RuntimeError(
                "physics step interrupted after solving began, restore a snapshot "
                "or call reset(reconfigure=True)"
            )

    def capture_state(self) -> NewtonSnapshot:
        """Copy all worlds at a control boundary without retaining the scene."""
        self.check_observation_boundary()
        warp: Any = wp
        return NewtonSnapshot(
            self._model_token,
            self._physics_steps,
            {key: warp.clone(buf) for key, buf in episode_buffers(self).items()},
        )

    def restore_state(self, snapshot: object) -> None:
        """Restore in place to keep addresses bound to the CUDA graph valid."""
        if not self._compiled or self._inside_control_step:
            raise RuntimeError(
                "restore requires a compiled scene between control steps"
            )
        if (
            not isinstance(snapshot, NewtonSnapshot)
            or snapshot.model_token is not self._model_token
        ):
            raise ValueError("snapshot requires the original, unchanged model")
        buffers = episode_buffers(self)
        if buffers.keys() != snapshot.buffers.keys():
            raise ValueError("snapshot buffer layout changed")
        warp: Any = wp
        for key, buf in buffers.items():
            warp.copy(buf, snapshot.buffers[key])
        self._physics_steps = snapshot.steps
        self._interrupted_step = False

    def get_runtime_config(self) -> dict[str, Any]:
        """Read the bound model, solver options, workspace and execution mode."""
        if not self._compiled:
            raise RuntimeError(
                "compile the Newton model before reading its configuration"
            )
        if self._steel is not None:
            result = super().get_runtime_config()
            result.update(
                self._steel.runtime(
                    graph=self._control_step_graph is not None,
                    viewer=self._viewer is not None,
                )
            )
            result["compiled"]["deterministic_contacts"] = (
                self._collision_pipeline.deterministic
            )
            return result
        import mujoco  # pyright: ignore[reportMissingTypeStubs]

        from mani_skill.sim.newton.capacity import iteration_warning_prints

        cfg = self.cfg
        assert isinstance(cfg, NewtonSimConfig)
        result = super().get_runtime_config()
        opt: Any = self._solver.mjw_model.opt
        data: Any = self._solver.mjw_data
        mj: Any = mujoco
        monitor = self._capacity_monitor
        assert not isinstance(monitor, SteelAdapter)

        def limits(array: Any) -> list[float]:
            values = array.numpy()
            return [float(values.min()), float(values.max())]

        # The Warp model's opt.timestep can hold its construction default until
        # the first step. The timestep passed to step() is self.timestep.
        result.update(
            collision_refresh_hz=cfg.sim_freq
            if cfg.collide_every_substep
            else cfg.control_freq,
            collision_refresh="physics_step"
            if cfg.collide_every_substep
            else "control_step",
            contact_force_sample="last_physics_step",
            compiled={
                "model_device": str(self.model.device),
                "render_device": str(self.model.device)
                if self._viewer is not None
                else None,
                "viewer_active": self._viewer is not None,
                "cuda_graph": self._control_step_graph is not None,
                "capacity_check": self._capacity_monitor is not None,
                "solver_implementation": type(self._solver).__name__,
                "deterministic_contacts": self._collision_pipeline.deterministic,
                "solver": str(mj.mjtSolver(int(opt.solver)).name)
                .removeprefix("mjSOL_")
                .lower(),
                "friction_cone": str(mj.mjtCone(int(opt.cone)).name)
                .removeprefix("mjCONE_")
                .lower(),
                "integrator": self.effective_integrator,
                "solver_iterations": int(opt.iterations),
                "line_search_iterations": int(opt.ls_iterations),
                "iteration_warning_prints": iteration_warning_prints(
                    int(opt.warn_overflow)
                ),
                "mujoco_model_tolerance": float(self._solver.mj_model.opt.tolerance),
                "solver_tolerance_range": limits(opt.tolerance),
                "line_search_tolerance_range": limits(opt.ls_tolerance),
                "warmstart_enabled": not bool(
                    int(opt.disableflags) & int(mj.mjtDisableBit.mjDSBL_WARMSTART)
                ),
                "rigid_contact_capacity_total": int(self._contacts.rigid_contact_max),
                "solver_contact_capacity_total": int(data.naconmax),
                "constraint_rows_per_world": int(data.njmax),
            },
            iteration_flags_since_compile=monitor.iteration_stats()
            if monitor is not None
            else None,
            limitations=[
                "Joint velocity limits are not enforced by SolverMuJoCo.",
                "Material patch radii are not mapped to Newton.",
            ],
        )
        return result

    @property
    def effective_integrator(self) -> str:
        """Read the MuJoCo Warp enum or the fixed integration scheme of Steel."""
        if self._steel is not None:
            return "symplectic_euler"
        import mujoco  # pyright: ignore[reportMissingTypeStubs]

        mj: Any = mujoco
        value = int(self._solver.mjw_model.opt.integrator)
        return str(mj.mjtIntegrator(value).name).removeprefix("mjINT_").lower()

    def control_step(self) -> None:
        """Step the simulation forward by one control step, which contains (sim_freq / control_freq)
        physics steps."""
        self.check_observation_boundary()
        if self._control_step_graph is not None:
            self._inside_control_step = True
            try:
                wp.capture_launch(self._control_step_graph)
            except BaseException:
                self._interrupted_step = True
                raise
            finally:
                self._inside_control_step = False
        else:
            self._control_step()
        self._physics_steps += self.cfg.sim_freq // self.cfg.control_freq
        if (
            self._capacity_monitor is not None
            and self._check_capacity_after_control_step
        ):
            self._capacity_monitor.check()

    def check_capacity(self) -> None:
        """Raise on an overflow when checking is enabled.

        MuJoCo tallies since compilation. Steel tallies since each world reset.

        Call outside CUDA graph capture, after stepping manually or in batches.
        """
        if self._capacity_monitor is not None:
            self._capacity_monitor.check()

    @contextmanager
    def defer_capacity_checks(self) -> Generator[None, None, None]:
        """Keep collecting on device and check at the end of a batch of control steps."""
        check_after_step = self._check_capacity_after_control_step
        self._check_capacity_after_control_step = False
        try:
            yield
            if check_after_step:
                self.check_capacity()
        finally:
            self._check_capacity_after_control_step = check_after_step

    def _control_step(
        self, *, contacts_ready: bool = False, single_tick: bool = False
    ) -> None:
        """Capture-safe interval shared with the split profiler and manual ticks."""
        steps = 1 if single_tick else self.cfg.sim_freq // self.cfg.control_freq
        assert isinstance(self.cfg, (NewtonSimConfig, SteelSimConfig))
        # Keep public substep hooks for instrumented control steps. The outer
        # caller accounts time, including when replaying a CUDA graph.
        advance = self._integrate_tick if single_tick else self.physics_step
        initial = self.state
        self._inside_control_step = True
        try:
            if not contacts_ready:
                self._collision_pipeline.collide(self.state, self._contacts)
            # A failure in the initial collision can be retried. Once a solve
            # starts, buffers and solver history may have changed independently.
            self._interrupted_step = True
            for i in range(steps):
                if i > 0 and self.cfg.collide_every_substep:
                    self._collision_pipeline.collide(self.state, self._contacts)
                advance()
            if steps % 2:
                self._restore_buffer_order()
            self._interrupted_step = False
        finally:
            if self.state is not initial:
                # Restore the physical buffer identities expected by a captured
                # graph. A snapshot or rebuild must restore the contents.
                self.state, self._next_state = self._next_state, self.state
            self._inside_control_step = False

    def _advance_from_contacts(self) -> None:
        """Profile the same control interval with the first collision already timed."""
        self._control_step(contacts_ready=True)

    def _restore_buffer_order(self) -> None:
        # Captured graphs resume from the original state buffer. Copy back
        # after an odd number of swaps, including a single manual step.
        self._next_state.assign(self.state)
        self.state, self._next_state = self._next_state, self.state

    def physics_step(self) -> None:
        """Advance one physics tick, with fresh contacts for a standalone call."""
        if self._inside_control_step:
            self._integrate_tick()
            return
        self.check_observation_boundary()
        self._control_step(single_tick=True)
        self._physics_steps += 1
        if self._check_capacity_after_control_step:
            self.check_capacity()

    def _integrate_tick(self) -> None:
        """Solve using the current contacts. The caller commits the clock."""
        self.state.clear_forces()
        if self._steel is not None:
            self._steel.prepare(self.state)
        if self._viewer is not None:
            self._viewer.apply_forces(self.state)
        monitor = self._capacity_monitor
        self._solver.step(  # pyright: ignore[reportUnknownMemberType]
            state_in=self.state,
            state_out=self._next_state,
            control=self.control,
            contacts=self._contacts,
            dt=self.timestep,
            observables=self._steel.observables
            if self._steel is not None
            else (monitor.observables if monitor is not None else None),
        )
        if monitor is not None:
            monitor.sample()

        self.state, self._next_state = self._next_state, self.state

    def can_physics(self) -> bool:
        """Return whether the Newton physics scaffold can simulate."""
        return self.physics_device is not None
