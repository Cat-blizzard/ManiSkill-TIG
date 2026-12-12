# Provides batched Newton actor state access through Warp kernels.
# pyright: basic, reportIndexIssue=false, reportArgumentType=false
# pyright: reportReturnType=false, reportAttributeAccessIssue=false
# pyright: reportOptionalMemberAccess=false

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import newton
import numpy as np
import warp as wp

from mani_skill.sim.core.builders.actor import ActorBuilder
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.core.types import ArrayLike
from mani_skill.sim.core.utils.worlds import world_indices
from mani_skill.sim.newton.builders.actor import pose_record_to_transform

if TYPE_CHECKING:
    from mani_skill.sim.newton.sim import NewtonSim


@wp.kernel
def _gather_index_kernel(
    indices: wp.array[wp.int32],
    rows: wp.array[wp.int32],
    output: wp.array[wp.int32],
):
    i = wp.tid()
    output[i] = indices[rows[i]]


@wp.kernel
def _gather_pose_kernel(
    body_q: wp.array[wp.transformf],
    body_indices: wp.array[wp.int32],
    output: wp.array[wp.transformf],
):
    index = wp.tid()
    output[index] = body_q[body_indices[index]]


@wp.kernel
def _scatter_pose_kernel(
    body_q: wp.array[wp.transformf],
    body_indices: wp.array[wp.int32],
    values: wp.array[wp.transformf],
    stride: int,
):
    index = wp.tid()
    body_q[body_indices[index]] = values[index * stride]


@wp.kernel
def _gather_linear_velocity_kernel(
    body_qd: wp.array[wp.spatial_vectorf],
    body_indices: wp.array[wp.int32],
    output: wp.array[wp.vec3f],
):
    index = wp.tid()
    output[index] = wp.spatial_top(body_qd[body_indices[index]])


@wp.kernel
def _scatter_linear_velocity_kernel(
    body_qd: wp.array[wp.spatial_vectorf],
    body_indices: wp.array[wp.int32],
    values: wp.array[wp.vec3f],
    stride: int,
):
    index = wp.tid()
    body_index = body_indices[index]
    current = body_qd[body_index]
    value = values[index * stride]
    body_qd[body_index] = wp.spatial_vectorf(
        value[0], value[1], value[2], current[3], current[4], current[5]
    )


@wp.kernel
def _gather_angular_velocity_kernel(
    body_qd: wp.array[wp.spatial_vectorf],
    body_indices: wp.array[wp.int32],
    output: wp.array[wp.vec3f],
):
    index = wp.tid()
    output[index] = wp.spatial_bottom(body_qd[body_indices[index]])


@wp.kernel
def _scatter_angular_velocity_kernel(
    body_qd: wp.array[wp.spatial_vectorf],
    body_indices: wp.array[wp.int32],
    values: wp.array[wp.vec3f],
    stride: int,
):
    index = wp.tid()
    body_index = body_indices[index]
    current = body_qd[body_index]
    value = values[index * stride]
    body_qd[body_index] = wp.spatial_vectorf(
        current[0], current[1], current[2], value[0], value[1], value[2]
    )


@wp.kernel
def _place_static_shapes_kernel(
    shape_transform: wp.array[wp.transformf],
    shape_indices: wp.array2d[wp.int32],
    shape_local: wp.array[wp.transformf],
    rows: wp.array[wp.int32],
    values: wp.array[wp.transformf],
    stride: int,
    static_pose: wp.array[wp.transformf],
):
    index, shape = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    row = rows[index]
    pose = values[index * stride]
    shape_transform[shape_indices[row, shape]] = wp.transform_multiply(
        pose, shape_local[shape]
    )
    if shape == 0:
        static_pose[row] = pose


class NewtonActor:
    """Class to manage an actor in newton simulations."""

    def __init__(
        self,
        sim: NewtonSim,
        actor_model_builder: newton.ModelBuilder,
        builder: ActorBuilder,
        body_index: int,
    ) -> None:
        """Create a binding from a template-scene body index.

        Args:
            sim: Newton simulation that owns the actor data.
            actor_model_builder: The newton model builder for the actor.
            builder: The ActorBuilder for the actor.
            body_index: Body index in the unreplicated scene model builder.
        """
        self.sim = sim
        self._mb: newton.ModelBuilder | None = actor_model_builder
        """The newton model builder for the actor."""
        self.builder = builder
        """The ActorBuilder for the actor."""
        self._name = builder.name
        self._initial_pose = builder.initial_pose
        self.body_index = body_index
        self.is_static = builder.body_type == "static"
        """Whether the actor's shapes are attached to the world."""
        self.is_shared = builder.shared_static
        self.worlds = None if builder.scene_idxs is None else tuple(builder.scene_idxs)
        self.collision_bits: dict[int, tuple[int, int]] = {}
        """Collision type and affinity of every shape with non-default masks, by shape
        index in :attr:`mb`."""
        self._body_indices: wp.array[wp.int32]
        self._articulation_indices: wp.array[wp.int32] | None = None
        self._shape_local = (
            list(actor_model_builder.shape_transform) if self.is_static else []
        )
        """Poses of a static actor's shapes relative to the actor frame."""
        self._static_pose: wp.array[wp.transformf]
        self._shape_indices: wp.array2d[wp.int32]
        self._shape_local_array: wp.array[wp.transformf]
        if self.is_static:
            # A static actor owns no body, so its shapes are attached to the world and
            # their transforms are world poses: place them at the actor's initial pose.
            origin = pose_record_to_transform(builder.initial_pose)
            actor_model_builder.shape_transform = [
                wp.transform_multiply(origin, local) for local in self._shape_local
            ]

    @property
    def mb(self) -> newton.ModelBuilder:
        """Return the actor template while its owning scene remains open."""
        if self._mb is None:
            raise RuntimeError("actor belongs to a closed simulation")
        return self._mb

    def release_template(self) -> None:
        """Drop the scene's template reference even if a caller retains the actor."""
        self._mb = None

    def set_body_indices(self, body_indices: wp.array[wp.int32]) -> None:
        """Bind the actor to its packed body indices after scene compilation.

        Args:
            body_indices: One body index for every replicated environment.
        """
        self._body_indices = body_indices

    def static_shape_indices(self) -> tuple[int, ...]:
        """Return this static actor's compiled Newton shape IDs for adapter binding.

        The IDs have no meaning across scene rebuilds. The copy does not
        expose the writable buffer used for indexed pose updates.
        """
        if (
            self._mb is None
            or not self.is_static
            or not hasattr(self, "_shape_indices")
        ):
            raise RuntimeError("expected a compiled static actor")
        return tuple(int(i) for i in self._shape_indices.numpy().ravel())

    @property
    def body_indices(self) -> wp.array[wp.int32]:
        """Global Newton body indices of the replicated actor."""
        return self._body_indices

    def set_articulation_indices(
        self, articulation_indices: wp.array[wp.int32]
    ) -> None:
        """Bind the actor to the Newton articulation of its free joint in every environment.

        Args:
            articulation_indices: One articulation index for every body of the actor.
        """
        self._articulation_indices = articulation_indices

    def bind_static(
        self, shape_indices: np.ndarray[Any, Any], device: wp.Device | str | None
    ) -> None:
        """Bind a static actor to its compiled shapes after scene compilation.

        Args:
            shape_indices: Global shape index of every actor shape in every copy of the
                actor, shape ``(copies, shapes)``. There is one row per selected
                world, or one row for a shared actor.
            device: Device of the Newton model.
        """
        indices = np.ascontiguousarray(shape_indices, dtype=np.int32)
        copies = indices.shape[0]
        self._shape_indices = wp.array(indices, dtype=wp.int32, device=device)
        self._shape_local_array = wp.array(
            self._shape_local, dtype=wp.transformf, device=device
        )
        origin = self._initial_pose
        initial = np.array([*origin.position, *origin.orientation], dtype=np.float32)
        self._static_pose = wp.array(
            np.tile(initial, (copies, 1)), dtype=wp.transformf, device=device
        )

    @property
    def num_copies(self) -> int:
        """Number of selected worlds, or one for a shared static actor."""
        if self.is_static:
            return len(self._static_pose)
        return len(self._body_indices)

    def _rows(self, env_idx: ArrayLike | None, device: wp.Device) -> wp.array[wp.int32]:
        """Return the selected copies of the actor as row indices on a device.

        Raises:
            ValueError: If an index is outside the actor's copies.
        """
        count = self.num_copies
        if env_idx is None:
            ids = np.arange(count, dtype=np.int64)
        else:
            ids = world_indices(env_idx, self.sim.num_envs)
            if self.is_shared and ids.size:
                # The global shape has one pose. Its sole buffer row is not world 0.
                if ids.size != self.sim.num_envs:
                    raise ValueError(
                        f"shared static actor {self._name!r} cannot move in a subset of worlds; "
                        "use build_static() for per-world poses"
                    )
                ids = np.zeros(1, dtype=np.int64)
            if self.worlds is not None:
                local_row = {world: row for row, world in enumerate(self.worlds)}
                try:
                    ids = np.array([local_row[int(i)] for i in ids], dtype=np.int64)
                except KeyError as error:
                    raise ValueError(
                        f"actor {self._name!r} absent in world {error.args[0]}"
                    ) from None
            if ids.size and (ids.min() < 0 or ids.max() >= count):
                raise ValueError(
                    f"env_idx out of range for actor {self._name!r} with {count} copies"
                )
        return wp.array(ids.astype(np.int32), dtype=wp.int32, device=device)

    def _require_dynamic(self, name: str) -> None:
        """Reject a velocity write to a static actor.

        Raises:
            TypeError: If the actor is static.
        """
        if self.is_static:
            raise TypeError(
                f"actor {self._name!r} is static and has no {name}; build it as "
                "kinematic to move it with a velocity"
            )

    def _prepare_values(
        self, values: wp.array, device: wp.Device, name: str, count: int | None = None
    ) -> tuple[wp.array, int]:
        """Move per-environment values to the state device and choose their read stride.

        Args:
            values: One value per environment, or a single value for all environments.
            device: Device of the Newton state that is written.
            name: Name of the written quantity, used in error messages.
            count: Number of written environments (default: all of them).

        Returns:
            The values on ``device`` and the stride (1, or 0 to broadcast one value).

        Raises:
            ValueError: If the number of values is neither 1 nor the number of environments.
        """
        if count is None:
            count = self.num_copies
        if len(values) not in (1, count):
            raise ValueError(
                f"{name} for actor {self._name!r} has {len(values)} entries; "
                f"expected 1 or {count}"
            )
        if values.device != device:
            values = values.to(device)
        stride = 1 if len(values) == count else 0
        return values, stride

    def _selected_indices(
        self, indices: wp.array[wp.int32], rows: wp.array[wp.int32] | None
    ) -> wp.array[wp.int32]:
        if rows is None:
            return indices
        selected = wp.empty(len(rows), dtype=wp.int32, device=indices.device)
        if len(rows):
            wp.launch(
                _gather_index_kernel,
                dim=len(rows),
                inputs=[indices, rows, selected],
                device=indices.device,
            )
        return selected

    def _sync_joint_coordinates(self, rows: wp.array[wp.int32] | None = None) -> None:
        """Recompute generalized joint coordinates from the edited body state.

        Solvers such as MuJoCo integrate ``joint_q`` / ``joint_qd`` and overwrite
        ``body_q`` / ``body_qd`` from them, so a body-state edit alone would be undone
        by the next physics step.
        """
        state = self.sim.state
        if state.joint_q is None or state.joint_qd is None:
            return
        indices = self._articulation_indices
        if indices is not None:
            indices = self._selected_indices(indices, rows)
            if len(indices) == 0:
                return
        # Only this actor's joints are recovered, so articulations elsewhere in the scene
        # keep their joint coordinates exactly.
        newton.eval_ik(
            self.sim.model, state, state.joint_q, state.joint_qd, indices=indices
        )

    @property
    def pose(self) -> Pose:
        """Gather and return the actor pose for every environment.

        A static actor returns one pose for each selected world in builder order.
        A shared static actor returns a single global pose.
        """
        if self.is_static:
            pose = wp.clone(self._static_pose)
            return Pose.create(pose, device=pose.device, copy=False)
        output = wp.empty(
            len(self._body_indices),
            dtype=wp.transformf,
            device=self.sim.state.body_q.device,
        )
        wp.launch(
            _gather_pose_kernel,
            dim=len(self._body_indices),
            inputs=[self.sim.state.body_q, self._body_indices],
            outputs=[output],
            device=output.device,
        )
        return Pose.create(output, device=output.device, copy=False)

    @pose.setter
    def pose(self, value: Pose) -> None:
        """Scatter batched actor poses into Newton's rigid-body state.

        A pose with a single entry is applied to every environment.
        """
        self.set_pose(value)

    def set_pose(self, value: Pose, env_idx: ArrayLike | None = None) -> None:
        """Set the actor pose in the selected environments.

        A dynamic or kinematic actor's body is moved in the simulation state. A static
        actor is teleported: its shapes are moved in the model and the solver is
        notified, so objects resting on it do not move with it. Contacts use the new
        pose from the next control step on. Do this outside a captured CUDA graph, for
        example when resetting.

        Args:
            value: One pose per selected environment, or a single pose for all of them.
            env_idx: Environments to write (default: all).
        """
        device = self.sim.state.body_q.device
        rows = self._rows(env_idx, device)
        values, stride = self._prepare_values(
            value.raw_pose, device, "pose", count=len(rows)
        )
        if len(rows) == 0:
            return
        if self.is_static:
            if not len(self._shape_local_array):
                wp.launch(
                    _scatter_pose_kernel,
                    dim=len(rows),
                    inputs=[self._static_pose, rows, values, stride],
                    device=device,
                )
            else:
                wp.launch(
                    _place_static_shapes_kernel,
                    dim=(len(rows), len(self._shape_local_array)),
                    inputs=[
                        self.sim.model.shape_transform,
                        self._shape_indices,
                        self._shape_local_array,
                        rows,
                        values,
                        stride,
                    ],
                    outputs=[self._static_pose],
                    device=device,
                )
                self.sim.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
            return
        selected = rows if env_idx is not None else None
        bodies = self._selected_indices(self._body_indices, selected)
        wp.launch(
            _scatter_pose_kernel,
            dim=len(bodies),
            inputs=[self.sim.state.body_q, bodies, values, stride],
            device=device,
        )
        self._sync_joint_coordinates(selected)

    @property
    def linear_velocity(self) -> wp.array[wp.vec3f]:
        """Gather linear velocity for every environment (zero for a static actor)."""
        if self.is_static:
            return wp.zeros(
                self.num_copies, dtype=wp.vec3f, device=self.sim.state.body_qd.device
            )
        output = wp.empty(
            len(self._body_indices),
            dtype=wp.vec3f,
            device=self.sim.state.body_qd.device,
        )
        wp.launch(
            _gather_linear_velocity_kernel,
            dim=len(self._body_indices),
            inputs=[self.sim.state.body_qd, self._body_indices],
            outputs=[output],
            device=output.device,
        )
        return output

    @linear_velocity.setter
    def linear_velocity(self, value: wp.array[wp.vec3f]) -> None:
        """Scatter batched linear velocity into Newton's rigid-body state.

        A single velocity is applied to every environment.

        Raises:
            TypeError: If the actor is static.
        """
        self.set_linear_velocity(value)

    def set_linear_velocity(
        self, value: wp.array[wp.vec3f], env_idx: ArrayLike | None = None
    ) -> None:
        """Write linear velocity to the selected copies."""
        self._require_dynamic("linear velocity")
        device = self.sim.state.body_qd.device
        rows = self._rows(env_idx, device) if env_idx is not None else None
        bodies = self._selected_indices(self._body_indices, rows)
        values, stride = self._prepare_values(
            value, device, "linear_velocity", count=len(bodies)
        )
        if len(bodies):
            wp.launch(
                _scatter_linear_velocity_kernel,
                dim=len(bodies),
                inputs=[self.sim.state.body_qd, bodies, values, stride],
                device=device,
            )
            self._sync_joint_coordinates(rows)

    @property
    def angular_velocity(self) -> wp.array[wp.vec3f]:
        """Gather angular velocity for every environment (zero for a static actor)."""
        if self.is_static:
            return wp.zeros(
                self.num_copies, dtype=wp.vec3f, device=self.sim.state.body_qd.device
            )
        output = wp.empty(
            len(self._body_indices),
            dtype=wp.vec3f,
            device=self.sim.state.body_qd.device,
        )
        wp.launch(
            _gather_angular_velocity_kernel,
            dim=len(self._body_indices),
            inputs=[self.sim.state.body_qd, self._body_indices],
            outputs=[output],
            device=output.device,
        )
        return output

    @angular_velocity.setter
    def angular_velocity(self, value: wp.array[wp.vec3f]) -> None:
        """Scatter batched angular velocity into Newton's rigid-body state.

        A single velocity is applied to every environment.

        Raises:
            TypeError: If the actor is static.
        """
        self.set_angular_velocity(value)

    def set_angular_velocity(
        self, value: wp.array[wp.vec3f], env_idx: ArrayLike | None = None
    ) -> None:
        """Write angular velocity to the selected copies."""
        self._require_dynamic("angular velocity")
        device = self.sim.state.body_qd.device
        rows = self._rows(env_idx, device) if env_idx is not None else None
        bodies = self._selected_indices(self._body_indices, rows)
        values, stride = self._prepare_values(
            value, device, "angular_velocity", count=len(bodies)
        )
        if len(bodies):
            wp.launch(
                _scatter_angular_velocity_kernel,
                dim=len(bodies),
                inputs=[self.sim.state.body_qd, bodies, values, stride],
                device=device,
            )
            self._sync_joint_coordinates(rows)
