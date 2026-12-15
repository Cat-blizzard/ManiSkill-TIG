# Provides batched Newton articulation, link and joint access through Warp kernels.
# pyright: basic, reportIndexIssue=false, reportArgumentType=false
# pyright: reportReturnType=false, reportAttributeAccessIssue=false
# pyright: reportOptionalMemberAccess=false, reportCallIssue=false

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import newton
import numpy as np
import warp as wp

from mani_skill.sim.core.builders.records import DriveMode, PoseRecord
from mani_skill.sim.core.entities.articulation import ArticulationAPI
from mani_skill.sim.core.entities.articulation_joint import (
    ArticulationJoint,
    JointType,
    ValuesLike,
)
from mani_skill.sim.core.entities.link import Link
from mani_skill.sim.core.pose import Pose
from mani_skill.sim.core.types import ArrayLike
from mani_skill.sim.core.utils.worlds import world_indices
from mani_skill.sim.newton.builders.articulation import CompiledArticulation

if TYPE_CHECKING:
    from mani_skill.sim.core.builders.articulation import ArticulationBuilder
    from mani_skill.sim.newton.sim import NewtonSim


# ---------------------------------------------------------------------------- #
# Kernels. Index tables have one row per environment.
# ---------------------------------------------------------------------------- #
@wp.kernel
def _gather_columns_kernel(
    source: wp.array[wp.float32],
    indices: wp.array2d[wp.int32],
    columns: wp.array[wp.int32],
    output: wp.array2d[wp.float32],
):
    env, column = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    output[env, column] = source[indices[env, columns[column]]]


@wp.kernel
def _scatter_columns_kernel(
    target: wp.array[wp.float32],
    indices: wp.array2d[wp.int32],
    columns: wp.array[wp.int32],
    env_ids: wp.array[wp.int32],
    values: wp.array2d[wp.float32],
    row_stride: int,
):
    row, column = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    target[indices[env_ids[row], columns[column]]] = values[row * row_stride, column]


@wp.kernel
def _gather_limits_kernel(
    lower: wp.array[wp.float32],
    upper: wp.array[wp.float32],
    indices: wp.array2d[wp.int32],
    output: wp.array3d[wp.float32],
):
    env, column = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    index = indices[env, column]
    output[env, column, 0] = lower[index]
    output[env, column, 1] = upper[index]


@wp.kernel
def _scatter_limits_kernel(
    lower: wp.array[wp.float32],
    upper: wp.array[wp.float32],
    indices: wp.array2d[wp.int32],
    column: int,
    env_ids: wp.array[wp.int32],
    values: wp.array2d[wp.float32],
    row_stride: int,
):
    row = wp.tid()
    index = indices[env_ids[row], column]
    lower[index] = values[row * row_stride, 0]
    upper[index] = values[row * row_stride, 1]


@wp.kernel
def _gather_transforms_kernel(
    source: wp.array[wp.transformf],
    indices: wp.array2d[wp.int32],
    column: int,
    output: wp.array[wp.transformf],
):
    env = wp.tid()
    output[env] = source[indices[env, column]]


@wp.kernel
def _scatter_transforms_kernel(
    target: wp.array[wp.transformf],
    indices: wp.array2d[wp.int32],
    column: int,
    env_ids: wp.array[wp.int32],
    values: wp.array[wp.transformf],
    row_stride: int,
):
    row = wp.tid()
    target[indices[env_ids[row], column]] = values[row * row_stride]


@wp.kernel
def _gather_free_pose_kernel(
    joint_q: wp.array[wp.float32],
    coords: wp.array2d[wp.int32],
    column: int,
    output: wp.array[wp.transformf],
):
    env = wp.tid()
    c = coords[env, column]
    output[env] = wp.transformf(
        wp.vec3f(joint_q[c], joint_q[c + 1], joint_q[c + 2]),
        wp.quatf(joint_q[c + 3], joint_q[c + 4], joint_q[c + 5], joint_q[c + 6]),
    )


@wp.kernel
def _scatter_free_pose_kernel(
    joint_q: wp.array[wp.float32],
    coords: wp.array2d[wp.int32],
    column: int,
    env_ids: wp.array[wp.int32],
    values: wp.array[wp.transformf],
    row_stride: int,
):
    row = wp.tid()
    c = coords[env_ids[row], column]
    pose = values[row * row_stride]
    p = wp.transform_get_translation(pose)
    q = wp.normalize(wp.transform_get_rotation(pose))
    joint_q[c] = p[0]
    joint_q[c + 1] = p[1]
    joint_q[c + 2] = p[2]
    joint_q[c + 3] = q[0]
    joint_q[c + 4] = q[1]
    joint_q[c + 5] = q[2]
    joint_q[c + 6] = q[3]


@wp.kernel
def _gather_vec3_kernel(
    source: wp.array[wp.float32],
    starts: wp.array2d[wp.int32],
    column: int,
    offset: int,
    output: wp.array[wp.vec3f],
):
    env = wp.tid()
    s = starts[env, column] + offset
    output[env] = wp.vec3f(source[s], source[s + 1], source[s + 2])


@wp.kernel
def _scatter_vec3_kernel(
    target: wp.array[wp.float32],
    starts: wp.array2d[wp.int32],
    column: int,
    offset: int,
    env_ids: wp.array[wp.int32],
    values: wp.array[wp.vec3f],
    row_stride: int,
):
    row = wp.tid()
    s = starts[env_ids[row], column] + offset
    value = values[row * row_stride]
    target[s] = value[0]
    target[s + 1] = value[1]
    target[s + 2] = value[2]


@wp.kernel
def _gather_body_vec3_kernel(
    body_qd: wp.array[wp.spatial_vectorf],
    bodies: wp.array2d[wp.int32],
    column: int,
    angular: int,
    output: wp.array[wp.vec3f],
):
    env = wp.tid()
    twist = body_qd[bodies[env, column]]
    if angular == 0:
        output[env] = wp.spatial_top(twist)
    else:
        output[env] = wp.spatial_bottom(twist)


@wp.kernel
def _select_kernel(
    source: wp.array[wp.int32],
    env_ids: wp.array[wp.int32],
    output: wp.array[wp.int32],
):
    row = wp.tid()
    output[row] = source[env_ids[row]]


# ---------------------------------------------------------------------------- #
# Input coercion
# ---------------------------------------------------------------------------- #
def _as_rows(
    values: ArrayLike | float, width: int, device: wp.Device, name: str
) -> wp.array2d[wp.float32]:
    """Convert values into float32 rows of a given width on a device.

    A scalar or a single row is returned as one row. With ``width == 1`` a flat array
    holds one value per row.

    Raises:
        ValueError: If the values cannot be read as rows of ``width`` values.
    """
    if isinstance(values, wp.array):
        array = cast(wp.array, values)
        if array.dtype == wp.float32 and array.ndim == 2 and array.shape[1] == width:
            return array if array.device == device else array.to(device)
        data = np.asarray(array.numpy(), dtype=np.float32)
    else:
        data = np.asarray(values, dtype=np.float32)
    if data.ndim == 0:
        data = np.full((1, width), float(data), dtype=np.float32)
    elif data.ndim == 1:
        data = data.reshape(-1, 1) if width == 1 else data.reshape(1, -1)
    if data.ndim != 2 or data.shape[1] != width:
        raise ValueError(
            f"{name} must have {width} values per environment; got shape {data.shape}"
        )
    return wp.array(np.ascontiguousarray(data), dtype=wp.float32, device=device)


def _as_transforms(pose: Pose, device: wp.Device) -> wp.array[wp.transformf]:
    """Return a pose batch as transforms on a device."""
    raw = pose.raw_pose
    return raw if raw.device == device else raw.to(device)


def _as_vec3(values: ArrayLike, device: wp.Device, name: str) -> wp.array[wp.vec3f]:
    """Return values as vec3 rows on a device."""
    rows = _as_rows(values, 3, device, name)
    return wp.array(rows.numpy(), dtype=wp.vec3f, device=device)


# ---------------------------------------------------------------------------- #
# Entities
# ---------------------------------------------------------------------------- #
class NewtonArticulation(ArticulationAPI):
    """One articulation in every parallel Newton world.

    Consistency rules:

    - State edits (qpos, qvel, floating root pose and velocity) write ``state.joint_q``
      and ``state.joint_qd`` and then run forward kinematics on the edited articulations,
      so link poses are correct immediately. The MuJoCo solver starts every step from
      the joint coordinates.
    - Model edits (gains, limits, force limits, friction, armature, a fixed root pose)
      write ``model`` arrays in place and notify the solver.
    - Target and force edits only write ``control`` arrays.
    - Mimic joints stay in qpos as their own entries. They are equality constraints, so
      qpos values that break the mimic relation are pulled back over the next steps;
      write consistent values (such as equal Panda finger positions).

    Every write happens in place, so a captured CUDA graph sees new values.
    """

    def __init__(
        self,
        sim: NewtonSim,
        builder: ArticulationBuilder,
        compiled: CompiledArticulation,
    ) -> None:
        """Create an articulation bound to its compiled template layout.

        Args:
            sim: Newton simulation that owns the articulation data.
            builder: Backend-neutral description of the articulation.
            compiled: Template-local layout from the Newton compiler.
        """
        self.sim = sim
        self.builder = builder
        self.name = builder.name
        self.compiled = compiled
        self._links = [
            NewtonLink(self, index, name, parent)
            for index, (name, parent) in enumerate(
                zip(compiled.link_names, compiled.link_parents)
            )
        ]
        self._joints = [
            NewtonArticulationJoint(self, index)
            for index in range(len(compiled.joints))
        ]
        self.link_joint_indices: list[list[int]] = [[] for _ in compiled.link_names]
        """Indices of the joints into every link."""
        for index, joint in enumerate(compiled.joints):
            self.link_joint_indices[joint.link].append(index)
        self._bound = False
        # Global index tables, filled by bind().
        self._link_bodies: wp.array2d[wp.int32]
        self._joint_indices: wp.array2d[wp.int32]
        self._coords: wp.array2d[wp.int32]
        self._dofs: wp.array2d[wp.int32]
        self._root_coord: wp.array2d[wp.int32]
        self._root_dof: wp.array2d[wp.int32]
        self._articulations: wp.array[wp.int32]
        self._all_envs: wp.array[wp.int32]
        self._all_columns: wp.array[wp.int32]
        self._column_cache: dict[tuple[str, ...], wp.array[wp.int32]] = {}

    # ------------------------------------------------------------------------ #
    # Compilation
    # ------------------------------------------------------------------------ #
    @property
    def mb(self) -> newton.ModelBuilder:
        """Return the live template, which owns references to mesh storage."""
        model_builder = self.compiled.model_builder
        if model_builder is None:
            raise RuntimeError("articulation belongs to a closed simulation")
        return model_builder

    def release_template(self) -> None:
        """Detach mesh storage from the joint and link reference cycle on close."""
        self._bound = False
        self.compiled.model_builder = None

    def bind(
        self,
        link_bodies: np.ndarray,
        joint_indices: np.ndarray,
        coords: np.ndarray,
        dofs: np.ndarray,
        articulations: np.ndarray,
        device: wp.Device | str,
    ) -> None:
        """Bind the articulation to its global Newton indices after scene compilation.

        Args:
            link_bodies: Body index of every link, shape ``(N, links)``.
            joint_indices: Newton joint index of every joint, shape ``(N, joints)``. The
                axes of a multi-axis joint share an index.
            coords: First coordinate of every active joint, shape ``(N, dof)``.
            dofs: First DOF of every active joint, shape ``(N, dof)``.
            articulations: Articulation index in every environment, shape ``(N,)``.
            device: Device of the Newton model.
        """
        root = self.compiled.joints[0]
        num_envs = len(articulations)
        model = self.sim.model
        joint_q_start = model.joint_q_start.numpy()
        joint_qd_start = model.joint_qd_start.numpy()
        root_joints = joint_indices[:, 0]

        def table(values: np.ndarray) -> wp.array2d[wp.int32]:
            data = np.ascontiguousarray(values, dtype=np.int32).reshape(num_envs, -1)
            return wp.array(data, dtype=wp.int32, device=device)

        self._link_bodies = table(link_bodies)
        self._joint_indices = table(joint_indices)
        self._coords = table(coords)
        self._dofs = table(dofs)
        self._root_coord = table(joint_q_start[root_joints])
        self._root_dof = table(joint_qd_start[root_joints])
        self._articulations = wp.array(
            np.asarray(articulations, dtype=np.int32), dtype=wp.int32, device=device
        )
        self._all_envs = wp.array(
            np.arange(num_envs, dtype=np.int32), dtype=wp.int32, device=device
        )
        self._all_columns = wp.array(
            np.arange(self.dof, dtype=np.int32), dtype=wp.int32, device=device
        )
        assert root.type in ("fixed", "free")
        self._bound = True

    def _require_bound(self) -> None:
        if not self._bound:
            if self.compiled.model_builder is None:
                raise RuntimeError("articulation belongs to a closed simulation")
            raise RuntimeError(
                f"articulation {self.name!r} is not compiled yet; compile the scene first"
            )

    @property
    def _state(self) -> newton.State:
        self._require_bound()
        return self.sim.state

    @property
    def _model(self) -> newton.Model:
        self._require_bound()
        return self.sim.model

    @property
    def _control(self) -> newton.Control:
        self._require_bound()
        return self.sim.control

    @property
    def num_envs(self) -> int:
        """Number of environments the articulation exists in."""
        self._require_bound()
        return len(self._articulations)

    @property
    def device(self) -> wp.Device:
        """Device of the Newton model."""
        return self._model.device

    # ------------------------------------------------------------------------ #
    # Structure
    # ------------------------------------------------------------------------ #
    @property
    def links(self) -> Sequence[NewtonLink]:
        return self._links

    @property
    def joints(self) -> Sequence[NewtonArticulationJoint]:
        return self._joints

    @property
    def fixed_root_link(self) -> bool:
        return self.compiled.fixed_root_link

    @property
    def link_body_indices(self) -> wp.array2d[wp.int32]:
        """Global body index of every link, shape ``(N, links)``."""
        self._require_bound()
        return self._link_bodies

    @property
    def articulation_indices(self) -> wp.array[wp.int32]:
        """Global Newton articulation index in every environment."""
        self._require_bound()
        return self._articulations

    # ------------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------------ #
    def _env_ids(self, env_idx: ArrayLike | None) -> wp.array[wp.int32]:
        """Return selected environment indices on the model device."""
        self._require_bound()
        if env_idx is None:
            return self._all_envs
        ids = world_indices(env_idx, self.num_envs)
        return wp.array(ids.astype(np.int32), dtype=wp.int32, device=self.device)

    def _columns(self, joints: Sequence[str] | None) -> wp.array[wp.int32]:
        """Return the qpos columns of named active joints (default: all).

        The arrays are cached by joint names, so a controller that writes the same
        joints every step does not allocate.
        """
        self._require_bound()
        if joints is None:
            return self._all_columns
        key = tuple(joints)
        cached = self._column_cache.get(key)
        if cached is not None:
            return cached
        columns: list[int] = []
        by_name = {joint.name: joint for joint in self._joints}
        for name in joints:
            joint = by_name.get(name)
            if joint is None or joint.active_index is None:
                raise ValueError(f"{name!r} is not an active joint of {self.name!r}")
            columns.append(joint.active_index)
        array = wp.array(
            np.asarray(columns, dtype=np.int32), dtype=wp.int32, device=self.device
        )
        self._column_cache[key] = array
        return array

    def _row_stride(self, rows: int, selected: int, name: str) -> int:
        """Return 1 for one row per selected environment and 0 to broadcast one row."""
        if rows == selected:
            return 1
        if rows == 1:
            return 0
        raise ValueError(
            f"{name} for articulation {self.name!r} has {rows} rows; expected 1 or {selected}"
        )

    def _gather(
        self,
        source: wp.array,
        indices: wp.array2d[wp.int32],
        columns: wp.array[wp.int32],
    ) -> wp.array2d[wp.float32]:
        output = wp.empty(
            (self.num_envs, len(columns)), dtype=wp.float32, device=self.device
        )
        if len(columns):
            wp.launch(
                _gather_columns_kernel,
                dim=output.shape,
                inputs=[source, indices, columns],
                outputs=[output],
                device=self.device,
            )
        return output

    def _scatter(
        self,
        target: wp.array,
        indices: wp.array2d[wp.int32],
        columns: wp.array[wp.int32],
        values: ArrayLike | float,
        env_idx: ArrayLike | None,
        name: str,
    ) -> wp.array[wp.int32]:
        env_ids = self._env_ids(env_idx)
        rows = _as_rows(values, len(columns), self.device, name)
        stride = self._row_stride(rows.shape[0], len(env_ids), name)
        if len(env_ids) and len(columns):
            wp.launch(
                _scatter_columns_kernel,
                dim=(len(env_ids), len(columns)),
                inputs=[target, indices, columns, env_ids, rows, stride],
                device=self.device,
            )
        return env_ids

    def _forward_kinematics(self, env_ids: wp.array[wp.int32]) -> None:
        """Recompute link poses and velocities of the selected environments."""
        if len(env_ids) == 0:
            return
        if env_ids is self._all_envs:
            articulations = self._articulations
        else:
            articulations = wp.empty(len(env_ids), dtype=wp.int32, device=self.device)
            wp.launch(
                _select_kernel,
                dim=len(env_ids),
                inputs=[self._articulations, env_ids],
                outputs=[articulations],
                device=self.device,
            )
        state = self._state
        newton.eval_fk(
            self._model, state.joint_q, state.joint_qd, state, indices=articulations
        )

    # ------------------------------------------------------------------------ #
    # State, targets and forces
    # ------------------------------------------------------------------------ #
    def get_qpos(self) -> wp.array[Any]:
        return self._gather(self._state.joint_q, self._coords, self._all_columns)

    def set_qpos(self, values: ArrayLike, env_idx: ArrayLike | None = None) -> None:
        self._set_state_columns(
            self._state.joint_q, self._coords, None, values, env_idx, "qpos"
        )

    def get_qvel(self) -> wp.array[Any]:
        return self._gather(self._state.joint_qd, self._dofs, self._all_columns)

    def set_qvel(self, values: ArrayLike, env_idx: ArrayLike | None = None) -> None:
        self._set_state_columns(
            self._state.joint_qd, self._dofs, None, values, env_idx, "qvel"
        )

    def _set_state_columns(
        self,
        target: wp.array,
        indices: wp.array2d[wp.int32],
        joints: Sequence[str] | None,
        values: ArrayLike | float,
        env_idx: ArrayLike | None,
        name: str,
    ) -> None:
        env_ids = self._scatter(
            target, indices, self._columns(joints), values, env_idx, name
        )
        self._forward_kinematics(env_ids)

    def get_qf(self) -> wp.array[Any]:
        return self._gather(self._control.joint_f, self._dofs, self._all_columns)

    def set_qf(self, values: ArrayLike, env_idx: ArrayLike | None = None) -> None:
        self._scatter(
            self._control.joint_f, self._dofs, self._all_columns, values, env_idx, "qf"
        )

    def get_qlimits(self) -> wp.array[Any]:
        model = self._model
        output = wp.empty(
            (self.num_envs, self.dof, 2), dtype=wp.float32, device=self.device
        )
        if self.dof:
            wp.launch(
                _gather_limits_kernel,
                dim=(self.num_envs, self.dof),
                inputs=[model.joint_limit_lower, model.joint_limit_upper, self._dofs],
                outputs=[output],
                device=self.device,
            )
        return output

    def get_drive_targets(self, joints: Sequence[str] | None = None) -> wp.array[Any]:
        return self._gather(
            self._control.joint_target_q, self._coords, self._columns(joints)
        )

    def set_joint_drive_targets(
        self,
        targets: ArrayLike,
        joints: Sequence[str] | None = None,
        env_idx: ArrayLike | None = None,
    ) -> None:
        self._scatter(
            self._control.joint_target_q,
            self._coords,
            self._columns(joints),
            targets,
            env_idx,
            "drive targets",
        )

    def get_drive_velocities(
        self, joints: Sequence[str] | None = None
    ) -> wp.array[Any]:
        return self._gather(
            self._control.joint_target_qd, self._dofs, self._columns(joints)
        )

    def set_joint_drive_velocity_targets(
        self,
        targets: ArrayLike,
        joints: Sequence[str] | None = None,
        env_idx: ArrayLike | None = None,
    ) -> None:
        names = (
            [joint.name for joint in self.active_joints]
            if joints is None
            else list(joints)
        )
        for name in names:
            joint = self.joints_map.get(name)
            if joint is not None and joint.drive_mode not in (
                "velocity",
                "position_velocity",
            ):
                raise ValueError(
                    f"joint {name!r} has drive mode {joint.drive_mode!r}; velocity targets "
                    "need the 'velocity' or 'position_velocity' mode, chosen at build time"
                )
        self._scatter(
            self._control.joint_target_qd,
            self._dofs,
            self._columns(joints),
            targets,
            env_idx,
            "drive velocity targets",
        )

    # ------------------------------------------------------------------------ #
    # Root
    # ------------------------------------------------------------------------ #
    def get_root_pose(self) -> Pose:
        self._require_bound()
        output = wp.empty(self.num_envs, dtype=wp.transformf, device=self.device)
        if self.fixed_root_link:
            wp.launch(
                _gather_transforms_kernel,
                dim=self.num_envs,
                inputs=[self._model.joint_X_p, self._joint_indices, 0],
                outputs=[output],
                device=self.device,
            )
        else:
            wp.launch(
                _gather_free_pose_kernel,
                dim=self.num_envs,
                inputs=[self._state.joint_q, self._root_coord, 0],
                outputs=[output],
                device=self.device,
            )
        return Pose.create(output, device=self.device, copy=False)

    def set_root_pose(self, pose: Pose, env_idx: ArrayLike | None = None) -> None:
        env_ids = self._env_ids(env_idx)
        values = _as_transforms(pose, self.device)
        stride = self._row_stride(len(values), len(env_ids), "root pose")
        if len(env_ids) == 0:
            return
        if self.fixed_root_link:
            wp.launch(
                _scatter_transforms_kernel,
                dim=len(env_ids),
                inputs=[
                    self._model.joint_X_p,
                    self._joint_indices,
                    0,
                    env_ids,
                    values,
                    stride,
                ],
                device=self.device,
            )
            self.sim.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
        else:
            wp.launch(
                _scatter_free_pose_kernel,
                dim=len(env_ids),
                inputs=[
                    self._state.joint_q,
                    self._root_coord,
                    0,
                    env_ids,
                    values,
                    stride,
                ],
                device=self.device,
            )
        self._forward_kinematics(env_ids)

    def _get_root_velocity(self, angular: bool) -> wp.array[wp.vec3f]:
        self._require_bound()
        output = wp.empty(self.num_envs, dtype=wp.vec3f, device=self.device)
        wp.launch(
            _gather_body_vec3_kernel,
            dim=self.num_envs,
            inputs=[self._state.body_qd, self._link_bodies, 0, int(angular)],
            outputs=[output],
            device=self.device,
        )
        return output

    def _set_root_velocity(
        self, values: ArrayLike, env_idx: ArrayLike | None, angular: bool
    ) -> None:
        if self.fixed_root_link:
            raise ValueError(
                f"articulation {self.name!r} has a fixed root, which cannot have a velocity"
            )
        env_ids = self._env_ids(env_idx)
        name = "root angular velocity" if angular else "root linear velocity"
        vectors = _as_vec3(values, self.device, name)
        stride = self._row_stride(len(vectors), len(env_ids), name)
        if len(env_ids) == 0:
            return
        # A floating root's joint velocity is (v_com_world, omega_world).
        wp.launch(
            _scatter_vec3_kernel,
            dim=len(env_ids),
            inputs=[
                self._state.joint_qd,
                self._root_dof,
                0,
                3 if angular else 0,
                env_ids,
                vectors,
                stride,
            ],
            device=self.device,
        )
        self._forward_kinematics(env_ids)

    def get_root_linear_velocity(self) -> wp.array[wp.vec3f]:
        return self._get_root_velocity(angular=False)

    def set_root_linear_velocity(
        self, values: ArrayLike, env_idx: ArrayLike | None = None
    ) -> None:
        self._set_root_velocity(values, env_idx, angular=False)

    def get_root_angular_velocity(self) -> wp.array[wp.vec3f]:
        return self._get_root_velocity(angular=True)

    def set_root_angular_velocity(
        self, values: ArrayLike, env_idx: ArrayLike | None = None
    ) -> None:
        self._set_root_velocity(values, env_idx, angular=True)

    # ------------------------------------------------------------------------ #
    # Per-joint model parameters, used by NewtonArticulationJoint
    # ------------------------------------------------------------------------ #
    def _get_dof_parameter(self, array: wp.array, column: int) -> wp.array[Any]:
        columns = wp.array([column], dtype=wp.int32, device=self.device)
        return self._gather(array, self._dofs, columns).reshape((self.num_envs,))

    def _set_dof_parameter(
        self,
        array: wp.array,
        column: int,
        values: ValuesLike,
        env_idx: ArrayLike | None,
        name: str,
    ) -> None:
        columns = wp.array([column], dtype=wp.int32, device=self.device)
        self._scatter(array, self._dofs, columns, values, env_idx, name)

    def _set_dof_limits(
        self, column: int, values: ArrayLike, env_idx: ArrayLike | None
    ) -> None:
        env_ids = self._env_ids(env_idx)
        rows = _as_rows(values, 2, self.device, "limits")
        stride = self._row_stride(rows.shape[0], len(env_ids), "limits")
        bounds = rows.numpy()
        if not np.all(bounds[:, 0] <= bounds[:, 1]):
            raise ValueError("joint limits require lower <= upper in every world")
        if len(env_ids):
            model = self._model
            wp.launch(
                _scatter_limits_kernel,
                dim=len(env_ids),
                inputs=[
                    model.joint_limit_lower,
                    model.joint_limit_upper,
                    self._dofs,
                    column,
                    env_ids,
                    rows,
                    stride,
                ],
                device=self.device,
            )
        self.sim.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)


class NewtonLink(Link):
    """One link of a Newton articulation in every environment."""

    def __init__(
        self, articulation: NewtonArticulation, index: int, name: str, parent: int
    ) -> None:
        self.articulation = articulation
        self.name = name
        self._index = index
        self._parent = parent

    @property
    def index(self) -> int:
        return self._index

    @property
    def parent_index(self) -> int:
        return self._parent

    @property
    def joint(self) -> NewtonArticulationJoint:
        """The incoming joint of this link; the first axis for a multi-axis joint."""
        return self.joints[0]

    @property
    def joints(self) -> list[NewtonArticulationJoint]:
        """Every joint into this link: one, or one per axis of a multi-axis joint."""
        articulation = self.articulation
        indices = articulation.link_joint_indices[self._index]
        return [articulation.joints[i] for i in indices]

    @property
    def body_indices(self) -> wp.array[wp.int32]:
        """Global body index of this link in every environment."""
        articulation = self.articulation
        return wp.array(
            articulation.link_body_indices.numpy()[:, self._index],
            dtype=wp.int32,
            device=articulation.device,
        )

    @property
    def pose(self) -> Pose:
        articulation = self.articulation
        output = wp.empty(
            articulation.num_envs, dtype=wp.transformf, device=articulation.device
        )
        wp.launch(
            _gather_transforms_kernel,
            dim=articulation.num_envs,
            inputs=[
                articulation._state.body_q,
                articulation.link_body_indices,
                self._index,
            ],
            outputs=[output],
            device=articulation.device,
        )
        return Pose.create(output, device=articulation.device, copy=False)

    @pose.setter
    def pose(self, pose: Pose) -> None:
        if not self.is_root:
            raise ValueError(
                f"link {self.name!r} is not the root; its pose follows from the qpos"
            )
        self.articulation.set_root_pose(pose)

    def _velocity(self, angular: bool) -> wp.array[wp.vec3f]:
        articulation = self.articulation
        output = wp.empty(
            articulation.num_envs, dtype=wp.vec3f, device=articulation.device
        )
        wp.launch(
            _gather_body_vec3_kernel,
            dim=articulation.num_envs,
            inputs=[
                articulation._state.body_qd,
                articulation.link_body_indices,
                self._index,
                int(angular),
            ],
            outputs=[output],
            device=articulation.device,
        )
        return output

    @property
    def linear_velocity(self) -> wp.array[wp.vec3f]:
        return self._velocity(angular=False)

    @property
    def angular_velocity(self) -> wp.array[wp.vec3f]:
        return self._velocity(angular=True)


class NewtonArticulationJoint(ArticulationJoint):
    """One joint of a Newton articulation in every environment."""

    def __init__(self, articulation: NewtonArticulation, index: int) -> None:
        self.articulation = articulation
        self._index = index
        self._compiled = articulation.compiled.joints[index]
        self.name = self._compiled.name

    # Structure ------------------------------------------------------------------
    @property
    def index(self) -> int:
        return self._index

    @property
    def active_index(self) -> int | None:
        return self._compiled.active_index

    @property
    def type(self) -> JointType:
        return cast(JointType, self._compiled.type)

    @property
    def parent_link_index(self) -> int:
        return self._compiled.parent_link

    @property
    def child_link_index(self) -> int:
        return self._compiled.link

    @property
    def pose_in_parent(self) -> Pose:
        return _record_to_pose(self._compiled.pose_in_parent)

    @property
    def pose_in_child(self) -> Pose:
        return _record_to_pose(self._compiled.pose_in_child)

    @property
    def drive_mode(self) -> DriveMode:
        return self._compiled.drive_mode

    def _column(self) -> int:
        column = self._compiled.active_index
        if column is None:
            raise ValueError(f"joint {self.name!r} has no degree of freedom")
        return column

    # State and targets ----------------------------------------------------------
    def _get_columns(
        self, source: wp.array, indices: wp.array2d[wp.int32]
    ) -> wp.array[Any]:
        articulation = self.articulation
        columns = wp.array([self._column()], dtype=wp.int32, device=articulation.device)
        return articulation._gather(source, indices, columns).reshape(
            (articulation.num_envs,)
        )

    def _set_columns(
        self,
        target: wp.array,
        indices: wp.array2d[wp.int32],
        values: ValuesLike,
        env_idx: ArrayLike | None,
        name: str,
    ) -> wp.array[wp.int32]:
        articulation = self.articulation
        columns = wp.array([self._column()], dtype=wp.int32, device=articulation.device)
        return articulation._scatter(target, indices, columns, values, env_idx, name)

    def get_qpos(self) -> wp.array[Any]:
        return self._get_columns(
            self.articulation._state.joint_q, self.articulation._coords
        )

    def set_qpos(self, values: ValuesLike, env_idx: ArrayLike | None = None) -> None:
        articulation = self.articulation
        env_ids = self._set_columns(
            articulation._state.joint_q, articulation._coords, values, env_idx, "qpos"
        )
        articulation._forward_kinematics(env_ids)

    def get_qvel(self) -> wp.array[Any]:
        return self._get_columns(
            self.articulation._state.joint_qd, self.articulation._dofs
        )

    def set_qvel(self, values: ValuesLike, env_idx: ArrayLike | None = None) -> None:
        articulation = self.articulation
        env_ids = self._set_columns(
            articulation._state.joint_qd, articulation._dofs, values, env_idx, "qvel"
        )
        articulation._forward_kinematics(env_ids)

    def get_drive_target(self) -> wp.array[Any]:
        articulation = self.articulation
        return self._get_columns(
            articulation._control.joint_target_q, articulation._coords
        )

    def set_drive_target(
        self, values: ValuesLike, env_idx: ArrayLike | None = None
    ) -> None:
        articulation = self.articulation
        self._set_columns(
            articulation._control.joint_target_q,
            articulation._coords,
            values,
            env_idx,
            "drive target",
        )

    def get_drive_velocity_target(self) -> wp.array[Any]:
        articulation = self.articulation
        return self._get_columns(
            articulation._control.joint_target_qd, articulation._dofs
        )

    def set_drive_velocity_target(
        self, values: ValuesLike, env_idx: ArrayLike | None = None
    ) -> None:
        if self.drive_mode not in ("velocity", "position_velocity"):
            raise ValueError(
                f"joint {self.name!r} has drive mode {self.drive_mode!r}; velocity targets "
                "need the 'velocity' or 'position_velocity' mode, chosen at build time"
            )
        articulation = self.articulation
        self._set_columns(
            articulation._control.joint_target_qd,
            articulation._dofs,
            values,
            env_idx,
            "drive velocity target",
        )

    # Model parameters ------------------------------------------------------------
    def _get_parameter(self, name: str) -> wp.array[Any]:
        articulation = self.articulation
        return articulation._get_dof_parameter(
            getattr(articulation._model, name), self._column()
        )

    def _set_parameter(
        self,
        name: str,
        values: ValuesLike,
        env_idx: ArrayLike | None,
        flag: newton.ModelFlags,
    ) -> None:
        articulation = self.articulation
        articulation._set_dof_parameter(
            getattr(articulation._model, name), self._column(), values, env_idx, name
        )
        articulation.sim.notify_model_changed(flag)

    def get_limits(self) -> wp.array[Any]:
        articulation = self.articulation
        return wp.array(
            articulation.get_qlimits().numpy()[:, self._column(), :],
            dtype=wp.float32,
            device=articulation.device,
        )

    def set_limits(self, values: ArrayLike, env_idx: ArrayLike | None = None) -> None:
        self.articulation._set_dof_limits(self._column(), values, env_idx)

    def get_stiffness(self) -> wp.array[Any]:
        return self._get_parameter("joint_target_ke")

    def get_damping(self) -> wp.array[Any]:
        return self._get_parameter("joint_target_kd")

    def get_force_limit(self) -> wp.array[Any]:
        return self._get_parameter("joint_effort_limit")

    def get_friction(self) -> wp.array[Any]:
        return self._get_parameter("joint_friction")

    def set_friction(
        self, values: ValuesLike, env_idx: ArrayLike | None = None
    ) -> None:
        from mani_skill.sim.newton.steel import SteelSimConfig

        if isinstance(self.articulation.sim.cfg, SteelSimConfig):
            # Controllers initialize all DOFs, including the zero-friction
            # Panda joints. Refuse any nonzero request before writing the model.
            a = self.articulation
            rows = _as_rows(values, 1, a.device, "joint_friction")
            a._row_stride(rows.shape[0], len(a._env_ids(env_idx)), "joint_friction")
            if np.any(rows.numpy() != 0):
                raise ValueError("Steel joint friction rows are disabled")
            return
        self._set_parameter(
            "joint_friction",
            values,
            env_idx,
            newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES,
        )

    def get_armature(self) -> wp.array[Any]:
        return self._get_parameter("joint_armature")

    def set_armature(
        self, values: ValuesLike, env_idx: ArrayLike | None = None
    ) -> None:
        self._set_parameter(
            "joint_armature",
            values,
            env_idx,
            newton.ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES,
        )

    def set_drive_properties(
        self,
        stiffness: ValuesLike,
        damping: ValuesLike,
        force_limit: ValuesLike | None = None,
        mode: DriveMode | None = None,
        env_idx: ArrayLike | None = None,
    ) -> None:
        if mode is not None and mode != self.drive_mode:
            raise ValueError(
                f"joint {self.name!r} was built with drive mode {self.drive_mode!r}; "
                f"the mode cannot change to {mode!r} after the build"
            )
        articulation = self.articulation
        model = articulation._model
        column = self._column()
        # Preflight the whole update. A malformed damping or effort array must
        # leave both the Newton model and the compiled MuJoCo actuators unchanged.
        ids = articulation._env_ids(env_idx)
        updates = [
            (model.joint_target_ke, stiffness, "stiffness"),
            (model.joint_target_kd, damping, "damping"),
        ]
        if force_limit is not None:
            updates.append((model.joint_effort_limit, force_limit, "force limit"))
        prepared: list[tuple[wp.array, wp.array, int]] = []
        for target, values, name in updates:
            rows = _as_rows(values, 1, articulation.device, name)
            stride = articulation._row_stride(rows.shape[0], len(ids), name)
            data = rows.numpy()
            if not np.all(data >= 0) or (
                name != "force limit" and not np.isfinite(data).all()
            ):
                raise ValueError(f"invalid joint drive {name}")
            if (
                self.drive_mode in ("none", "effort")
                and name != "force limit"
                and np.any(data)
            ):
                raise ValueError(
                    f"joint {self.name!r} in mode {self.drive_mode!r} cannot apply "
                    f"nonzero drive {name}. Choose a position or velocity drive at build time."
                )
            prepared.append((target, rows, stride))
        if not len(ids):
            return
        columns = wp.array([column], dtype=wp.int32, device=articulation.device)
        for array, values, stride in prepared:
            wp.launch(
                _scatter_columns_kernel,
                dim=(len(ids), 1),
                inputs=[array, articulation._dofs, columns, ids, values, stride],
                device=articulation.device,
            )
        articulation.sim.notify_model_changed(
            newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES
        )


def _record_to_pose(record: PoseRecord) -> Pose:
    """Return a single pose from a pose record."""
    return Pose(record.position, record.orientation)
