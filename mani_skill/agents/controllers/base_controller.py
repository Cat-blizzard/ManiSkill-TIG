# Defines controllers that turn agent actions into joint drive targets with Warp kernels.
# pyright: basic, reportIndexIssue=false, reportArgumentType=false
# pyright: reportReturnType=false, reportAttributeAccessIssue=false

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, cast

import numpy as np
import warp as wp

from mani_skill.agents.spaces import BoxSpec, concatenate
from mani_skill.sim.core.builders.records import DriveRecord
from mani_skill.sim.core.entities.articulation import Articulation
from mani_skill.sim.core.types import ArrayLike

ActionLike = Any
"""An action: a Warp array, a NumPy array, a nested list, or any array exposing
``__cuda_array_interface__`` or DLPack (such as a torch tensor)."""


# ---------------------------------------------------------------------------- #
# Actions
# ---------------------------------------------------------------------------- #
@wp.kernel
def _to_float32_kernel(source: wp.array2d[wp.float64], output: wp.array2d[wp.float32]):
    row, column = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    output[row, column] = wp.float32(source[row, column])


_CUDA_TYPESTRS: dict[str, Any] = {
    "<f4": wp.float32,
    "<f8": wp.float64,
    "<i4": wp.int32,
    "<i8": wp.int64,
}


def _view_cuda_array_interface(action: Any, device: wp.Device) -> wp.array:
    """View the memory an object exposes through ``__cuda_array_interface__``.

    ``wp.array(action)`` also reads the interface, but only for objects with
    ``__len__``.

    Raises:
        TypeError: If the element type is not a 32 or 64 bit float or integer.
    """
    interface = action.__cuda_array_interface__
    dtype = _CUDA_TYPESTRS.get(interface["typestr"])
    if dtype is None:
        raise TypeError(f"unsupported action element type {interface['typestr']!r}")
    strides = interface.get("strides")
    return wp.array(
        ptr=interface["data"][0],
        dtype=dtype,
        shape=tuple(interface["shape"]),
        strides=None if strides is None else tuple(strides),
        device=device if device.is_cuda else wp.get_cuda_device(),
    )


@wp.kernel
def _check_finite(rows: wp.array2d[wp.float32], invalid: wp.array[wp.int32]):
    i, j = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    if not wp.isfinite(rows[i, j]):
        wp.atomic_max(invalid, 0, 1)


def as_action_rows(
    action: ActionLike, num_envs: int, dim: int, device: wp.Device
) -> tuple[wp.array2d[wp.float32], int]:
    """Convert an action into float32 rows on a device without importing torch.

    Args:
        action: One action per environment, shape ``(num_envs, dim)``, or one action
            for every environment, shape ``(dim,)`` or ``(1, dim)``.
        num_envs: Number of environments.
        dim: Action dimension.
        device: Device of the simulation.

    Returns:
        The rows and their stride: 1 for one row per environment, 0 to broadcast one row.

    Raises:
        ValueError: If the action does not have one of the accepted shapes.
    """
    array: Any
    if isinstance(action, wp.array):
        array = action
    elif isinstance(action, (np.ndarray, list, tuple, float, int)):
        array = np.asarray(action)
    elif hasattr(action, "__dlpack__"):
        array = wp.from_dlpack(action)
    elif hasattr(action, "__cuda_array_interface__"):
        array = _view_cuda_array_interface(action, device)
    else:
        array = np.asarray(action)

    if isinstance(array, np.ndarray):
        data = np.ascontiguousarray(array, dtype=np.float32)
        if not np.isfinite(data).all():
            raise ValueError("action values must be finite")
        if data.ndim == 1:
            data = data.reshape(1, -1)
        rows = wp.array(data, dtype=wp.float32, device=device)
    else:
        rows = cast(wp.array, array)
        if rows.ndim == 1:
            rows = rows.reshape((1, rows.shape[0]))
        if rows.device != device:
            rows = rows.to(device)
        if rows.dtype == wp.float64 and rows.ndim == 2:
            converted = wp.empty(rows.shape, dtype=wp.float32, device=device)
            wp.launch(
                _to_float32_kernel,
                dim=rows.shape,
                inputs=[rows],
                outputs=[converted],
                device=device,
            )
            rows = converted
        elif rows.dtype != wp.float32:
            data = np.asarray(rows.numpy(), dtype=np.float32)
            rows = wp.array(data, dtype=wp.float32, device=device)
        elif not rows.is_contiguous:
            rows = wp.clone(rows)

    if rows.ndim != 2 or rows.shape[1] != dim or rows.shape[0] not in (1, num_envs):
        raise ValueError(
            f"action has shape {tuple(rows.shape)}; expected ({num_envs}, {dim}) or "
            f"({dim},)"
        )
    if not isinstance(array, np.ndarray):
        # Check before the first target write, including on the device path. Only
        # the error flag crosses the device boundary. Never copy a GPU batch back.
        invalid = wp.zeros(1, dtype=wp.int32, device=device)
        wp.launch(_check_finite, dim=rows.shape, inputs=[rows, invalid], device=device)
        if invalid.numpy()[0]:
            raise ValueError("action values must be finite")
    stride = 0 if rows.shape[0] == 1 else 1
    return cast(wp.array2d[wp.float32], rows), stride


# ---------------------------------------------------------------------------- #
# Joint targets
# ---------------------------------------------------------------------------- #
@wp.kernel
def _joint_targets_kernel(
    action: wp.array2d[wp.float32],
    row_stride: int,
    source: wp.array[wp.int32],
    normalized: wp.array[wp.int32],
    low: wp.array[wp.float32],
    high: wp.array[wp.float32],
    multiplier: wp.array[wp.float32],
    offset: wp.array[wp.float32],
    reference_columns: wp.array[wp.int32],
    qpos: wp.array2d[wp.float32],
    targets: wp.array2d[wp.float32],
):
    env, joint = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    value = action[env * row_stride, source[joint]]
    if normalized[joint] != 0:
        # Clip to [-1, 1] and scale to [low, high], as ManiSkill 3 does.
        value = wp.clamp(value, -1.0, 1.0)
        value = (
            0.5 * (high[joint] + low[joint]) + 0.5 * (high[joint] - low[joint]) * value
        )
    reference = reference_columns[joint]
    if reference >= 0:  # pyright: ignore[reportOperatorIssue] Warp indexes to an int32
        value += qpos[env, reference]
    targets[env, joint] = value * multiplier[joint] + offset[joint]


@dataclass
class JointTargetTable:
    """How each driven joint's position target is read from an action.

    Row ``i`` drives joint ``joint_names[i]`` to
    ``(position + scale(action[source[i]])) * multiplier[i] + offset[i]``.
    ``scale`` clips to [-1, 1] and maps onto ``[low[i], high[i]]`` when ``normalized[i]``,
    and is the identity otherwise. ``position`` is the current position of the
    reference joint for a delta target, or zero for an absolute target. A mimic
    joint reads its controlling joint's action column and, for a delta, its position.
    """

    joint_names: list[str] = field(default_factory=lambda: [])
    source: list[int] = field(default_factory=lambda: [])
    normalized: list[bool] = field(default_factory=lambda: [])
    low: list[float] = field(default_factory=lambda: [])
    high: list[float] = field(default_factory=lambda: [])
    multiplier: list[float] = field(default_factory=lambda: [])
    offset: list[float] = field(default_factory=lambda: [])
    reference_joint: list[str | None] = field(default_factory=lambda: [])

    def validated_references(self) -> list[str | None]:
        """Check row alignment and expand legacy absolute-only tables."""
        count = len(self.joint_names)
        for name in ("source", "normalized", "low", "high", "multiplier", "offset"):
            if len(getattr(self, name)) != count:
                raise ValueError(f"{name} must contain one entry per joint")
        if not self.reference_joint:
            return [None] * count
        if len(self.reference_joint) != count:
            raise ValueError("reference_joint must contain one entry per joint")
        return self.reference_joint

    def extend(self, other: JointTargetTable, column_offset: int) -> None:
        """Append another table whose action columns start at ``column_offset``."""
        # Resolve omitted references before merging so delta rows keep their indices.
        references = self.validated_references() + other.validated_references()
        self.joint_names.extend(other.joint_names)
        self.source.extend(column + column_offset for column in other.source)
        self.normalized.extend(other.normalized)
        self.low.extend(other.low)
        self.high.extend(other.high)
        self.multiplier.extend(other.multiplier)
        self.offset.extend(other.offset)
        self.reference_joint = references


class JointTargetWriter:
    """Write the joint position targets of a table from action rows.

    One kernel computes every target of every environment; the articulation then
    writes them into the drive targets in place, so a captured simulation step sees them.
    """

    def __init__(
        self, table: JointTargetTable, articulation: Articulation, num_envs: int
    ) -> None:
        references = table.validated_references()
        if any(column < 0 for column in table.source):
            raise ValueError("source columns must be nonnegative")
        self._required_columns = max(table.source, default=-1) + 1
        sample = articulation.get_qpos()
        self.device: wp.Device = sample.device
        self.articulation = articulation
        self.joint_names = list(table.joint_names)
        device = self.device

        def ints(values: Sequence[int | bool]) -> wp.array[wp.int32]:
            return wp.array(
                np.asarray(values, dtype=np.int32), dtype=wp.int32, device=device
            )

        def floats(values: Sequence[float]) -> wp.array[wp.float32]:
            return wp.array(
                np.asarray(values, dtype=np.float32), dtype=wp.float32, device=device
            )

        self._source = ints(table.source)
        self._normalized = ints(table.normalized)
        self._low = floats(table.low)
        self._high = floats(table.high)
        self._multiplier = floats(table.multiplier)
        self._offset = floats(table.offset)
        joints = articulation.active_joints_map
        reference_columns: list[int] = []
        for name in references:
            if name is None:
                reference_columns.append(-1)
                continue
            joint = joints.get(name)
            index = joint.active_index if joint is not None else None
            if index is None or not 0 <= index < sample.shape[1]:
                raise ValueError(f"invalid reference joint {name!r}")
            reference_columns.append(index)
        self._reference_columns = ints(reference_columns)
        self._uses_qpos = any(column >= 0 for column in reference_columns)
        self._empty_qpos = wp.empty((0, 0), dtype=wp.float32, device=device)
        self.targets = wp.zeros(
            (num_envs, len(self.joint_names)), dtype=wp.float32, device=device
        )
        """The last targets written, shape ``(N, joints)``."""

    def write(self, rows: wp.array2d[wp.float32], stride: int) -> None:
        """Compute the targets of every environment and write them to the drives."""
        if not self.joint_names:
            return
        if rows.shape[1] < self._required_columns:
            raise ValueError("joint target source exceeds the action width")
        qpos = self.articulation.get_qpos() if self._uses_qpos else self._empty_qpos
        wp.launch(
            _joint_targets_kernel,
            dim=self.targets.shape,
            inputs=[
                rows,
                stride,
                self._source,
                self._normalized,
                self._low,
                self._high,
                self._multiplier,
                self._offset,
                self._reference_columns,
                qpos,
            ],
            outputs=[self.targets],
            device=self.device,
        )
        self.articulation.set_joint_drive_targets(self.targets, self.joint_names)


# ---------------------------------------------------------------------------- #
# Controllers
# ---------------------------------------------------------------------------- #
@dataclass
class ControllerConfig:
    """Configure a controller of some joints of an articulation."""

    joint_names: list[str]
    """Names of the joints the controller drives. Some controllers drive part of them
    implicitly, such as the mimic joints of a mimic controller."""

    controller_cls: ClassVar[type[BaseController]]

    def drive_records(self) -> dict[str, DriveRecord]:
        """Return the drive each joint needs, set before the articulation is built.

        Drive modes are fixed at build time on some backends, so they come from the
        controller configurations rather than from the controller.
        """
        return {}


class BaseController:
    """Turn actions into drive commands of some joints of an articulation.

    A controller is created after the scene is compiled. Its action space is
    ``single_action_space`` for one environment and ``action_space`` for all.
    """

    config: ControllerConfig
    single_action_space: BoxSpec
    """Action space of one environment, after normalization if the config asks for it."""

    def __init__(
        self,
        config: ControllerConfig,
        articulation: Articulation,
        num_envs: int,
        control_freq: int,
        sim_freq: int,
    ) -> None:
        """Create a controller.

        Args:
            config: Controller configuration.
            articulation: Compiled articulation to control.
            num_envs: Number of environments.
            control_freq: Control frequency [Hz].
            sim_freq: Physics frequency [Hz].
        """
        self.config = config
        self.articulation = articulation
        self.num_envs = num_envs
        self._control_freq = control_freq
        self._sim_steps = sim_freq // control_freq
        """Physics steps per control step."""
        self.device: wp.Device = articulation.get_qpos().device
        self.joint_names: list[str] = []
        self._initialize_joints()
        self._initialize_action_space()

    def _initialize_joints(self) -> None:
        """Check that the configured joints are active joints of the articulation.

        Raises:
            ValueError: If a joint is not an active joint of the articulation.
        """
        active = self.articulation.active_joints_map
        missing = [name for name in self.config.joint_names if name not in active]
        if missing:
            raise ValueError(
                f"joints {missing} are not active joints of {self.articulation.name!r}; "
                f"active joints: {list(active)}"
            )
        self.joint_names = list(self.config.joint_names)

    def _initialize_action_space(self) -> None:
        raise NotImplementedError

    @property
    def control_freq(self) -> int:
        """Control frequency [Hz]."""
        return self._control_freq

    @property
    def action_space(self) -> BoxSpec:
        """Action space of all environments, shape ``(N, dim)``."""
        return self.single_action_space.batched(self.num_envs)

    @property
    def action_dim(self) -> int:
        """Dimension of one environment's action."""
        return self.single_action_space.shape[0]

    def set_drive_property(self) -> None:
        """Write the configured drive gains, force limits and friction to the joints."""
        raise NotImplementedError

    def reset(self, env_idx: ArrayLike | None = None) -> None:
        """Reset the controller's state in the selected environments."""

    def joint_target_table(self) -> JointTargetTable | None:
        """Return how the controller turns actions into position targets, if it does."""
        return None

    def set_action(self, action: ActionLike) -> None:
        """Set the action to execute in the next control step.

        Args:
            action: Shape ``(N, dim)``, or ``(dim,)`` for the same action everywhere.
        """
        rows, stride = as_action_rows(
            action, self.num_envs, self.action_dim, self.device
        )
        self._set_action_rows(rows, stride)

    def _set_action_rows(self, rows: wp.array2d[wp.float32], stride: int) -> None:
        raise NotImplementedError

    def before_simulation_step(self) -> None:
        """Called before each physics step of a control step."""

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(dof={self.action_dim}, "
            f"joints=({', '.join(self.joint_names)}))"
        )


class CombinedController(BaseController):
    """Several controllers acting on one articulation through one flat action.

    The action is the concatenation of the sub-controllers' actions, in order. When
    every sub-controller sets position targets, one kernel computes all of them.
    """

    def __init__(
        self,
        configs: dict[str, ControllerConfig],
        articulation: Articulation,
        num_envs: int,
        control_freq: int,
        sim_freq: int,
    ) -> None:
        """Create the sub-controllers and the flat action space.

        Args:
            configs: Sub-controller configurations by name, in action order.
            articulation: Compiled articulation to control.
            num_envs: Number of environments.
            control_freq: Control frequency [Hz].
            sim_freq: Physics frequency [Hz].
        """
        self.configs = configs
        self.controllers: dict[str, BaseController] = {
            name: config.controller_cls(
                config, articulation, num_envs, control_freq, sim_freq
            )
            for name, config in configs.items()
        }
        self.articulation = articulation
        self.num_envs = num_envs
        self._control_freq = control_freq
        self._sim_steps = sim_freq // control_freq
        self.device = articulation.get_qpos().device
        self.joint_names = [
            name
            for controller in self.controllers.values()
            for name in controller.joint_names
        ]
        self.single_action_space, self.action_mapping = concatenate(
            {
                name: controller.single_action_space
                for name, controller in self.controllers.items()
            }
        )
        """Columns ``(start, end)`` of each sub-controller's action."""
        table = self.joint_target_table()
        self._writer = (
            None if table is None else JointTargetWriter(table, articulation, num_envs)
        )

    def joint_target_table(self) -> JointTargetTable | None:
        combined = JointTargetTable()
        for name, controller in self.controllers.items():
            table = controller.joint_target_table()
            if table is None:
                return None
            combined.extend(table, self.action_mapping[name][0])
        return combined

    def set_drive_property(self) -> None:
        for controller in self.controllers.values():
            controller.set_drive_property()

    def reset(self, env_idx: ArrayLike | None = None) -> None:
        for controller in self.controllers.values():
            controller.reset(env_idx)

    def _set_action_rows(self, rows: wp.array2d[wp.float32], stride: int) -> None:
        if self._writer is not None:
            self._writer.write(rows, stride)
            return
        for name, controller in self.controllers.items():
            start, end = self.action_mapping[name]
            controller._set_action_rows(  # pyright: ignore[reportPrivateUsage]
                cast(wp.array2d[wp.float32], rows[:, start:end]), stride
            )

    def before_simulation_step(self) -> None:
        for controller in self.controllers.values():
            controller.before_simulation_step()

    def to_action_dict(
        self, action: np.ndarray[Any, Any]
    ) -> dict[str, np.ndarray[Any, Any]]:
        """Split a flat action into the sub-controllers' actions."""
        return {
            name: action[..., start:end]
            for name, (start, end) in self.action_mapping.items()
        }

    def from_action_dict(
        self, action_dict: dict[str, np.ndarray[Any, Any]]
    ) -> np.ndarray[Any, Any]:
        """Concatenate the sub-controllers' actions into a flat action."""
        return np.concatenate([action_dict[name] for name in self.controllers], axis=-1)

    def __repr__(self) -> str:
        lines = [f"{type(self).__name__}(dof={self.action_dim}"]
        for name, controller in self.controllers.items():
            lines.append(f"    {name}: {controller!r}")
        return "\n".join(lines) + "\n)"
