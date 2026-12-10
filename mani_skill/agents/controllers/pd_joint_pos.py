# Defines PD joint position controllers, including the mimic variant for grippers.

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, NotRequired, TypedDict, cast

import numpy as np
import warp as wp

from mani_skill.agents.controllers.base_controller import (
    BaseController,
    ControllerConfig,
    JointTargetTable,
    JointTargetWriter,
)
from mani_skill.agents.spaces import BoxSpec
from mani_skill.sim.core.builders.records import DriveRecord
from mani_skill.sim.core.entities.articulation import Articulation
from mani_skill.sim.core.types import ArrayLike

FloatsLike = float | Sequence[float] | np.ndarray[Any, Any]
ControllerDriveMode = Literal["force", "acceleration"]
"""ManiSkill 3 drive modes. ``force`` is a PD force law, which MuJoCo's position
actuator implements; ``acceleration`` has no MuJoCo counterpart yet."""


def _broadcast(values: FloatsLike, count: int, name: str) -> np.ndarray[Any, Any]:
    """Broadcast a scalar or per-joint values to ``count`` float64 values."""
    array = np.asarray(values, dtype=np.float64)
    try:
        return np.broadcast_to(array, (count,)).copy()
    except ValueError as error:
        raise ValueError(
            f"{name} must have 1 or {count} values; got {array.shape}"
        ) from error


@dataclass
class PDJointPosControllerConfig(ControllerConfig):
    """Configure a PD joint position controller. The fields are ManiSkill 3's.

    The ``force`` drive mode supports absolute targets and deltas from the current joint
    positions. Target accumulation, interpolation and the ``acceleration`` mode come
    with milestone M3.
    """

    lower: float | Sequence[float] | np.ndarray[Any, Any] | None
    """Lower bound of the targets or deltas. None uses the lower joint limits."""
    upper: float | Sequence[float] | np.ndarray[Any, Any] | None
    """Upper bound of the targets or deltas. None uses the upper joint limits."""
    stiffness: FloatsLike
    damping: FloatsLike
    force_limit: FloatsLike = 1e10
    friction: FloatsLike = 0.0
    use_delta: bool = False
    """Add the action to the current joint position at each control step."""
    use_target: bool = False
    interpolate: bool = False
    normalize_action: bool = True
    drive_mode: ControllerDriveMode | Sequence[ControllerDriveMode] = "force"

    def drive_records(self) -> dict[str, DriveRecord]:
        count = len(self.joint_names)
        stiffness = _broadcast(self.stiffness, count, "stiffness")
        damping = _broadcast(self.damping, count, "damping")
        force_limit = _broadcast(self.force_limit, count, "force_limit")
        return {
            name: DriveRecord(
                mode="position",
                stiffness=float(stiffness[i]),
                damping=float(damping[i]),
                force_limit=float(force_limit[i]),
            )
            for i, name in enumerate(self.joint_names)
        }

    def check_supported(self) -> None:
        """Reject the options that are not implemented yet.

        Raises:
            NotImplementedError: For target accumulation, interpolation or the
                acceleration drive mode.
        """
        for option in ("use_target", "interpolate"):
            if getattr(self, option):
                raise NotImplementedError(
                    f"{option}=True is not implemented yet; planned for milestone M3"
                )
        modes = (
            [self.drive_mode] if isinstance(self.drive_mode, str) else self.drive_mode
        )
        if any(mode != "force" for mode in modes):
            raise NotImplementedError(
                "drive_mode='acceleration' is not implemented yet; planned for milestone M3"
            )


class PDJointPosController(BaseController):
    """Drive joints to absolute or relative position targets with a PD law.

    MuJoCo's position actuator applies ``stiffness * (target - q) - damping * qd``
    clamped to the force limit, like ManiSkill 3's ``force`` drive mode.
    """

    @property
    def pd_config(self) -> PDJointPosControllerConfig:
        """The controller's configuration."""
        return cast(PDJointPosControllerConfig, self.config)

    def __init__(
        self,
        config: ControllerConfig,
        articulation: Articulation,
        num_envs: int,
        control_freq: int,
        sim_freq: int,
    ) -> None:
        cast(PDJointPosControllerConfig, config).check_supported()
        super().__init__(config, articulation, num_envs, control_freq, sim_freq)
        self._writer = JointTargetWriter(
            self.joint_target_table(), articulation, num_envs
        )

    # ------------------------------------------------------------------------ #
    # Action space
    # ------------------------------------------------------------------------ #
    def _joint_limits(self) -> np.ndarray[Any, Any]:
        """Return the target or delta bounds of every joint, shape ``(joints, 2)``.

        The joint limits of the first environment are used unless the config overrides
        them.
        """
        limits = np.asarray(
            cast(np.ndarray[Any, Any], self.articulation.get_qlimits().numpy()),
            dtype=np.float64,
        )[0]
        columns = [
            self.articulation.active_joints_map[name].active_index
            for name in self.joint_names
        ]
        bounds = limits[np.asarray(columns, dtype=np.int64)].copy()
        count = len(self.joint_names)
        if self.pd_config.lower is not None:
            bounds[:, 0] = _broadcast(self.pd_config.lower, count, "lower")
        if self.pd_config.upper is not None:
            bounds[:, 1] = _broadcast(self.pd_config.upper, count, "upper")
        return bounds

    def _control_columns(self) -> list[int]:
        """Return the joints that read their own action column, in action order."""
        return list(range(len(self.joint_names)))

    def _initialize_action_space(self) -> None:
        bounds = self._joint_limits()[self._control_columns()]
        self._original_single_action_space = BoxSpec.create(bounds[:, 0], bounds[:, 1])
        """The action space before normalization."""
        if self.pd_config.normalize_action:
            self.single_action_space = BoxSpec.create(-1.0, 1.0, (len(bounds),))
        else:
            self.single_action_space = self._original_single_action_space

    # ------------------------------------------------------------------------ #
    # Targets
    # ------------------------------------------------------------------------ #
    def _sources(self) -> tuple[list[int], list[float], list[float]]:
        """Return each joint's action column, multiplier and offset."""
        count = len(self.joint_names)
        return list(range(count)), [1.0] * count, [0.0] * count

    def joint_target_table(self) -> JointTargetTable:
        source, multiplier, offset = self._sources()
        original = self._original_single_action_space
        reference_joints: list[str | None] = [None] * len(source)
        if self.pd_config.use_delta:
            control_columns = self._control_columns()
            reference_joints = [
                self.joint_names[control_columns[column]] for column in source
            ]
        return JointTargetTable(
            joint_names=list(self.joint_names),
            source=source,
            normalized=[self.pd_config.normalize_action] * len(source),
            low=[float(original.low[column]) for column in source],
            high=[float(original.high[column]) for column in source],
            multiplier=multiplier,
            offset=offset,
            reference_joint=reference_joints,
        )

    def _set_action_rows(self, rows: wp.array2d[wp.float32], stride: int) -> None:
        self._writer.write(rows, stride)

    # ------------------------------------------------------------------------ #
    # Drives
    # ------------------------------------------------------------------------ #
    def set_drive_property(self) -> None:
        count = len(self.joint_names)
        stiffness = _broadcast(self.pd_config.stiffness, count, "stiffness")
        damping = _broadcast(self.pd_config.damping, count, "damping")
        force_limit = _broadcast(self.pd_config.force_limit, count, "force_limit")
        friction = _broadcast(self.pd_config.friction, count, "friction")
        joints = self.articulation.active_joints_map
        for i, name in enumerate(self.joint_names):
            joint = joints[name]
            joint.set_drive_properties(
                float(stiffness[i]),
                float(damping[i]),
                force_limit=float(force_limit[i]),
                mode="position",
            )
            joint.set_friction(float(friction[i]))

    def reset(self, env_idx: ArrayLike | None = None) -> None:
        """Hold the current joint positions: set the targets to them."""
        qpos = np.asarray(
            cast(np.ndarray[Any, Any], self.articulation.get_qpos().numpy()),
            dtype=np.float32,
        )
        columns = [
            self.articulation.active_joints_map[name].active_index
            for name in self.joint_names
        ]
        rows = qpos[:, np.asarray(columns, dtype=np.int64)]
        if env_idx is not None:
            ids = np.asarray(
                cast(Any, env_idx).numpy()
                if isinstance(env_idx, wp.array)
                else env_idx,
                dtype=np.int64,
            ).reshape(-1)
            rows = rows[ids]
        self.articulation.set_joint_drive_targets(rows, self.joint_names, env_idx)


class MimicConfig(TypedDict):
    """A mimic joint's controlling joint: ``q_mimic = q_joint * multiplier + offset``."""

    joint: str
    multiplier: NotRequired[float]
    offset: NotRequired[float]


@dataclass
class PDJointPosMimicControllerConfig(PDJointPosControllerConfig):
    """Configure a PD joint position controller whose mimic joints follow other joints.

    ``joint_names`` lists every joint. ``mimic`` maps each mimic joint to the joint it
    follows; only the other joints have an action. With two joints and no ``mimic``,
    the second follows the first.
    """

    mimic: dict[str, MimicConfig] = field(default_factory=lambda: {})


class PDJointPosMimicController(PDJointPosController):
    """A PD joint position controller in which mimic joints follow controlling joints.

    Every joint is driven: a mimic joint's target is its controlling joint's target
    times the multiplier plus the offset.
    """

    def _initialize_joints(self) -> None:
        super()._initialize_joints()
        mimic = dict(cast(PDJointPosMimicControllerConfig, self.config).mimic)
        if not mimic:
            if len(self.joint_names) != 2:
                raise ValueError(
                    "a mimic controller with more than two joints needs a mimic mapping"
                )
            mimic = {self.joint_names[1]: {"joint": self.joint_names[0]}}
        for mimic_name, data in mimic.items():
            if (
                mimic_name not in self.joint_names
                or data["joint"] not in self.joint_names
            ):
                raise ValueError(
                    f"mimic joint {mimic_name!r} and its joint {data['joint']!r} must "
                    "both be in joint_names"
                )
            if data["joint"] in mimic:
                raise ValueError(f"joint {data['joint']!r} both mimics and is mimicked")
        self._mimic = mimic
        self._controlling = [name for name in self.joint_names if name not in mimic]

    def _control_columns(self) -> list[int]:
        return [self.joint_names.index(name) for name in self._controlling]

    def _sources(self) -> tuple[list[int], list[float], list[float]]:
        source: list[int] = []
        multiplier: list[float] = []
        offset: list[float] = []
        for name in self.joint_names:
            data = self._mimic.get(name)
            if data is None:
                source.append(self._controlling.index(name))
                multiplier.append(1.0)
                offset.append(0.0)
            else:
                source.append(self._controlling.index(data["joint"]))
                multiplier.append(float(data.get("multiplier", 1.0)))
                offset.append(float(data.get("offset", 0.0)))
        return source, multiplier, offset

    def __repr__(self) -> str:
        pairs = ", ".join(f"{k} <- {v['joint']}" for k, v in self._mimic.items())
        return f"{type(self).__name__}(dof={self.action_dim}, mimic=({pairs}))"


PDJointPosControllerConfig.controller_cls = PDJointPosController
PDJointPosMimicControllerConfig.controller_cls = PDJointPosMimicController
