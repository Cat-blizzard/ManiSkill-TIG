"""Experimental Newton 1.8 Steel adapter for rigid scenes.

Keep the native solver's contact ordering, history and option schema
separate from the MuJoCo Warp implementation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, cast

import newton
import numpy as np
import warp as wp
from numpy.typing import NDArray

from mani_skill.sim.core.base_sim import BaseSimConfig
from mani_skill.sim.core.builders.records import PhysicalMaterialRecord
from mani_skill.sim.newton.steel_kernels import (
    clear_contacts,
    compensate_gravity,
    sum_forces,
)


@dataclass(frozen=True)
class SteelSimConfig(BaseSimConfig):
    """SolverSteel options only. Contact capacity is pooled across worlds."""

    viewer_backend: Literal["gl", "rtx", "viser"] = "viser"
    contacts_per_world: int = 1024
    use_cuda_graph: bool = True
    collide_every_substep: bool = False
    solver_iterations: int = 30
    articulation_constraint_max: int = 256
    free_body_constraint_max: int = 128
    friction_anchor_beta: float = 0.2
    free_body_angular_damping: float = 0.05
    """Free bodies and floating bases only, in inverse seconds (Steel 1.8 default)."""
    free_body_linear_damping: float = 0.0
    """Damping at the COM of free bodies and floating bases, in inverse seconds."""
    enable_joint_velocity_limits: bool = True
    check_capacity: bool = True
    deterministic_solve: bool = False
    """Request sorted Newton contacts and Steel's RUN_TO_RUN row ordering.
    This does not guarantee bitwise repeatability of the full environment."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.viewer_backend not in ("gl", "rtx", "viser"):
            raise ValueError(f"Invalid viewer backend: {self.viewer_backend}")
        for key in (
            "contacts_per_world",
            "solver_iterations",
            "articulation_constraint_max",
            "free_body_constraint_max",
        ):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        for key in (
            "use_cuda_graph",
            "collide_every_substep",
            "enable_joint_velocity_limits",
            "check_capacity",
            "deterministic_solve",
        ):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be a boolean")
        for key in ("free_body_angular_damping", "free_body_linear_damping"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and non-negative")
        beta = self.friction_anchor_beta
        if (
            type(beta) not in (int, float)
            or not math.isfinite(beta)
            or not 0.0 <= beta <= 1.0
        ):
            raise ValueError("friction_anchor_beta must be finite in [0, 1]")


def validate_steel_records(builder: Any) -> None:
    """Reject unsupported engine overrides before they reach a model builder."""
    for record in builder.collision_records:
        material = record.material
        if (
            isinstance(material, PhysicalMaterialRecord)
            and material.dynamic_friction != material.static_friction
        ):
            raise ValueError("Steel has a single friction coefficient per shape")
        if record.engine_params:
            raise ValueError(
                f"Steel cannot apply shape engine parameters {sorted(record.engine_params)}"
            )
    joint = getattr(builder, "joint_record", None)
    if joint is None:
        return
    for axis in getattr(joint, "axes", (joint,)):
        params = getattr(axis, "engine_params", {})
        if params:
            raise ValueError(
                f"Steel cannot apply joint engine parameters {sorted(params)}"
            )
        if getattr(axis, "friction", 0.0) != 0.0:
            raise ValueError("Steel joint friction rows are disabled")
        if getattr(axis, "limit_response", None) is not None:
            raise ValueError(
                "Steel uses limit rows and cannot apply a custom limit_response"
            )


class SteelAdapter:
    """Own the Steel-specific observable and model-dependent indexing."""

    def __init__(
        self, model: Any, contacts: Any, articulations: Any, cfg: SteelSimConfig
    ) -> None:
        self.model = model
        self.contacts = contacts
        self.cfg = cfg
        # Solver scratch is sized from the model at construction. Allocating
        # a pipeline of the same size after construction is insufficient.
        if int(model.rigid_contact_max) != int(contacts.rigid_contact_max):
            raise RuntimeError("Steel requires matching model and collision capacities")
        model.steel.rigid_body_angular_damping.fill_(cfg.free_body_angular_damping)
        model.steel.rigid_body_linear_damping.fill_(cfg.free_body_linear_damping)
        self.solver: Any = newton.solvers.SolverSteel(
            model,
            solve_mode="serial",
            deterministic=wp.DeterministicMode.RUN_TO_RUN
            if cfg.deterministic_solve
            else None,
            iterations=cfg.solver_iterations,
            enable_joint_limits=True,
            enable_joint_velocity_limits=cfg.enable_joint_velocity_limits,
            drive_mode="rows",
            contact_warmstart=False,
            enable_sleeping=False,
            friction_anchor_beta=cfg.friction_anchor_beta,
            articulation_constraint_max=cfg.articulation_constraint_max,
            free_body_constraint_max=cfg.free_body_constraint_max,
            row_watermark=True,
        )
        self.observables: Any = self.solver.observables(
            [self.solver.ObservableKind.CONTACT_F], contacts=contacts
        )
        self.force: Any = self.observables.contact_f
        self.force.zero_()
        ids: list[int] = []
        for art in articulations.values():
            table = art.link_body_indices.numpy()
            for column, link in enumerate(art.builder.link_builders):
                if link.disable_gravity:
                    ids.extend(table[:, column].tolist())
        warp: Any = wp
        self.bodies = warp.array(
            np.asarray(ids, dtype=np.int32), dtype=wp.int32, device=model.device
        )

    def prepare(self, state: Any) -> None:
        if self.bodies.size:
            m = self.model
            warp: Any = wp
            warp.launch(
                compensate_gravity,
                dim=self.bodies.size,
                inputs=[
                    self.bodies,
                    m.body_world,
                    m.body_mass,
                    m.gravity,
                    state.body_f,
                ],
                device=m.device,
            )

    def sample(self) -> None:
        # SolverSteel accumulates overflow flags across substeps itself.
        pass

    def check(self) -> None:
        self.solver.check_constraint_capacity()

    def clear(self, mask: wp.array[wp.bool] | None) -> None:
        c = self.contacts
        if mask is None:
            c.clear()
            self.force.zero_()
            return
        warp: Any = wp
        warp.launch(
            clear_contacts,
            dim=c.rigid_contact_max,
            inputs=[
                c.rigid_contact_count,
                c.rigid_contact_shape0,
                c.rigid_contact_shape1,
                self.model.shape_world,
                mask,
                self.force,
            ],
            device=self.model.device,
        )

    def pairwise(
        self,
        first: tuple[wp.array2d[wp.int32], int],
        second: tuple[wp.array2d[wp.int32], int],
        worlds: int,
    ) -> NDArray[np.float32]:
        c = self.contacts
        n = min(int(c.rigid_contact_count.numpy()[0]), int(c.rigid_contact_max))
        if n <= 0:
            return np.zeros((worlds, 3), np.float32)
        warp: Any = wp
        result = warp.zeros(worlds, dtype=wp.vec3, device=self.model.device)
        warp.launch(
            sum_forces,
            dim=n,
            inputs=[
                c.rigid_contact_shape0,
                c.rigid_contact_shape1,
                self.model.shape_world,
                self.model.shape_body,
                *first,
                *second,
                self.force,
                result,
            ],
            device=self.model.device,
        )
        return cast(NDArray[np.float32], result.numpy())

    def snapshot_buffers(self) -> dict[str, wp.array[Any]]:
        """Fields needed for present forces and next-step friction.

        This list mirrors the carried friction-patch fields in Newton 1.8.
        Warm starts and sleeping are disabled, and mass matrices refresh
        every tick. Keep the live buffer addresses during restore.
        """
        c = self.contacts
        buffers: dict[str, wp.array[Any]] = {
            "steel.contact_count": c.rigid_contact_count,
            "steel.first": c.rigid_contact_shape0,
            "steel.second": c.rigid_contact_shape1,
            "steel.force": self.force,
        }
        if self.solver.friction_anchor_beta:
            patches = self.solver._friction_patches
            buffers["steel.previous_q"] = patches.previous_q
            for field in (
                "keys",
                "indices",
                "normal",
                "displacement",
                "mu",
                "body_a",
                "body_b",
                "owner",
                "shape_a",
                "shape_b",
                "anchor_a",
                "anchor_b",
                "surface_a",
                "surface_b",
                "valid",
                "tangent_impulse",
            ):
                buffers["steel.patch." + field] = getattr(patches.previous, field)
        return {k: v for k, v in buffers.items() if v.size}

    def runtime(self, *, graph: bool, viewer: bool) -> dict[str, Any]:
        s = self.solver
        cfg = self.cfg
        settings = {
            k: getattr(s, k)
            for k in (
                "solve_mode",
                "drive_mode",
                "enable_joint_limits",
                "enable_joint_velocity_limits",
                "enable_joint_friction",
                "baumgarte",
                "cfm",
                "relaxation",
                "friction_anchor_beta",
                "contact_warmstart",
                "contact_compliance",
                "enable_restitution",
                "restitution_velocity_threshold",
                "enable_sleeping",
                "friction_mode",
                "velocity_iterations",
                "update_mass_matrix_interval",
                "row_watermark",
                "propagation_constraint_max",
                "contact_gap_gate",
                "contact_speculative_scale",
                "articulated_contact_response",
                "articulation_constraint_max",
                "free_body_constraint_max",
            )
        }
        for key in ("angular", "linear"):
            field = getattr(self.model.steel, f"rigid_body_{key}_damping").numpy()
            settings[f"free_body_{key}_damping_range"] = [
                float(field.min()),
                float(field.max()),
            ]
        limitations = [
            "Experimental Steel adapter. Force acts on the first body.",
            "Newton material patch radii and MuJoCo solver parameters are not supported.",
            "Steel uses the arithmetic mean of the two friction coefficients.",
            "Joint friction rows are disabled.",
            "Solver ordering does not cover pairwise force reductions or policy inference.",
        ]
        if not s.enable_joint_velocity_limits:
            limitations.append("Joint velocity limits are disabled.")
        return dict(
            collision_refresh_hz=cfg.sim_freq
            if cfg.collide_every_substep
            else cfg.control_freq,
            collision_refresh="physics_step"
            if cfg.collide_every_substep
            else "control_step",
            contact_force_sample="last_physics_step",
            compiled=dict(
                model_device=str(self.model.device),
                render_device=str(self.model.device) if viewer else None,
                viewer_active=viewer,
                cuda_graph=graph,
                capacity_check=cfg.check_capacity,
                solver_implementation=type(s).__name__,
                solver="steel",
                solver_determinism=s.deterministic.name,
                integrator="symplectic_euler",
                solver_iterations=int(s.iterations),
                rigid_contact_capacity_total=int(self.contacts.rigid_contact_max),
                gravity_compensated_bodies=int(self.bodies.size),
                constraint_row_watermarks=s.constraint_row_watermarks(),
                **settings,
            ),
            limitations=limitations,
        )
