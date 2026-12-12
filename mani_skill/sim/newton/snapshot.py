"""Device-local snapshots for the rigid-body SolverMuJoCo path."""

from dataclasses import dataclass
from typing import Any

import warp as wp


@dataclass(frozen=True, eq=False)
class NewtonSnapshot:
    model_token: object
    steps: int
    buffers: dict[str, wp.array[Any]]


def episode_buffers(sim: Any) -> dict[str, wp.array[Any]]:
    """State needed at a control boundary, including last-step force queries.

    Model edits invalidate the snapshot. The Newton collision pipeline rebuilds
    contacts before the next solve, but contact queries made *before* that solve
    still need the previous MuJoCo constraint rows. Workspace capacity monitors
    intentionally remain cumulative over the lifetime of the simulation.
    """
    data = sim._solver.mjw_data
    state_fields = ("body_q", "body_qd", "body_f", "joint_q", "joint_qd")
    return {
        f"{group}.{key}": buf
        for group, source, fields in (
            ("state", sim.state, state_fields),
            ("next", sim._next_state, state_fields),
            (
                "control",
                sim.control,
                ("joint_f", "joint_act", "joint_target_q", "joint_target_qd"),
            ),
            (
                "solver",
                data,
                (
                    "time",
                    "qpos",
                    "qvel",
                    "qacc",
                    "qacc_warmstart",
                    "act",
                    "ctrl",
                    "qfrc_applied",
                    "xfrc_applied",
                    "mocap_pos",
                    "mocap_quat",
                    "eq_active",
                    "nacon",
                    "nefc",
                ),
            ),
            (
                "contact",
                data.contact,
                (
                    "geom",
                    "worldid",
                    "frame",
                    "dim",
                    "friction",
                    "efc_address",
                ),
            ),
            ("constraint", data.efc, ("force",)),
        )
        for key in fields
        if (buf := getattr(source, key, None)) is not None and buf.size
    }
