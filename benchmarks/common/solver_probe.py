"""Shared input fingerprints and Newton solvers for independent diagnostics."""

from __future__ import annotations

import hashlib
from typing import Any

import newton
import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]


def array_digest(arrays: list[Array]) -> str:
    """Include array boundaries, shape and dtype as well as values."""
    h = hashlib.sha256()
    for a in arrays:
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def contact_hashes(fields: list[Array]) -> tuple[str, str]:
    """Check the raw solver input and diagnose permutations of whole contact rows.

    Keep duplicate rows. Sorting each column separately would detach witnesses
    and normals from their shape pair.
    """
    n = len(fields[0])
    if any(len(a) != n for a in fields):
        raise ValueError("inconsistent contact array lengths")
    order = sorted(range(n), key=lambda i: tuple(a[i].tobytes() for a in fields))
    return array_digest(fields), array_digest([a[order] for a in fields])


def create_probe_solver(
    name: str,
    model: Any,
    capacity: int,
    iterations: int,
    beta: float,
    *,
    solver_tolerance: float | None = None,
    line_search_iterations: int | None = None,
) -> Any:
    """Compile the requested solver with external Newton contact generation."""
    if name == "steel":
        if solver_tolerance is not None or line_search_iterations is not None:
            raise ValueError("Steel does not take MuJoCo solver options")
        return newton.solvers.SolverSteel(
            model,
            iterations=iterations,
            enable_joint_limits=True,
            enable_joint_velocity_limits=True,
            drive_mode="rows",
            friction_anchor_beta=beta,
            articulation_constraint_max=128,
            free_body_constraint_max=128,
            row_watermark=True,
            contact_warmstart=False,
        )
    if name not in ("discrete", "implicitfast"):
        raise ValueError(name)
    return newton.solvers.SolverMuJoCo(
        model,
        solver="newton",
        integrator=name,
        iterations=iterations,
        ls_iterations=10 if line_search_iterations is None else line_search_iterations,
        tolerance=solver_tolerance,
        nconmax=capacity,
        cone="elliptic",
        impratio=50.0,
        use_mujoco_cpu=False,
        use_mujoco_contacts=False,
    )
