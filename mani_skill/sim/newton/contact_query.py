"""Reduce MuJoCo Warp contact forces for a pair of Newton bodies by world."""

# Warp's compiler supplies the array indexing and scalar types in device code.
# pyright: basic, reportIndexIssue=false, reportOperatorIssue=false

from typing import Any, cast

import numpy as np
import warp as wp
from numpy.typing import NDArray


@wp.kernel
def _contact_ids(ids: wp.array[int]) -> None:
    i = wp.tid()
    ids[i] = i


@wp.kernel
def _sum_pair_forces(
    worlds: wp.array[int],
    geoms: wp.array[wp.vec2i],
    rows: wp.array2d[int],
    geom_to_shape: wp.array2d[int],
    mapping_worlds: int,
    shape_body: wp.array[int],
    first: wp.array2d[int],
    first_column: int,
    second: wp.array2d[int],
    second_column: int,
    forces: wp.array[wp.spatial_vectorf],
    result: wp.array[wp.vec3],
) -> None:
    i = wp.tid()
    # Reset and inactive contacts keep geometry but have no solver row.
    if rows[i, 0] < 0:
        return
    world = worlds[i]
    if world < 0 or world >= result.shape[0]:
        return
    pair = geoms[i]
    if pair[0] < 0 or pair[1] < 0:
        return
    mapping = world if mapping_worlds > 1 else 0
    shape0 = geom_to_shape[mapping, pair[0]]
    shape1 = geom_to_shape[mapping, pair[1]]
    if shape0 < 0 or shape1 < 0:
        return
    body0 = shape_body[shape0]
    body1 = shape_body[shape1]
    target0 = first[world, first_column]
    target1 = second[world, second_column]
    # MuJoCo reports the force on geom 1 from geom 0.
    force = wp.spatial_top(forces[i])  # pyright: ignore[reportArgumentType]
    if body0 == target0 and body1 == target1:
        force = -force
    elif body0 != target1 or body1 != target0:
        return
    wp.atomic_add(result, world, force)  # pyright: ignore[reportArgumentType]


def pairwise_contact_forces(
    solver: Any,
    shape_body: wp.array[wp.int32],
    first: tuple[wp.array2d[wp.int32], int],
    second: tuple[wp.array2d[wp.int32], int],
    num_envs: int,
) -> NDArray[np.float32]:
    """Extract force from the solver's last step and copy only the reduction to host."""
    d = solver.mjw_data
    n = min(int(d.nacon.numpy()[0]), d.naconmax)
    if n <= 0:
        return np.zeros((num_envs, 3), dtype=np.float32)

    import mujoco_warp  # pyright: ignore[reportMissingTypeStubs]

    device = d.nacon.device
    warp: Any = wp
    ids = warp.empty(n, dtype=wp.int32, device=device)
    forces = warp.empty(n, dtype=wp.spatial_vectorf, device=device)
    result = warp.zeros(num_envs, dtype=wp.vec3, device=device)
    wp.launch(_contact_ids, dim=n, inputs=[ids], device=device)
    mjw: Any = mujoco_warp
    # The public contact query launches on the current Warp device.
    with wp.ScopedDevice(device):
        mjw.contact_force(solver.mjw_model, d, ids, True, forces)
    wp.launch(
        _sum_pair_forces,
        dim=n,
        inputs=[
            d.contact.worldid,
            d.contact.geom,
            d.contact.efc_address,
            solver.mjc_geom_to_newton_shape,
            solver.mjc_geom_to_newton_shape.shape[0],
            shape_body,
            *first,
            *second,
            forces,
            result,
        ],
        device=device,
    )
    return cast(NDArray[np.float32], result.numpy())
