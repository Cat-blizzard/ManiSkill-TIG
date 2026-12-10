"""Experimental sliding-box response on world-attached planes and boxes."""

# Warp's kernel compiler supplies array indexing and scalar types in device code.
# pyright: basic, reportIndexIssue=false, reportOperatorIssue=false

from typing import Any

import mujoco
import warp as wp

Vec5 = wp.types.vector(5, float)
BOX = int(mujoco.mjtGeom.mjGEOM_BOX)
PLANE = int(mujoco.mjtGeom.mjGEOM_PLANE)


@wp.kernel
def _correct_surface_slip(
    count: wp.array[int],
    dimension: wp.array[int],
    world: wp.array[int],
    geoms: wp.array[wp.vec2i],
    geom_body: wp.array[int],
    geom_type: wp.array[int],
    rows: wp.array2d[int],
    friction: wp.array[Vec5],  # pyright: ignore[reportInvalidTypeForm]
    velocity: wp.array2d[float],
    reference: wp.array2d[float],
    row_capacity: int,
    gravity: wp.array[wp.vec3],
    timestep: wp.array[float],
    gravity_batches: int,
    timestep_batches: int,
):
    i = wp.tid()
    if i >= count[0] or dimension[i] != 3:
        return
    pair = geoms[i]
    if pair[0] < 0 or pair[1] < 0:
        return
    # A static Newton shape attaches to the MuJoCo world body. A kinematic
    # table or a robot link can move and has its own body ID.
    support, slider = pair[0], pair[1]
    if geom_body[support] != 0:
        support, slider = pair[1], pair[0]
    if geom_body[support] != 0 or geom_type[slider] != BOX:
        return
    if geom_type[support] != BOX and geom_type[support] != PLANE:
        return
    n, u, v = rows[i, 0], rows[i, 1], rows[i, 2]
    if wp.min(n, wp.min(u, v)) < 0 or wp.max(n, wp.max(u, v)) >= row_capacity:
        return
    w = world[i]
    # Retain the ordinary impact response when the contact's normal speed
    # exceeds the speed gravity can impart in one physics step.
    g = gravity[w % gravity_batches]
    gravity_step = (
        wp.sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2])
        * timestep[w % timestep_batches]
    )
    if gravity_step <= 0.0 or wp.abs(velocity[w, n]) > gravity_step:
        return
    vu = velocity[w, u]
    vv = velocity[w, v]
    slip_speed = wp.sqrt(vu * vu + vv * vv)
    mu = friction[i]
    # Offset the normal reference by the friction-weighted tangent reference
    # before the elliptic cone solve. Ramp up from zero over the first 1 mm/s
    # of slip so contacts at rest retain the ordinary sticking response.
    au = mu[0] * reference[w, u]
    av = mu[1] * reference[w, v]
    reference[w, n] -= wp.min(1.0, slip_speed / 0.001) * wp.sqrt(au * au + av * av)


def install_surface_slip_correction(model: Any) -> None:
    """Install the callback on one MuJoCo Warp model before graph capture."""
    if model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_GRAVITY):
        return
    previous = model.callback.control

    def correct(m: Any, d: Any) -> None:
        if previous is not None:
            previous(m, d)
        c = d.contact
        wp.launch(
            _correct_surface_slip,
            dim=d.naconmax,
            inputs=[
                d.nacon,
                c.dim,
                c.worldid,
                c.geom,
                m.geom_bodyid,
                m.geom_type,
                c.efc_address,
                c.friction,
                d.efc.vel,
                d.efc.aref,
                d.njmax,
                m.opt.gravity,
                m.opt.timestep,
                m.opt.gravity.shape[0],
                m.opt.timestep.shape[0],
            ],
            device=d.nacon.device,
        )

    model.callback.control = correct
