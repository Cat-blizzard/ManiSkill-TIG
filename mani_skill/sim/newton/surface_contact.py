"""Experimental sliding-box response on world-attached planes and boxes."""

# Warp's kernel compiler supplies array indexing and scalar types in device code.
# pyright: basic, reportIndexIssue=false, reportOperatorIssue=false

from typing import Any

import mujoco
import warp as wp

Vec5 = wp.types.vector(5, float)
mj: Any = mujoco  # Pybind11 supplies the MuJoCo enum classes at runtime.
BOX = int(mj.mjtGeom.mjGEOM_BOX)
PLANE = int(mj.mjtGeom.mjGEOM_PLANE)


@wp.kernel
def _correct_surface_slip(
    count: wp.array[int],
    dimension: wp.array[int],
    world: wp.array[int],
    geoms: wp.array[wp.vec2i],
    geom_body: wp.array[int],
    geom_type: wp.array[int],
    geom_size: wp.array2d[wp.vec3],
    rows: wp.array2d[int],
    friction: wp.array[Vec5],  # pyright: ignore[reportInvalidTypeForm]
    impedance: wp.array[Vec5],  # pyright: ignore[reportInvalidTypeForm]
    distance: wp.array[float],
    velocity: wp.array2d[float],
    reference: wp.array2d[float],
    row_capacity: int,
    gravity: wp.array[wp.vec3],
    gravity_batches: int,
    size_batches: int,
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
    if geom_body[support] != 0 or geom_body[slider] == 0 or geom_type[slider] != BOX:
        return
    if geom_type[support] != BOX and geom_type[support] != PLANE:
        return
    n, u, v = rows[i, 0], rows[i, 1], rows[i, 2]
    if wp.min(n, wp.min(u, v)) < 0 or wp.max(n, wp.max(u, v)) >= row_capacity:
        return
    w = world[i]
    # Compare normal speed with a free fall over the box's shortest half-extent.
    # Fast impacts keep the native solver response at first contact.
    g = gravity[w % gravity_batches]
    size = geom_size[w % size_batches, slider]
    half_extent = wp.min(float(size[0]), wp.min(float(size[1]), float(size[2])))
    speed_squared = 2.0 * wp.length(g) * half_extent  # pyright: ignore[reportArgumentType, reportCallIssue]
    vn = velocity[w, n]
    width = float(impedance[i][2])  # pyright: ignore[reportArgumentType]
    if speed_squared <= 0.0 or vn * vn > speed_squared or width <= 0.0:
        return
    # A deep impact can be momentarily slow at maximum compression. Fade the
    # correction out between one and two authored normal impedance widths.
    x = wp.clamp(2.0 + distance[i] / width, 0.0, 1.0)  # pyright: ignore[reportArgumentType]
    depth_gain = x * x * (3.0 - 2.0 * x)
    vu = velocity[w, u]
    vv = velocity[w, v]
    slip_speed = wp.sqrt(vu * vu + vv * vv)
    mu = friction[i]
    # Offset the normal reference by the friction-weighted tangent reference
    # before the elliptic cone solve. Ramp up from zero over the first 1 mm/s
    # of slip so contacts at rest retain the ordinary sticking response.
    au = mu[0] * reference[w, u]
    av = mu[1] * reference[w, v]
    reference[w, n] -= (
        depth_gain * wp.min(1.0, slip_speed / 0.001) * wp.sqrt(au * au + av * av)
    )


def install_surface_slip_correction(model: Any) -> None:
    """Install the callback on one MuJoCo Warp model before graph capture."""
    if model.opt.cone != int(mj.mjtCone.mjCONE_ELLIPTIC) or (
        model.opt.disableflags & int(mj.mjtDisableBit.mjDSBL_GRAVITY)
    ):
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
                m.geom_size,
                c.efc_address,
                c.friction,
                c.solimp,
                c.dist,
                d.efc.vel,
                d.efc.aref,
                d.njmax,
                m.opt.gravity,
                m.opt.gravity.shape[0],
                m.geom_size.shape[0],
            ],
            device=d.nacon.device,
        )

    model.callback.control = correct
