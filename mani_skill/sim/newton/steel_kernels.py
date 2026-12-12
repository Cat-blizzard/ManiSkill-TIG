"""Device operations for the Newton Steel adapter."""

# Warp defines device-side indexing and arithmetic.
# pyright: basic, reportIndexIssue=false, reportOperatorIssue=false
import warp as wp


@wp.kernel
def compensate_gravity(
    bodies: wp.array[int],
    body_world: wp.array[int],
    mass: wp.array[float],
    gravity: wp.array[wp.vec3],
    forces: wp.array[wp.spatial_vectorf],
):
    # Newton stores an external world-space wrench about the COM. These
    # forces are filled immediately after state.clear_forces().
    body = bodies[wp.tid()]
    world = body_world[body]
    if world < 0:
        world = 0
    f = -mass[body] * gravity[world % gravity.shape[0]]
    forces[body] = wp.spatial_vectorf(f[0], f[1], f[2], 0.0, 0.0, 0.0)


@wp.kernel
def clear_contacts(
    count: wp.array[int],
    first: wp.array[int],
    second: wp.array[int],
    shape_world: wp.array[int],
    selected: wp.array[wp.bool],
    forces: wp.array[wp.spatial_vectorf],
):
    i = wp.tid()
    if i >= count[0]:
        return
    a = first[i]
    b = second[i]
    if a < 0 or b < 0:
        return
    # A shared shape belongs to world -1. Use the other end of the pair.
    w = shape_world[a]
    if w < 0:
        w = shape_world[b]
    if w >= 0 and w < selected.shape[0] - 1 and selected[w]:
        forces[i] = wp.spatial_vectorf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel
def sum_forces(
    first: wp.array[int],
    second: wp.array[int],
    shape_world: wp.array[int],
    shape_body: wp.array[int],
    a_bodies: wp.array2d[int],
    a_column: int,
    b_bodies: wp.array2d[int],
    b_column: int,
    forces: wp.array[wp.spatial_vectorf],
    out: wp.array[wp.vec3],
):
    i = wp.tid()
    a = first[i]
    b = second[i]
    if a < 0 or b < 0:
        return
    w = shape_world[a]
    if w < 0:
        w = shape_world[b]
    if w < 0 or w >= out.shape[0]:
        return
    # Steel exports the world force on shape 0. CONTACT_F is already in
    # newtons and contains the net normal and tangential response.
    force = wp.spatial_top(forces[i])  # pyright: ignore[reportArgumentType]
    x = shape_body[a]
    y = shape_body[b]
    if x == b_bodies[w, b_column] and y == a_bodies[w, a_column]:
        force = -force
    elif x != a_bodies[w, a_column] or y != b_bodies[w, b_column]:
        return
    wp.atomic_add(out, w, force)  # pyright: ignore[reportArgumentType]
