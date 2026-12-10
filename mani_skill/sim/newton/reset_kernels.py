"""Reset selected rows of Newton controls and MuJoCo Warp contact output."""

# Warp's kernel compiler supplies scalar indexing and the launch dimension of tid().
# pyright: basic, reportIndexIssue=false, reportOperatorIssue=false

import warp as wp


@wp.kernel
def restore_world_rows(
    mask: wp.array[wp.bool],
    initial: wp.array[float],
    values: wp.array[float],
    width: int,
):
    i = wp.tid()
    if mask[i // width]:
        if initial:
            values[i] = initial[i]
        else:
            values[i] = 0.0


@wp.kernel
def invalidate_world_contact_forces(
    mask: wp.array[wp.bool],
    count: wp.array[int],
    world_id: wp.array[int],
    efc_address: wp.array2d[int],
):
    i = wp.tid()
    if i < count[0] and mask[world_id[i]]:
        # MuJoCo uses -1 for a contact without a force constraint.
        efc_address[i, 0] = -1
