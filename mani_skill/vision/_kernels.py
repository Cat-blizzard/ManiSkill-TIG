"""Compose live transforms and convert native camera outputs on the rendering device."""

# Warp compiles scalar indexing, transforms and launch-dimensional tid() itself.
# pyright: basic, reportIndexIssue=false, reportOperatorIssue=false, reportArgumentType=false

import warp as wp


@wp.kernel(enable_backward=False)
def place_visuals(
    body_poses: wp.array[wp.transformf],
    shape_poses: wp.array[wp.transformf],
    parents: wp.array[wp.int32],
    indices: wp.array[wp.int32],
    output: wp.array[wp.transformf],
):
    """Write the render model's world transforms without editing simulation data."""
    i = wp.tid()
    local = shape_poses[indices[i]]
    if parents[i] >= 0:
        local = wp.transform_multiply(body_poses[parents[i]], local)
    output[i] = local


@wp.func
def _camera_rotation(q: wp.quat) -> wp.quat:
    """Normalize without Warp's identity fallback for zero or non-finite inputs."""
    # One norm per pose, not per pixel. Squaring any finite float32 component
    # (including very small or large values) is safe in float64.
    wide = wp.quatd(q)  # pyright: ignore[reportCallIssue]
    length = wp.length(wide)  # pyright: ignore[reportCallIssue]
    if wp.isfinite(length) and length > wp.float64(0.0):
        return wp.quat(wide * (wp.float64(1.0) / length))
    return wp.quat(wp.nan, wp.nan, wp.nan, wp.nan)


@wp.kernel(enable_backward=False)
def place_cameras(
    body_poses: wp.array[wp.transformf],
    mounts: wp.array[wp.int32],
    local_cv: wp.transformf,
    poses_gl: wp.array[wp.transformf],
    matrices_cv: wp.array3d[wp.float32],
):
    """Resolve the current optical frame from the same state as the visible geometry."""
    w = wp.tid()
    optical = local_cv
    if mounts[w] >= 0:
        parent = body_poses[mounts[w]]
        # The mount rotation acts on the camera offset as well as its axes.
        parent_q = _camera_rotation(wp.transform_get_rotation(parent))
        mount = wp.transform(wp.transform_get_translation(parent), parent_q)
        optical = wp.transform_multiply(mount, local_cv)
    position = wp.transform_get_translation(optical)
    rotation = _camera_rotation(wp.transform_get_rotation(optical))
    if not wp.isfinite(position) or not wp.isfinite(rotation):
        # Keep invalid transforms out of ray traversal. No pixel from the
        # placeholder is published, even during asynchronous graph replay.
        wp.printf(
            "Invalid optical pose in world %d (non-finite pose or zero quaternion)\n",
            w,
        )
        poses_gl[w] = wp.transform_identity()
        for i in range(4):
            for j in range(4):
                matrices_cv[w, i, j] = wp.nan
        return

    # SensorCamera and pointcloud lifting consume this exact GL pose.
    gl = wp.transform(position, rotation * wp.quat(1.0, 0.0, 0.0, 0.0))
    poses_gl[w] = gl
    matrix = wp.transform_to_matrix(gl)
    for i in range(4):
        matrices_cv[w, i, 0] = matrix[i, 0]
        matrices_cv[w, i, 1] = -matrix[i, 1]
        matrices_cv[w, i, 2] = -matrix[i, 2]
        matrices_cv[w, i, 3] = matrix[i, 3]


@wp.kernel(enable_backward=False)
def unpack(
    color: wp.array3d[wp.uint32],
    forward_depth: wp.array3d[wp.float32],
    shape: wp.array3d[wp.uint32],
    labels: wp.array[wp.int32],
    surface_labels: wp.array[wp.int32],
    rays_gl: wp.array4d[wp.vec3f],
    poses_gl: wp.array[wp.transformf],
    matrices_cv: wp.array3d[wp.float32],
    near: float,
    far: float,
    flags: int,
    rgb: wp.array4d[wp.uint8],
    depth: wp.array4d[wp.float32],
    segmentation: wp.array4d[wp.int32],
    cloud: wp.array4d[wp.float32],
):
    """Unpack sRGB, gate the first hit by optical depth and lift it into world space."""
    w, y, x = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    z = forward_depth[w, y, x]
    calibrated = matrices_cv[w, 3, 3] == 1.0
    valid = calibrated and z >= near and z <= far
    if (flags & 1) != 0:
        packed = wp.uint32(0)
        if valid:
            packed = color[w, y, x]
        rgb[w, y, x, 0] = wp.uint8(packed & wp.uint32(255))
        rgb[w, y, x, 1] = wp.uint8((packed >> wp.uint32(8)) & wp.uint32(255))
        rgb[w, y, x, 2] = wp.uint8((packed >> wp.uint32(16)) & wp.uint32(255))
    if (flags & 2) != 0:
        depth[w, y, x, 0] = (z if valid else 0.0) if calibrated else wp.nan
    if (flags & 4) != 0:
        instance = int(0) if calibrated else int(-1)
        if valid:
            index = shape[w, y, x]
            if index < wp.uint32(labels.shape[0]):
                instance = labels[int(index)]
            elif index == wp.uint32(0xFFFFFFFD):
                # Newton 1.8 uses one sentinel for all triangle surfaces in a view.
                instance = surface_labels[w]
        segmentation[w, y, x, 0] = instance
    if (flags & 8) != 0:
        xyz = wp.vec3(0.0) if calibrated else wp.vec3(wp.nan)
        if valid:
            ray = rays_gl[y, x, 0, 1]
            xyz = wp.transform_point(  # pyright: ignore[reportCallIssue]
                poses_gl[w], ray * (-z / ray[2])
            )
        cloud[w, y, x, 0] = xyz[0]
        cloud[w, y, x, 1] = xyz[1]
        cloud[w, y, x, 2] = xyz[2]
