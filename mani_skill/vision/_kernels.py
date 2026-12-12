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
        optical = wp.transform_multiply(body_poses[mounts[w]], local_cv)
    gl_to_cv = wp.transform(wp.vec3(0.0), wp.quat(1.0, 0.0, 0.0, 0.0))
    poses_gl[w] = wp.transform_multiply(optical, gl_to_cv)
    matrix = wp.transform_to_matrix(optical)
    for i in range(4):
        for j in range(4):
            matrices_cv[w, i, j] = matrix[i, j]


@wp.kernel(enable_backward=False)
def unpack(
    color: wp.array3d[wp.uint32],
    forward_depth: wp.array3d[wp.float32],
    shape: wp.array3d[wp.uint32],
    labels: wp.array[wp.int32],
    surface_labels: wp.array[wp.int32],
    rays_gl: wp.array4d[wp.vec3f],
    poses_gl: wp.array[wp.transformf],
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
    valid = z >= near and z <= far
    if (flags & 1) != 0:
        packed = wp.uint32(0)
        if valid:
            packed = color[w, y, x]
        rgb[w, y, x, 0] = wp.uint8(packed & wp.uint32(255))
        rgb[w, y, x, 1] = wp.uint8((packed >> wp.uint32(8)) & wp.uint32(255))
        rgb[w, y, x, 2] = wp.uint8((packed >> wp.uint32(16)) & wp.uint32(255))
    if (flags & 2) != 0:
        depth[w, y, x, 0] = z if valid else 0.0
    if (flags & 4) != 0:
        instance = int(0)
        if valid:
            index = shape[w, y, x]
            if index < wp.uint32(labels.shape[0]):
                instance = labels[int(index)]
            elif index == wp.uint32(0xFFFFFFFD):
                # Newton 1.8 uses one sentinel for all triangle surfaces in a view.
                instance = surface_labels[w]
        segmentation[w, y, x, 0] = instance
    if (flags & 8) != 0:
        xyz = wp.vec3(0.0)
        if valid:
            ray = rays_gl[y, x, 0, 1]
            xyz = wp.transform_point(  # pyright: ignore[reportCallIssue]
                poses_gl[w], ray * (-z / ray[2])
            )
        cloud[w, y, x, 0] = xyz[0]
        cloud[w, y, x, 1] = xyz[1]
        cloud[w, y, x, 2] = xyz[2]
