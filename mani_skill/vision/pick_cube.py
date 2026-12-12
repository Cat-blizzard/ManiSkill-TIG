"""Provide reproducible example camera placements without editing the PickCube task."""

from .camera import Camera, Intrinsics, look_at


def pick_cube_cameras(width: int = 160, height: int = 120) -> tuple[Camera, Camera]:
    """Return an oblique overview and a close camera rigidly mounted on the Panda hand."""
    front = Camera(
        "front",
        Intrinsics.from_fov(width, height, 0.88, near=0.025, far=3.0),
        look_at((0.38, -0.46, 0.51), (-0.085, 0.0, 0.105)),
    )
    wrist = Camera(
        "wrist",
        Intrinsics.from_fov(width, height, 1.14, near=0.015, far=1.0),
        look_at((0.05, 0, 0.05), (0, 0, 0.22), (0, -1, 0)),
        mount="panda/panda_hand",
    )
    return front, wrist
