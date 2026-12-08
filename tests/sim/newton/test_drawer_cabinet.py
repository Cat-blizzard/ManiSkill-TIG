# Verifies a generated drawer cabinet loaded from URDF: a joint force pulls the drawer
# open and pushes it shut along the axis the URDF defines, in 1 and 1024 environments.

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import warp as wp

from benchmarks.scenes.drawer import (
    DAMPING,
    FORCE,
    LIMIT_TOLERANCE,
    OFF_AXIS_TOLERANCE,
    STROKE,
    Array,
    build_drawer,
    drawer_cabinet,
    run_pull_and_push,
)


def _check(result: dict[str, Array], drawer_mass: float) -> None:
    qpos, handle, axis = result["qpos"], result["handle"], result["axis"]
    steps = (qpos.shape[1] - 1) // 2
    # The handle moves along the expected world axis through its start.
    offset = handle - handle[:, :1]
    along = offset @ axis
    off_axis = np.linalg.norm(offset - along[..., None] * axis, axis=2)
    assert off_axis.max() <= OFF_AXIS_TOLERANCE, off_axis.max()
    # It moves as far as the joint does, in the same direction.
    np.testing.assert_allclose(along, qpos - qpos[:, :1], atol=1e-4)
    # Before the open limit the drawer follows m x'' = F - d x' from rest, which
    # checks the mass and the URDF damping. The 1/240 s steps lag the continuous
    # solution by about 4e-4 m.
    tau = drawer_mass / DAMPING
    t: Array = np.arange(steps + 1, dtype=np.float64) / 60.0
    free: Array = (FORCE / DAMPING) * (t - tau * (1.0 - np.exp(-t / tau)))
    before: Array = free < STROKE - 0.01
    count = int(np.count_nonzero(before))
    assert count > 30
    np.testing.assert_allclose(
        qpos[:, : steps + 1][:, before],
        np.broadcast_to(free[before], (qpos.shape[0], count)),
        atol=1e-3,
    )
    # Full stroke: the pull reaches the open limit and the push the closed one.
    # The default joint limits are soft and the drawer bounces off them, so the
    # positions at the end of each phase are not asserted here.
    assert np.all(qpos[:, : steps + 1].max(axis=1) >= STROKE - LIMIT_TOLERANCE)
    assert np.all(qpos[:, steps:].min(axis=1) <= LIMIT_TOLERANCE)


def test_drawer_axis_and_mass_come_from_the_urdf(tmp_path: Path) -> None:
    cabinet = drawer_cabinet()
    np.testing.assert_allclose(cabinet.axis_in_cabinet, [1.0, 0.0, 0.0], atol=1e-12)
    assert 1.1 < cabinet.drawer_mass < 1.3
    sim, articulation, _ = build_drawer(tmp_path, 1, None)
    model: Any = sim.model
    drawer = articulation.find_link_by_name("drawer")
    bodies = cast(Any, articulation.physics_articulation).link_body_indices.numpy()[0]
    masses = model.body_mass.numpy()[bodies]
    np.testing.assert_allclose(masses[drawer.index], cabinet.drawer_mass, rtol=1e-6)
    np.testing.assert_allclose(
        cast(Array, articulation.get_qlimits().numpy())[0, 0], [0.0, STROKE], atol=1e-7
    )
    sim.close()


def test_drawer_slides_along_its_axis_in_one_env(tmp_path: Path) -> None:
    _check(run_pull_and_push(tmp_path, 1, None), drawer_cabinet().drawer_mass)


@pytest.mark.gpu_sim
def test_drawer_slides_along_its_axis_in_1024_envs(tmp_path: Path) -> None:
    if not wp.is_cuda_available():
        pytest.skip("CUDA is not available")
    _check(run_pull_and_push(tmp_path, 1024, "cuda:0"), drawer_cabinet().drawer_mass)
