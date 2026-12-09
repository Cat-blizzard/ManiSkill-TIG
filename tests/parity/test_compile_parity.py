# Layer 1 of the parity benchmark: the model MS4 compiles for each layer 1 scene, ManiSkill
# 3's MJCF models included, against the stored ManiSkill 3 (PhysX) reference. Every value
# over its tolerance must belong to a known difference, and which known differences
# occur, and how often, is pinned here.

from collections import Counter
from pathlib import Path

from benchmarks.layers import compile_parity
from benchmarks.report import REFERENCE_DIR, Context

EXPECTED = {
    "compile_panda": {
        "default-friction": 9,
        "massless-links": 8,
        "physx-body-damping": 30,
        "physx-hull-simplified": 12,
        "physx-kinematics-rounding": 15,
        "urdf-passive-damping": 9,
    },
    "compile_xarm6_nogripper": {
        "default-friction": 7,
        "massless-links": 4,
        "physx-body-damping": 18,
        "physx-hull-simplified": 11,
        "urdf-inertia-corrected": 2,
        "urdf-passive-damping": 6,
    },
    "compile_so100": {
        "default-friction": 10,
        "massless-links": 4,
        "physx-body-damping": 18,
        "physx-hull-simplified": 20,
    },
    "compile_drawer": {
        "default-friction": 11,
        "physx-body-damping": 4,
        "physx-joint-friction": 1,
        "undriven-effort-limit": 1,
    },
    "compile_shapes": {
        "actor-mass-ignored": 3,
        "default-friction": 1,
        "physx-body-damping": 7,
        "sapien-cylinder-prism": 2,
    },
    "compile_mjcf": {
        "mjcf-armature": 33,
        "mjcf-condim-1": 19,
        "mjcf-default-friction": 9,
        "mjcf-geom-mass": 4,
        "mjcf-helper-links": 8,
        "mjcf-joint-friction": 38,
        "mjcf-motor-effort": 38,
        "mjcf-world-link": 4,
        "physx-body-damping": 70,
    },
}
"""Known difference -> number of values over tolerance it explains, per scene."""


def test_compiled_models_match_the_maniskill3_reference(tmp_path: Path) -> None:
    context = Context(
        suite="quick",
        work_dir=tmp_path,
        reference_dir=REFERENCE_DIR,
        ms3_python=None,
        record_ms3=False,
        gpu=None,
    )
    results = compile_parity.compare_scenes(context)
    found = {
        result.name: dict(
            Counter(
                "UNEXPLAINED" if difference is None else difference.key
                for _, difference in result.over()
            )
        )
        for result in results
    }
    unexplained = [
        (result.name, row)
        for result in results
        for row, difference in result.over()
        if difference is None
    ]
    assert not unexplained, unexplained[:20]
    assert found == EXPECTED


def test_every_known_difference_is_seen() -> None:
    used = {key for counts in EXPECTED.values() for key in counts}
    assert used == {d.key for d in compile_parity.KNOWN_DIFFERENCES}
