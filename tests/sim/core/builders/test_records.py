# Checks the record types that hold data rather than settings: inline meshes must be
# immutable, compare by content, and stand in for a mesh file in every mesh record.

import json

import numpy as np
import pytest

from benchmarks.common.records_io import from_json, to_json
from mani_skill.sim.core.builders.records import (
    ConvexMeshCollisionRecord,
    MeshData,
    MeshVisualRecord,
    NonconvexMeshCollisionRecord,
)

TETRAHEDRON_VERTICES = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
]
TETRAHEDRON_FACES = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]


def _tetrahedron() -> MeshData:
    return MeshData(vertices=TETRAHEDRON_VERTICES, faces=TETRAHEDRON_FACES)  # pyright: ignore[reportArgumentType]


def test_mesh_data_copies_into_read_only_arrays() -> None:
    vertices = np.array(TETRAHEDRON_VERTICES, dtype=np.float32)
    mesh = MeshData(vertices=vertices, faces=np.array(TETRAHEDRON_FACES))
    vertices[0, 0] = 5.0
    assert mesh.vertices.dtype == np.float64
    assert mesh.faces.dtype == np.int32
    assert mesh.vertices[0, 0] == 0.0
    with pytest.raises(ValueError):
        mesh.vertices[0, 0] = 1.0
    with pytest.raises(ValueError):
        mesh.faces[0, 0] = 1


def test_mesh_data_compares_and_hashes_by_content() -> None:
    a, b = _tetrahedron(), _tetrahedron()
    assert a == b
    assert hash(a) == hash(b)
    moved = MeshData(
        vertices=np.asarray(TETRAHEDRON_VERTICES) + 1.0,
        faces=np.asarray(TETRAHEDRON_FACES),
    )
    assert a != moved
    assert ConvexMeshCollisionRecord(mesh=a) == ConvexMeshCollisionRecord(mesh=b)


@pytest.mark.parametrize(
    ("vertices", "faces"),
    [
        (np.zeros((4, 2)), TETRAHEDRON_FACES),
        (np.zeros((0, 3)), np.zeros((0, 3))),
        (TETRAHEDRON_VERTICES, [[0, 1, 2, 3]]),
        (TETRAHEDRON_VERTICES, [[0, 1, 4]]),
        (TETRAHEDRON_VERTICES, [[0, 1, -1]]),
        ([[0.0, 0.0, np.nan], *TETRAHEDRON_VERTICES[1:]], TETRAHEDRON_FACES),
    ],
    ids=["two_columns", "empty", "quads", "missing_vertex", "negative", "nan"],
)
def test_mesh_data_rejects_malformed_meshes(vertices: object, faces: object) -> None:
    with pytest.raises(ValueError):
        MeshData(vertices=vertices, faces=faces)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    "record_type",
    [ConvexMeshCollisionRecord, NonconvexMeshCollisionRecord, MeshVisualRecord],
)
def test_mesh_records_need_exactly_one_source(record_type: type) -> None:
    assert record_type(filename="box.obj").mesh is None
    assert record_type(mesh=_tetrahedron()).filename == ""
    with pytest.raises(ValueError, match="exactly one of filename and mesh"):
        record_type()
    with pytest.raises(ValueError, match="exactly one of filename and mesh"):
        record_type(filename="box.obj", mesh=_tetrahedron())


def test_inline_meshes_survive_the_json_round_trip() -> None:
    record = ConvexMeshCollisionRecord(mesh=_tetrahedron(), scale=(1.0, 2.0, 3.0))
    restored = from_json(json.loads(json.dumps(to_json(record))))
    assert restored == record
