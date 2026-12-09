"""Convert MS4 builder records to plain JSON and back.

The ManiSkill 3 reference runner (``benchmarks/ms3``) cannot import MS4, since both
packages are called ``mani_skill``. Scenes are therefore written once with MS4 builders
and handed to it as JSON. Every record becomes an object tagged with its class name;
non-finite floats become ``{"__float__": "inf"}`` so the files stay strict JSON.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np

from mani_skill.sim.core.builders import records
from mani_skill.sim.core.builders.actor import ActorBuilder
from mani_skill.sim.core.builders.articulation import ArticulationBuilder

RECORD_TAG = "__record__"
FLOAT_TAG = "__float__"

_RECORD_TYPES: dict[str, type[Any]] = {
    name: value
    for name, value in vars(records).items()
    if isinstance(value, type) and dataclasses.is_dataclass(value)
}


def to_json(value: Any) -> Any:
    """Return ``value`` as JSON-compatible data.

    Args:
        value: A record, a container of records, or a plain value.

    Returns:
        Dicts, lists, strings, numbers, booleans and None only.
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        out: dict[str, Any] = {RECORD_TAG: type(value).__name__}
        for field in dataclasses.fields(value):
            out[field.name] = to_json(getattr(value, field.name))
        return out
    if isinstance(value, Mapping):
        mapping = cast(Mapping[Any, Any], value)
        return {str(key): to_json(item) for key, item in mapping.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(item) for item in cast(Sequence[Any], value)]
    if isinstance(value, np.ndarray):
        return to_json(cast(Any, value).tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return {FLOAT_TAG: repr(value)}
    return value


def from_json(data: Any) -> Any:
    """Invert :func:`to_json`.

    Lists come back as tuples, which is how records store vectors and limits.

    Args:
        data: Output of :func:`to_json`, possibly after a JSON round trip.

    Returns:
        The records and values ``data`` describes.
    """
    if isinstance(data, Mapping):
        mapping = cast(Mapping[str, Any], data)
        if FLOAT_TAG in mapping:
            return float(cast(str, mapping[FLOAT_TAG]))
        if RECORD_TAG in mapping:
            cls = _RECORD_TYPES[cast(str, mapping[RECORD_TAG])]
            fields = {
                key: from_json(item)
                for key, item in mapping.items()
                if key != RECORD_TAG
            }
            return cls(**fields)
        return {key: from_json(item) for key, item in mapping.items()}
    if isinstance(data, list):
        return tuple(from_json(item) for item in cast(list[Any], data))
    return data


def actor_to_json(builder: ActorBuilder) -> dict[str, Any]:
    """Describe an actor builder's physical content as JSON.

    Visual records are left out: the reference runner does not render.

    Args:
        builder: The actor builder, before or after it is built.

    Returns:
        Name, body type, initial pose, scene indices, collision records and mass
        properties.
    """
    return {
        "name": builder.name,
        "body_type": builder.body_type,
        "initial_pose": to_json(builder.initial_pose),
        "scene_idxs": builder.scene_idxs,
        "collisions": [to_json(record) for record in builder.collision_records],
        "mass_properties": to_json(builder.mass_properties),
    }


def articulation_to_json(builder: ArticulationBuilder) -> dict[str, Any]:
    """Describe an articulation builder's physical content as JSON.

    Args:
        builder: The articulation builder, for example one a URDF loader returned.

    Returns:
        Name, initial pose, collision filtering, mimic records and, for every link in
        builder order, its name, parent index, incoming joint record, collision records,
        mass properties and gravity flag.
    """
    return {
        "name": builder.name,
        "initial_pose": to_json(builder.initial_pose),
        "scene_idxs": builder.scene_idxs,
        "disable_self_collisions": builder.disable_self_collisions,
        "disabled_collision_pairs": [
            list(pair) for pair in builder.disabled_collision_pairs
        ],
        "mimic_joints": [to_json(record) for record in builder.mimic_joint_records],
        "links": [
            {
                "name": link.link_name,
                "parent": None if link.parent is None else link.parent.index,
                "joint": to_json(link.joint_record),
                "collisions": [to_json(record) for record in link.collision_records],
                "mass_properties": to_json(link.mass_properties),
                "disable_gravity": link.disable_gravity,
            }
            for link in builder.link_builders
        ],
    }
