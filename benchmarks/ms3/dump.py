"""Read back what PhysX built for a ManiSkill 3 scene: bodies, shapes, joints, drives.

Poses are written as ``{"p": [x, y, z], "q": [w, x, y, z]}`` (SAPIEN's order); the MS4
side converts. Convex mesh vertices are written with their scale applied.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import sapien


def pose_dict(pose: sapien.Pose) -> dict:
    """A SAPIEN pose as plain lists."""
    return {"p": [float(v) for v in pose.p], "q": [float(v) for v in pose.q]}


def shape_dict(shape: Any) -> dict:
    """One collision shape: type, local pose, size, material."""
    kind = type(shape).__name__.replace("PhysxCollisionShape", "").lower()
    material = shape.physical_material
    out: dict[str, Any] = {
        "type": kind,
        "local_pose": pose_dict(shape.local_pose),
        "static_friction": float(material.static_friction),
        "dynamic_friction": float(material.dynamic_friction),
        "restitution": float(material.restitution),
    }
    if kind == "box":
        out["half_size"] = [float(v) for v in shape.half_size]
    elif kind == "sphere":
        out["radius"] = float(shape.radius)
    elif kind in ("capsule", "cylinder"):
        out["radius"] = float(shape.radius)
        out["half_length"] = float(shape.half_length)
    elif kind == "convexmesh":
        scale = np.asarray(shape.scale, dtype=np.float64)
        out["vertices"] = (
            np.asarray(shape.vertices, dtype=np.float64) * scale
        ).tolist()
    elif kind == "trianglemesh":
        out["vertex_count"] = int(len(shape.vertices))
    return out


def body_dict(component: Any) -> dict:
    """A rigid body or articulation link component."""
    out: dict[str, Any] = {
        "pose": pose_dict(component.entity_pose),
        "shapes": [shape_dict(shape) for shape in component.collision_shapes],
    }
    if hasattr(component, "mass"):
        out.update(
            mass=float(component.mass),
            cmass_local_pose=pose_dict(component.cmass_local_pose),
            inertia=[float(v) for v in component.inertia],
            linear_damping=float(component.linear_damping),
            angular_damping=float(component.angular_damping),
            disable_gravity=bool(component.disable_gravity),
        )
    return out


def joint_dict(joint: Any) -> dict:
    """A PhysX articulation joint: frame, limits, friction and drive."""
    parent = joint.parent_link
    out: dict[str, Any] = {
        "type": str(joint.type),
        "global_pose": pose_dict(joint.global_pose),
        "parent": None if parent is None else parent.name,
        "child": joint.child_link.name,
        "pose_in_parent": pose_dict(joint.pose_in_parent),
        "pose_in_child": pose_dict(joint.pose_in_child),
        # The joint frame on the parent's side, which a prismatic joint's coordinate
        # does not move (global_pose is on the child's side).
        "parent_frame": (
            None
            if parent is None
            else pose_dict(parent.entity_pose * joint.pose_in_parent)
        ),
    }
    if joint.dof > 0:
        limits = np.asarray(joint.limits, dtype=np.float64).reshape(-1, 2)
        out.update(
            limits=limits[0].tolist(),
            friction=float(joint.friction),
            stiffness=float(joint.stiffness),
            damping=float(joint.damping),
            force_limit=float(joint.force_limit),
            armature=float(np.ravel(joint.armature)[0]),
            drive_mode=str(joint.drive_mode),
        )
    return out


def articulation_dict(articulation: Any) -> dict:
    """Every link and joint of environment 0 of a ManiSkill 3 articulation."""
    links = {link.name: body_dict(link._objs[0]) for link in articulation.links}
    joints = {}
    for joint in articulation.joints:
        # The PhysX object's name carries a scene prefix ("scene-0-panda_..."); the
        # ManiSkill 3 joint's name is the URDF's. ManiSkill 3's MJCF loader leaves the
        # joints of jointless bodies unnamed: they are kept apart by their child link.
        data = joint_dict(joint._objs[0])
        name = joint.name
        if not name and data["parent"] is not None:
            name = f"<{data['child']}>"
        joints[name] = data
    return {"links": links, "joints": joints}


def actor_dict(actor: Any) -> dict:
    """Environment 0 of a ManiSkill 3 actor."""
    entity = actor._objs[0]
    component = entity.find_component_by_type(sapien.physx.PhysxRigidBaseComponent)
    out = body_dict(component)
    out["body_type"] = actor.px_body_type
    return out


def scene_dict(env: Any) -> dict:
    """The robot, URDF and MJCF articulations, rebuilt articulations and actors of a
    ParityEnv."""
    articulations = {}
    if env.scene_spec.get("robot"):
        articulations["robot"] = articulation_dict(env.agent.robot)
    for name, articulation in {
        **env.urdfs,
        **env.mjcfs,
        **env.articulations_by_name,
    }.items():
        articulations[name] = articulation_dict(articulation)
    actors = {name: actor_dict(actor) for name, actor in env.scene.actors.items()}
    return {"articulations": articulations, "actors": actors}
