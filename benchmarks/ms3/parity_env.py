"""The ManiSkill 3 side of the benchmark scenes: rebuild an exported MS4 scene in SAPIEN.

Runs inside a ManiSkill 3.0.1 environment and imports only ManiSkill 3, SAPIEN, torch
and numpy. The scene comes as the JSON that ``benchmarks/common/records_io.py`` writes:

- ``robot``: a ManiSkill 3 robot uid, its root position and whether episodes start at
  its ``rest`` keyframe;
- ``ground``: whether to add ManiSkill 3's ground plane;
- ``urdfs``: URDF files loaded with ManiSkill 3's own URDF loader;
- ``mjcfs``: MJCF files loaded with ManiSkill 3's own MJCF loader, one articulation
  each;
- ``actors`` and ``articulations``: MS4 builder records, rebuilt with SAPIEN builders.

Conventions converted here: MS4 quaternions are xyzw, SAPIEN's wxyz; an MS4 plane's
normal is the z-axis of its pose (Newton's convention), a SAPIEN plane's the x-axis.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from typing import Any

import numpy as np
import sapien
import torch
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils.building.ground import build_ground
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import SimConfig

RECORD = "__record__"

# Rotates the SAPIEN plane normal (+x) onto the MS4 plane normal (+z): -90 deg about y.
_X_TO_Z = sapien.Pose(q=[math.cos(-math.pi / 4), 0.0, math.sin(-math.pi / 4), 0.0])

JOINT_TYPES = {
    "FixedJointRecord": "fixed",
    "RevoluteJointRecord": "revolute",
    "RevoluteUnwrappedJointRecord": "revolute_unwrapped",
    "PrismaticJointRecord": "prismatic",
    "ContinuousJointRecord": "revolute",
}


def num(value: Any) -> Any:
    """Decode the ``{"__float__": "inf"}`` tags of non-finite floats."""
    if isinstance(value, dict) and "__float__" in value:
        return float(value["__float__"])
    if isinstance(value, list):
        return [num(item) for item in value]
    return value


def mesh_file(record: dict) -> str:
    """Return the mesh file of an MS4 mesh record, writing inline mesh data to an OBJ.

    SAPIEN builders load meshes only from files; inline meshes are written once per
    content into the temporary directory.
    """
    if record["filename"]:
        return record["filename"]
    mesh = record["mesh"]
    lines = [f"v {x!r} {y!r} {z!r}" for x, y, z in mesh["vertices"]]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in mesh["faces"]]
    text = "\n".join(lines) + "\n"
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    path = os.path.join(tempfile.gettempdir(), f"ms4_inline_mesh_{digest}.obj")
    if not os.path.exists(path):
        partial = f"{path}.{os.getpid()}"
        with open(partial, "w") as file:
            file.write(text)
        os.replace(partial, path)
    return path


def to_pose(record: dict | None) -> sapien.Pose:
    """Convert an MS4 ``PoseRecord`` (xyzw) to a SAPIEN pose (wxyz)."""
    if record is None:
        return sapien.Pose()
    x, y, z, w = record["orientation"]
    return sapien.Pose(p=list(record["position"]), q=[w, x, y, z])


def to_material(record: dict | None) -> Any:
    """Convert an MS4 ``PhysicalMaterialRecord``; None keeps the scene default."""
    if record is None:
        return None
    return sapien.physx.PhysxMaterial(
        static_friction=record["static_friction"],
        dynamic_friction=record["dynamic_friction"],
        restitution=record["restitution"],
    )


def add_collisions(builder: Any, collisions: list[dict]) -> None:
    """Add MS4 collision records to a SAPIEN actor or link builder."""
    for c in collisions:
        kind = c[RECORD]
        pose = to_pose(c["pose"])
        material = to_material(c["material"])
        if kind == "PlaneCollisionRecord":
            builder.add_plane_collision(pose=pose * _X_TO_Z, material=material)
        elif kind == "BoxCollisionRecord":
            builder.add_box_collision(
                pose=pose,
                half_size=tuple(c["half_size"]),
                material=material,
                density=c["density"],
            )
        elif kind == "SphereCollisionRecord":
            builder.add_sphere_collision(
                pose=pose, radius=c["radius"], material=material, density=c["density"]
            )
        elif kind == "CapsuleCollisionRecord":
            builder.add_capsule_collision(
                pose=pose,
                radius=c["radius"],
                half_length=c["half_length"],
                material=material,
                density=c["density"],
            )
        elif kind == "CylinderCollisionRecord":
            builder.add_cylinder_collision(
                pose=pose,
                radius=c["radius"],
                half_length=c["half_length"],
                material=material,
                density=c["density"],
            )
        elif kind == "ConvexMeshCollisionRecord":
            builder.add_convex_collision_from_file(
                mesh_file(c),
                pose=pose,
                scale=tuple(c["scale"]),
                material=material,
                density=c["density"],
            )
        elif kind == "MultipleConvexMeshCollisionRecord":
            builder.add_multiple_convex_collisions_from_file(
                c["filename"],
                pose=pose,
                scale=tuple(c["scale"]),
                material=material,
                density=c["density"],
            )
        elif kind == "NonconvexMeshCollisionRecord":
            builder.add_nonconvex_collision_from_file(
                mesh_file(c), pose=pose, scale=tuple(c["scale"]), material=material
            )
        else:
            raise ValueError(f"unknown collision record {kind}")


def set_mass(builder: Any, record: dict | None) -> None:
    """Apply an MS4 ``MassPropertiesRecord`` if there is one."""
    if record is not None:
        builder.set_mass_and_inertia(
            record["mass"], to_pose(record["cmass_local_pose"]), list(record["inertia"])
        )


def build_actor(scene: Any, data: dict) -> Any:
    """Rebuild an MS4 actor description in a ManiSkill 3 scene."""
    builder = scene.create_actor_builder()
    add_collisions(builder, data["collisions"])
    set_mass(builder, data["mass_properties"])
    builder.initial_pose = to_pose(data["initial_pose"])
    if data["scene_idxs"] is not None:
        builder.set_scene_idxs(list(data["scene_idxs"]))
    body_type = data["body_type"]
    if body_type == "static":
        return builder.build_static(name=data["name"])
    if body_type == "kinematic":
        return builder.build_kinematic(name=data["name"])
    return builder.build(name=data["name"])


def build_articulation(scene: Any, data: dict) -> Any:
    """Rebuild an MS4 articulation description in a ManiSkill 3 scene.

    Joint drives are applied after building, in PhysX's force mode, as ManiSkill 3's
    controllers do.
    """
    builder = scene.create_articulation_builder()
    links: list[Any] = []
    for link in data["links"]:
        parent = None if link["parent"] is None else links[link["parent"]]
        lb = builder.create_link_builder(parent)
        lb.set_name(link["name"])
        add_collisions(lb, link["collisions"])
        set_mass(lb, link["mass_properties"])
        joint = link["joint"]
        if parent is not None:
            kind = joint[RECORD]
            limits = num(joint.get("limits", [0.0, 0.0]))
            if kind == "ContinuousJointRecord":
                limits = [-np.inf, np.inf]
            lb.set_joint_name(joint["name"])
            lb.set_joint_properties(
                JOINT_TYPES[kind],
                limits=[limits] if kind != "FixedJointRecord" else [],
                pose_in_parent=to_pose(joint["pose_in_parent"]),
                pose_in_child=to_pose(joint["pose_in_child"]),
                friction=joint["friction"],
                damping=joint["damping"],
            )
        links.append(lb)
    if data["disable_self_collisions"]:
        builder.disable_self_collisions = True
    builder.set_initial_pose(to_pose(data["initial_pose"]))
    articulation = builder.build(
        name=data["name"], fix_root_link=data.get("fix_root_link", True)
    )
    for link in data["links"]:
        joint = link["joint"]
        if link["parent"] is None or joint[RECORD] == "FixedJointRecord":
            continue
        target = articulation.joints_map[joint["name"]]
        for obj in target._objs:
            obj.set_armature(np.array([joint["armature"]], dtype=np.float32))
        drive = joint["drive"]
        if drive is not None:
            target.set_drive_properties(
                drive["stiffness"],
                drive["damping"],
                force_limit=num(drive["force_limit"]),
                mode="force",
            )
    return articulation


@register_env("ParityScene-v1", max_episode_steps=10**9)
class ParityEnv(BaseEnv):
    """A ManiSkill 3 environment built from an exported MS4 scene."""

    SUPPORTED_REWARD_MODES = ["none"]

    def __init__(self, *args, scene_spec: dict, **kwargs):
        self.scene_spec = scene_spec
        self.joint_force: float | None = None
        """Joint force applied to the first URDF articulation every physics step."""
        robot = scene_spec.get("robot")
        super().__init__(*args, robot_uids=robot["uid"] if robot else "none", **kwargs)

    @property
    def _default_sim_config(self):
        sim = self.scene_spec["sim"]
        return SimConfig(sim_freq=sim["sim_freq"], control_freq=sim["control_freq"])

    def _load_agent(self, options: dict) -> None:
        robot = self.scene_spec.get("robot")
        position = robot["position"] if robot else [0.0, 0.0, 0.0]
        super()._load_agent(options, sapien.Pose(p=position))

    def _load_scene(self, options: dict) -> None:
        self.ground = (
            build_ground(self.scene) if self.scene_spec.get("ground") else None
        )
        self.urdfs = {}
        for urdf in self.scene_spec.get("urdfs", []):
            loader = self.scene.create_urdf_loader()
            loader.fix_root_link = urdf.get("fix_root_link", True)
            loader.disable_self_collisions = urdf.get("disable_self_collisions", False)
            builder = loader.parse(urdf["path"])["articulation_builders"][0]
            builder.initial_pose = to_pose(urdf["pose"])
            self.urdfs[urdf["name"]] = builder.build(name=urdf["name"])
        self.mjcfs = {}
        for mjcf in self.scene_spec.get("mjcfs", []):
            # As ManiSkill 3's control tasks load their robots.
            loader = self.scene.create_mjcf_loader()
            loader.name = mjcf["name"]
            builder = loader.parse(mjcf["path"])["articulation_builders"][0]
            builder.initial_pose = sapien.Pose()
            self.mjcfs[mjcf["name"]] = builder.build()
        self.actors_by_name = {
            data["name"]: build_actor(self.scene, data)
            for data in self.scene_spec.get("actors", [])
        }
        self.articulations_by_name = {
            data["name"]: build_articulation(self.scene, data)
            for data in self.scene_spec.get("articulations", [])
        }
        # As M1: while building, before PhysX GPU is set up.
        run = self.scene_spec.get("run", {})
        if run.get("zero_actor_damping"):
            for actor in self.actors_by_name.values():
                zero_actor_damping(actor)
        variant = run.get("variant", "default")
        if variant in ("zeroed", "zero_link_damping"):
            for articulation in (
                *self.urdfs.values(),
                *self.mjcfs.values(),
                *self.articulations_by_name.values(),
            ):
                zero_physx_defaults(articulation, joint_friction=variant == "zeroed")

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict) -> None:
        robot = self.scene_spec.get("robot")
        if robot and robot.get("init") == "rest":
            rest = torch.as_tensor(
                self.agent.keyframes["rest"].qpos,
                dtype=torch.float32,
                device=self.device,
            )
            self.agent.reset(rest.repeat(len(env_idx), 1))
        start = self.scene_spec.get("task", {}).get("init")
        if start is not None:
            self._apply_start(start)

    def _apply_start(self, start: dict) -> None:
        """Set a start other than rest, each part optional: ``tracked`` is ``robot``
        or an articulation's name, ``qpos`` and ``qvel`` (zero if left out) have one row
        per world; ``actor_poses`` maps
        an actor to one (x, y, z, qx, qy, qz, qw) row per world; ``actor_velocities``
        maps an actor to one (vx, vy, vz, wx, wy, wz) row, for every world or per
        world."""
        if "qpos" in start:
            qpos = torch.as_tensor(
                start["qpos"], dtype=torch.float32, device=self.device
            )
            qvel = torch.as_tensor(
                start.get("qvel", torch.zeros_like(qpos).tolist()),
                dtype=torch.float32,
                device=self.device,
            )
            if start["tracked"] == "robot":
                self.agent.reset(qpos)
            else:
                tracked = start["tracked"]
                articulation = (
                    self.urdfs[tracked]
                    if tracked in self.urdfs
                    else self.articulations_by_name[tracked]
                )
                articulation.set_qpos(qpos)
                articulation.set_qvel(qvel)
        for name, rows in start.get("actor_poses", {}).items():
            pose = torch.as_tensor(rows, dtype=torch.float32, device=self.device)
            wxyz = torch.cat([pose[:, 6:7], pose[:, 3:6]], dim=1)
            self.actors_by_name[name].set_pose(Pose.create_from_pq(pose[:, :3], wxyz))
        for name, rows in start.get("actor_velocities", {}).items():
            velocity = torch.as_tensor(rows, dtype=torch.float32, device=self.device)
            velocity = velocity.expand(self.num_envs, 6)
            actor = self.actors_by_name[name]
            actor.set_linear_velocity(velocity[:, :3])
            actor.set_angular_velocity(velocity[:, 3:])

    def _before_simulation_step(self) -> None:
        if self.joint_force is None or not self.urdfs:
            return
        articulation = next(iter(self.urdfs.values()))
        articulation.set_qf(
            torch.full(
                (self.num_envs, articulation.max_dof),
                self.joint_force,
                device=self.device,
            )
        )
        if self.gpu_sim_enabled:
            # Only the joint force buffer: _gpu_apply_all would also write back the qpos
            # fetched at the start of the control step.
            self.scene.px.gpu_apply_articulation_qf()

    def evaluate(self) -> dict:
        return {}

    def get_state_dict(self) -> dict:
        # ManiSkill 3.0.1's version reads the controller state of an agent; a scene
        # without robot has none.
        return self.scene.get_sim_state()

    def _get_obs_extra(self, info: dict) -> dict:
        return {}


def zero_actor_damping(actor: Any) -> None:
    """Set PhysX's default damping of a dynamic actor (linear 0, angular 0.05) to 0:
    MS4 has none."""
    for body in actor._bodies:
        if hasattr(body, "linear_damping"):
            body.linear_damping = 0.0
            body.angular_damping = 0.0


def zero_physx_defaults(articulation: Any, joint_friction: bool = True) -> None:
    """Set PhysX's default link damping (0.05) and, with ``joint_friction``, its default
    joint friction (0.05) to 0: the URDF does not ask for them and MS4 has neither.
    Joint friction given 0 while building stays 0.05; only this call clears it."""
    if joint_friction:
        for joint in articulation.active_joints:
            joint.set_friction(0.0)
    for link in articulation.links:
        for obj in link._objs:
            obj.linear_damping = 0.0
            obj.angular_damping = 0.0
