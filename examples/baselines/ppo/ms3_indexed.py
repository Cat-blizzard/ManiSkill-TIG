"""Indexed writes for the pinned MS3 3.0.1 GPU reference adapter.

MS3 masks task initialization but its two reset-time calls to _gpu_apply_all
also write every sibling's fetched root pose back to PhysX. That round trip
is not an identity. Index only the root-pose writes at both reset stages.
This module runs only inside the MS3 process. No global registration changes.
"""

from __future__ import annotations

from typing import Any

import sapien
import torch
from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv

from mani_skill.envs.scene import ManiSkillScene


class _IndexedScene(ManiSkillScene):
    _selected: torch.Tensor | None = None
    _robot_rows: torch.Tensor | None = None

    def select(self, ids: torch.Tensor) -> None:
        """Convert world IDs to the Panda's articulation buffer indices."""
        if self._robot_rows is None:
            (panda,) = self.articulations.values()
            order = torch.arange(len(self.sub_scenes), device=self.device)
            if not torch.equal(panda._scene_idxs, order):
                raise RuntimeError("unexpected MS3 PickCube scene index mapping")
            self._robot_rows = panda._data_index
        self._selected = self._robot_rows[ids].to(torch.int32).contiguous()

    def _gpu_apply_all(self) -> None:
        if self._selected is None:
            super()._gpu_apply_all()
            return
        if self._needs_fetch:
            raise RuntimeError("PhysX must fetch before applying a second reset")
        # Preserve MS3's masked writes and full apply for the other channels.
        # SAPIEN 3.0.3 gpuApplyArticulationQpos(indices) uses the length but
        # substitutes its default index buffer. Sparse calls reset wrong rows.
        # See haosulab/SAPIEN 3.0.3, src/physx/physx_system.cpp:802-895.
        self.px.gpu_apply_rigid_dynamic_data()
        self.px.gpu_apply_articulation_qpos()
        self.px.gpu_apply_articulation_qvel()
        self.px.gpu_apply_articulation_qf()
        self.px.gpu_apply_articulation_root_pose(sapien.CudaArray(self._selected))
        self.px.gpu_apply_articulation_root_velocity()
        self.px.gpu_apply_articulation_target_position()
        self.px.gpu_apply_articulation_target_velocity()
        self._needs_fetch = True


class IndexedPickCube(PickCubeEnv):
    """Keep the MS3 task, sampler, rewards, dynamics and controller unchanged."""

    def _setup_scene(self) -> None:
        # Use the stock PhysX system and grid. Bind the scene before any actors
        # or articulations are created, so all entities share this instance.
        super()._setup_scene()
        self.scene = _IndexedScene(
            self.scene.sub_scenes,
            sim_config=self.sim_config,
            device=self.device,
            parallel_in_single_scene=self._parallel_in_single_scene,
            backend=self.backend,
        )

    def reset(self, *, seed: Any = None, options: dict[str, Any] | None = None):
        ids = (options or {}).get("env_idx")
        if ids is None or len(ids) == self.num_envs:
            return super().reset(seed=seed, options=options)
        scene = self.scene
        scene.select(ids)
        try:
            return super().reset(seed=seed, options=options)
        finally:
            scene._selected = None
