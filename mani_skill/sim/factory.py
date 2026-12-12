"""Construct the selected simulation pair at every scene build."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mani_skill.sim.core.base_sim import RENDER_MODES, BaseSim, BaseSimConfig
    from mani_skill.sim.core.utils.backend import BackendInfo


def build_simulators(
    backend: BackendInfo,
    *,
    num_envs: int,
    cfg: BaseSimConfig,
    render_mode: RENDER_MODES | None,
) -> tuple[BaseSim, BaseSim]:
    """Bind a validated backend choice to its options before allocating a scene.

    Newton shares a model between physics and rendering. Keep that ownership
    decision here so tasks and scene teardown can handle distinct instances.
    """
    if (
        backend.physics_backend not in ("newton.mj_warp", "newton.steel")
        or backend.render_backend != "newton.warp"
    ):
        raise ValueError(f"Unsupported simulation pair: {backend}")

    from mani_skill.sim.core.base_sim import BaseSimConfig
    from mani_skill.sim.newton.sim import NewtonSim
    from mani_skill.sim.newton.steel import SteelSimConfig

    if backend.physics_backend == "newton.steel":
        if type(cfg) is BaseSimConfig:
            cfg = SteelSimConfig(
                spacing=cfg.spacing,
                sim_freq=cfg.sim_freq,
                control_freq=cfg.control_freq,
            )
        elif not isinstance(cfg, SteelSimConfig):
            raise TypeError("newton.steel requires SteelSimConfig or BaseSimConfig")
    elif isinstance(cfg, SteelSimConfig):
        raise TypeError("SteelSimConfig requires physics_backend='newton.steel'")

    sim = NewtonSim(
        num_envs=num_envs,
        cfg=cfg,
        physics_device=backend.physics_device_id,
        render_device=backend.render_device_id,
        render_mode=render_mode,
    )
    return sim, sim
