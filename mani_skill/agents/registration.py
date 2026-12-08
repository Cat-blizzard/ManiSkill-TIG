# Registers agents (robots) so environments can create them by uid.

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar

from mani_skill.agents.base_agent import BaseAgent
from mani_skill.utils.logging import logger

T = TypeVar("T", bound=type[BaseAgent])


@dataclass
class AgentSpec:
    """A registered agent class."""

    agent_cls: type[BaseAgent]


REGISTERED_AGENTS: dict[str, AgentSpec] = {}
"""Registered agents by uid."""


def register_agent(override: bool = False):
    """Return a class decorator that registers an agent under its ``uid``.

    Args:
        override: Whether to replace an agent already registered under the same uid.
    """

    def _register_agent(agent_cls: T) -> T:
        uid = agent_cls.uid
        if uid in REGISTERED_AGENTS:
            if not override:
                logger.warning(f"Agent {uid} is already registered. Skip registration.")
                return agent_cls
            logger.warning(f"Overriding registered agent {uid}")
        REGISTERED_AGENTS[uid] = AgentSpec(agent_cls=agent_cls)
        return agent_cls

    return _register_agent
