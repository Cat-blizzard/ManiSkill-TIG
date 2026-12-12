from typing import TypeVar

from mani_skill.envs import BaseEnv

_Task = TypeVar("_Task", bound=BaseEnv)

REGISTERED_ENVS: dict[str, type[BaseEnv]] = {}


def register_env(env_id: str):
    """Decorator to register an environment class with a given ID."""

    def decorator(env_cls: type[_Task]) -> type[_Task]:
        REGISTERED_ENVS[env_id] = env_cls
        return env_cls

    return decorator
