from merton.agents.a2c import A2C
from merton.agents.base import ActorCritic, Agent
from merton.agents.pathwise import Pathwise
from merton.agents.policy import GaussianPolicy, ValueNet
from merton.agents.ppo import PPO
from merton.agents.reinforce import Reinforce

AGENTS: dict[str, type[Agent]] = {
    "reinforce": Reinforce,
    "a2c": A2C,
    "ppo": PPO,
    "pathwise": Pathwise,
}


def make_agent(cfg, env, seed: int) -> Agent:
    try:
        cls = AGENTS[cfg.algo]
    except KeyError:
        raise ValueError(f"unknown algorithm {cfg.algo!r}; choose from {list(AGENTS)}") from None
    return cls(cfg, env, seed)


__all__ = [
    "A2C",
    "AGENTS",
    "PPO",
    "ActorCritic",
    "Agent",
    "GaussianPolicy",
    "Pathwise",
    "Reinforce",
    "ValueNet",
    "make_agent",
]
