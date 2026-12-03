"""Agent interface and the shared actor-critic machinery."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
from torch import nn

from merton.agents.common import Rollout, RunningMeanStd, generalized_advantages
from merton.agents.policy import GaussianPolicy, ValueNet
from merton.markets.base import VectorEnv
from merton.utils.seeding import make_generator

if TYPE_CHECKING:
    from merton.utils.config import AgentConfig


class Agent(ABC):
    """A learner that improves its policy one batch of episodes at a time."""

    stochastic = True  # trains by sampling actions from the Gaussian policy

    def __init__(self, cfg: AgentConfig, env: VectorEnv, seed: int) -> None:
        self.cfg = cfg
        self.env = env
        self.policy = GaussianPolicy(
            env.obs_dim,
            env.act_dim,
            hidden=cfg.hidden,
            activation=cfg.activation,
            init_std=cfg.init_std,
            min_std=cfg.min_std,
            learn_std=cfg.learn_std,
            normalize_obs=cfg.normalize_obs,
        )
        # Separate stream for action sampling, so exploration noise and market
        # noise are independent and individually reproducible.
        self.generator = make_generator(seed + 1_000_003)
        self.optimizer: torch.optim.Optimizer

    def modules(self) -> dict[str, nn.Module]:
        return {"policy": self.policy}

    def make_optimizer(self) -> torch.optim.Optimizer:
        params = [p for m in self.modules().values() for p in m.parameters()]
        return torch.optim.Adam(params, lr=self.cfg.lr, eps=1e-5)

    def set_lr_fraction(self, fraction: float) -> None:
        """Scale the learning rate (used for linear annealing)."""
        for group in self.optimizer.param_groups:
            group["lr"] = self.cfg.lr * fraction

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic evaluation policy."""
        return self.policy.act(obs)

    def optimizer_step(self, loss: torch.Tensor) -> float:
        """Backpropagate, clip the global gradient norm and update. Returns the norm."""
        self.optimizer.zero_grad()
        loss.backward()
        params = [p for group in self.optimizer.param_groups for p in group["params"]]
        norm = nn.utils.clip_grad_norm_(params, self.cfg.max_grad_norm)
        self.optimizer.step()
        return float(norm)

    def state_dict(self) -> dict[str, dict]:
        return {name: module.state_dict() for name, module in self.modules().items()}

    @abstractmethod
    def train_iteration(self) -> dict[str, float]:
        """Collect experience, update the parameters and return diagnostics."""


class ActorCritic(Agent):
    """Adds a learned state-value baseline with normalized targets."""

    def __init__(self, cfg: AgentConfig, env: VectorEnv, seed: int) -> None:
        super().__init__(cfg, env, seed)
        self.value = ValueNet(
            env.obs_dim,
            hidden=cfg.hidden,
            activation=cfg.activation,
            obs_norm=self.policy.obs_norm,
        )
        self.value_norm = RunningMeanStd()

    def modules(self) -> dict[str, nn.Module]:
        return {"policy": self.policy, "value": self.value}

    @torch.no_grad()
    def advantages(self, rollout: Rollout) -> tuple[torch.Tensor, torch.Tensor]:
        """GAE advantages and normalized value targets, both (T, B)."""
        values = self.value_norm.denormalize(self.value(rollout.obs))
        advantages, targets = generalized_advantages(
            rollout.rewards, values, lam=self.cfg.gae_lambda
        )
        self.value_norm.update(targets)
        return advantages, self.value_norm.normalize(targets)
