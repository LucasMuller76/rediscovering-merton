"""Common interface of the vectorized environments.

Every environment simulates a whole batch of independent episodes in PyTorch.
Episodes in a batch are synchronized (same start, exactly ``n_steps`` decisions),
so ``done`` is a plain bool. All operations are differentiable with respect to the
actions, which the pathwise (model-based) reference optimizer relies on.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import torch

PolicyFn = Callable[[torch.Tensor], torch.Tensor]
"""Deterministic policy: observations (batch, obs_dim) -> actions (batch, act_dim)."""


class StepResult(NamedTuple):
    obs: torch.Tensor  # (batch, obs_dim)
    reward: torch.Tensor  # (batch,)
    done: bool


class VectorEnv(ABC):
    obs_dim: int
    act_dim: int
    n_steps: int
    batch_size: int
    horizon: float  # in years; used to annualize welfare losses

    @abstractmethod
    def reset(self, noise: torch.Tensor | None = None) -> torch.Tensor:
        """Start a new batch of episodes and return the initial observations.

        ``noise`` is the whole episode's shocks (:meth:`sample_noise`); environments
        with a random initial state read it from there, so that rollouts sharing a
        noise tensor also share their starting points. Others ignore it.
        """

    @abstractmethod
    def step(self, action: torch.Tensor, noise: torch.Tensor | None = None) -> StepResult:
        """Advance all episodes by one decision period.

        ``noise`` optionally supplies this step's standard-normal shocks (one slice of
        :meth:`sample_noise`); if omitted the environment draws its own.
        """

    @abstractmethod
    def sample_noise(self, antithetic: bool = False) -> torch.Tensor:
        """Draw the shocks of a whole episode, shape (n_steps, batch, ...).

        Passing the same tensor to two rollouts gives *common random numbers*, which
        removes most Monte Carlo noise from the comparison of two policies.
        With ``antithetic=True`` the second half of the batch mirrors the first
        (z and -z), see :func:`antithetic_pairs`.
        """

    @abstractmethod
    def log_ce_from_mean_utility(self, mean_utility: float) -> float:
        """Convert the expected total utility of an episode into a log certainty equivalent."""


def antithetic_pairs(z: torch.Tensor) -> torch.Tensor:
    """Concatenate standard-normal shocks with their negatives along the batch axis (dim 1).

    ``z`` holds the first half of the batch: shape (n_steps, batch // 2, ...).
    """
    return torch.cat([z, -z], dim=1)


def rollout(env: VectorEnv, policy_fn: PolicyFn, noise: torch.Tensor | None = None) -> torch.Tensor:
    """Run one batch of episodes and return each episode's total utility, shape (batch,)."""
    obs = env.reset(noise)
    total = torch.zeros(env.batch_size, dtype=obs.dtype, device=obs.device)
    done = False
    for t in range(env.n_steps):
        obs, reward, done = env.step(policy_fn(obs), None if noise is None else noise[t])
        total = total + reward
    if not done:
        raise RuntimeError("environment did not terminate after n_steps")
    return total


def constant_policy(weights) -> PolicyFn:
    """Policy that always plays the same action, whatever the state."""
    w = torch.as_tensor(np.atleast_1d(np.asarray(weights, dtype=np.float64)))

    def policy(obs: torch.Tensor) -> torch.Tensor:
        return w.to(dtype=obs.dtype, device=obs.device).expand(obs.shape[0], -1)

    return policy
