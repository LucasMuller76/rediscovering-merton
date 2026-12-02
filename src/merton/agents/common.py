"""Building blocks shared by the policy-gradient agents."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from merton.agents.policy import GaussianPolicy, gaussian_log_prob
from merton.markets.base import VectorEnv


@dataclass
class Rollout:
    """One batch of complete episodes, time-major."""

    obs: torch.Tensor  # (T, B, obs_dim) observation *before* each action
    actions: torch.Tensor  # (T, B, act_dim) sampled (unclipped) actions
    log_probs: torch.Tensor  # (T, B) log-probability under the sampling policy
    rewards: torch.Tensor  # (T, B)

    @property
    def n_samples(self) -> int:
        return self.rewards.numel()

    def flat(self, x: torch.Tensor) -> torch.Tensor:
        """Merge the time and batch axes: (T, B, ...) -> (T * B, ...)."""
        return x.reshape(-1, *x.shape[2:])


@torch.no_grad()
def collect_rollout(env: VectorEnv, policy: GaussianPolicy, generator: torch.Generator) -> Rollout:
    """Run one batch of episodes with the stochastic policy."""
    obs = env.reset()
    obs_buf, act_buf, logp_buf, rew_buf = [], [], [], []
    for _ in range(env.n_steps):
        mean, std = policy.distribution_params(obs)
        eps = torch.randn(mean.shape, generator=generator, dtype=mean.dtype, device=mean.device)
        action = mean + std * eps
        next_obs, reward, _ = env.step(action)
        obs_buf.append(obs)
        act_buf.append(action)
        logp_buf.append(gaussian_log_prob(action, mean, std))
        rew_buf.append(reward)
        obs = next_obs
    return Rollout(
        obs=torch.stack(obs_buf),
        actions=torch.stack(act_buf),
        log_probs=torch.stack(logp_buf),
        rewards=torch.stack(rew_buf),
    )


def returns_to_go(rewards: torch.Tensor) -> torch.Tensor:
    """Undiscounted sum of current and future rewards, along the time axis (dim 0)."""
    return rewards.flip(0).cumsum(0).flip(0)


def generalized_advantages(
    rewards: torch.Tensor, values: torch.Tensor, lam: float, discount: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized advantage estimation (Schulman et al., 2016).

    All episodes terminate after the last step, so the value after it is zero.
    Returns (advantages, value targets), both of shape (T, B).
    lam = 1 gives Monte Carlo returns minus the baseline; lam = 0 gives TD errors.
    """
    n_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])
    for t in reversed(range(n_steps)):
        next_value = values[t + 1] if t + 1 < n_steps else torch.zeros_like(values[t])
        delta = rewards[t] + discount * next_value - values[t]
        running = delta + discount * lam * running
        advantages[t] = running
    return advantages, advantages + values


def standardize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return (x - x.mean()) / (x.std() + eps)


def explained_variance(prediction: torch.Tensor, target: torch.Tensor) -> float:
    """1 - Var(target - prediction) / Var(target): 1 is perfect, <= 0 is useless."""
    var = target.var()
    return float("nan") if var == 0 else float(1.0 - (target - prediction).var() / var)


class RunningMeanStd:
    """Running mean and variance (parallel/Welford update) used to normalize value targets.

    The critic predicts *normalized* returns, which keeps the same hyperparameters
    usable across risk aversions whose utilities differ by orders of magnitude.
    """

    def __init__(self, eps: float = 1e-4) -> None:
        self.mean = 0.0
        self.var = 1.0
        self.count = eps

    def update(self, x: torch.Tensor) -> None:
        x = x.detach().double()
        batch_mean, batch_var, n = x.mean().item(), x.var(unbiased=False).item(), x.numel()
        delta = batch_mean - self.mean
        total = self.count + n
        self.mean += delta * n / total
        m2 = self.var * self.count + batch_var * n + delta**2 * self.count * n / total
        self.var = m2 / total
        self.count = total

    @property
    def std(self) -> float:
        return max(self.var, 1e-12) ** 0.5

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std + self.mean
