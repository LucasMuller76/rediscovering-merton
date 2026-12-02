"""Neural networks shared by all agents.

* :class:`GaussianPolicy`: a diagonal Gaussian policy. The mean is an MLP of the
  observation; the standard deviation is a state-independent learnable vector
  with a lower bound, so exploration never collapses completely.
* :class:`ValueNet`: an MLP critic for the actor-critic methods.

Initialization follows common PPO practice (orthogonal weights, zero biases). The
policy's output layer is scaled by 0.01, so the initial mean action is close to 0:
the agent starts fully invested in the risk-free asset and has to *discover* that
holding risky assets pays off.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn

ACTIVATIONS: dict[str, type[nn.Module]] = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU}

LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def mlp(
    in_dim: int, out_dim: int, hidden: Sequence[int], activation: str, out_gain: float
) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = in_dim
    for h in hidden:
        layers += [_linear(width, h, gain=math.sqrt(2.0)), ACTIVATIONS[activation]()]
        width = h
    layers.append(_linear(width, out_dim, gain=out_gain))
    return nn.Sequential(*layers)


def _linear(in_dim: int, out_dim: int, gain: float) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


def gaussian_log_prob(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Log density of a diagonal Gaussian, summed over the last (action) dimension."""
    z = (x - mean) / std
    return (-0.5 * z.pow(2) - std.log() - LOG_SQRT_2PI).sum(-1)


class ObsNormalizer(nn.Module):
    """Standardizes observations with running per-feature mean and variance.

    Raw features are poorly conditioned for the networks (tau lives in [0, 1],
    log-wealth varies by a few percent), which makes some directions of the
    policy, such as a spurious trend over time, very slow to unlearn. The
    statistics are buffers, so they are saved with the policy, and they are
    only updated between iterations to keep each update self-consistent.
    """

    def __init__(self, dim: int, enabled: bool = True, clip: float = 5.0) -> None:
        super().__init__()
        self.enabled = enabled
        self.clip = clip
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return obs
        z = (obs - self.mean.to(obs.dtype)) / (self.var.to(obs.dtype) + 1e-8).sqrt()
        return z.clamp(-self.clip, self.clip)

    @torch.no_grad()
    def update(self, obs: torch.Tensor) -> None:
        if not self.enabled:
            return
        x = obs.detach().reshape(-1, obs.shape[-1]).to(self.mean.dtype)
        n = x.shape[0]
        batch_mean, batch_var = x.mean(0), x.var(0, unbiased=False)
        delta = batch_mean - self.mean
        total = self.count + n
        self.mean += delta * n / total
        m2 = self.var * self.count + batch_var * n + delta.pow(2) * self.count * n / total
        self.var.copy_(m2 / total)
        self.count.copy_(total)


class GaussianPolicy(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: Sequence[int] = (64, 64),
        activation: str = "tanh",
        init_std: float = 0.3,
        min_std: float = 0.01,
        learn_std: bool = True,
        normalize_obs: bool = True,
    ) -> None:
        super().__init__()
        if not 0 < min_std <= init_std:
            raise ValueError("need 0 < min_std <= init_std")
        self.obs_norm = ObsNormalizer(obs_dim, enabled=normalize_obs)
        self.mean_net = mlp(obs_dim, act_dim, hidden, activation, out_gain=0.01)
        self.min_std = min_std
        log_std = torch.full((act_dim,), math.log(init_std))
        if learn_std:
            self.log_std = nn.Parameter(log_std)
        else:
            self.register_buffer("log_std", log_std)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Mean action (differentiable)."""
        return self.mean_net(self.obs_norm(obs))

    def std(self) -> torch.Tensor:
        return self.log_std.exp().clamp_min(self.min_std)

    def distribution_params(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self(obs)
        return mean, self.std().expand_as(mean)

    def log_prob(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        mean, std = self.distribution_params(obs)
        return gaussian_log_prob(actions, mean, std)

    def entropy(self) -> torch.Tensor:
        """Entropy of the action distribution (the same in every state)."""
        return (self.std().log() + 0.5 + LOG_SQRT_2PI).sum()

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic action used for evaluation: the mean of the distribution."""
        return self(obs)


class ValueNet(nn.Module):
    """State-value critic; shares the policy's observation normalizer when given one."""

    def __init__(
        self,
        obs_dim: int,
        hidden: Sequence[int] = (64, 64),
        activation: str = "tanh",
        obs_norm: ObsNormalizer | None = None,
    ) -> None:
        super().__init__()
        self.obs_norm = obs_norm if obs_norm is not None else ObsNormalizer(obs_dim, enabled=False)
        self.net = mlp(obs_dim, 1, hidden, activation, out_gain=1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(self.obs_norm(obs)).squeeze(-1)
