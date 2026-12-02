"""REINFORCE (Williams, 1992) with a baseline.

    grad J = E[ sum_t grad log pi(a_t | s_t) * (G_t - b(s_t)) ]

G_t is the (undiscounted) return-to-go. Baselines:

* ``none``: b = 0 (the textbook estimator, very high variance);
* ``batch_mean``: b_t = average return-to-go across the batch at step t;
* ``value``: b(s_t) = a learned state-value function V(s_t).
"""

from __future__ import annotations

import torch

from merton.agents.base import ActorCritic
from merton.agents.common import collect_rollout, explained_variance, returns_to_go, standardize

BASELINES = ("none", "batch_mean", "value")


class Reinforce(ActorCritic):
    def __init__(self, cfg, env, seed: int) -> None:
        if cfg.baseline not in BASELINES:
            raise ValueError(f"unknown baseline {cfg.baseline!r}; choose from {BASELINES}")
        super().__init__(cfg, env, seed)
        self.optimizer = self.make_optimizer()

    def modules(self):
        modules = super().modules()
        if self.cfg.baseline != "value":
            del modules["value"]
        return modules

    def train_iteration(self) -> dict[str, float]:
        rollout = collect_rollout(self.env, self.policy, self.generator)
        loss, stats = self.loss(rollout)
        stats["grad_norm"] = self.optimizer_step(loss)
        self.policy.obs_norm.update(rollout.obs)
        return stats

    def loss(self, rollout) -> tuple[torch.Tensor, dict[str, float]]:
        returns = returns_to_go(rollout.rewards)
        stats: dict[str, float] = {}
        value_loss = torch.zeros(())

        if self.cfg.baseline == "value":
            self.value_norm.update(returns)
            targets = self.value_norm.normalize(returns)
            predicted = self.value(rollout.obs)
            value_loss = 0.5 * (predicted - targets).pow(2).mean()
            baseline = self.value_norm.denormalize(predicted.detach())
            stats["explained_variance"] = explained_variance(predicted.detach(), targets)
        elif self.cfg.baseline == "batch_mean":
            baseline = returns.mean(dim=1, keepdim=True)
        else:
            baseline = torch.zeros_like(returns)

        advantages = returns - baseline
        if self.cfg.normalize_advantages:
            advantages = standardize(advantages)

        log_probs = self.policy.log_prob(rollout.obs, rollout.actions)
        policy_loss = -(advantages * log_probs).mean()
        loss = policy_loss + self.cfg.vf_coef * value_loss
        stats.update(
            policy_loss=float(policy_loss.detach()),
            value_loss=float(value_loss.detach()),
            std=float(self.policy.std().mean().detach()),
        )
        return loss, stats
