"""Synchronous advantage actor-critic (A2C; Mnih et al., 2016) with GAE.

One gradient step per batch of episodes, on the loss

    L = -mean(A_t log pi(a_t | s_t)) + c_v * mean((V(s_t) - target_t)^2) / 2 - c_e * entropy,

where A_t are generalized advantage estimates (Schulman et al., 2016).
"""

from __future__ import annotations

from merton.agents.base import ActorCritic
from merton.agents.common import collect_rollout, explained_variance, standardize


class A2C(ActorCritic):
    def __init__(self, cfg, env, seed: int) -> None:
        super().__init__(cfg, env, seed)
        self.optimizer = self.make_optimizer()

    def train_iteration(self) -> dict[str, float]:
        rollout = collect_rollout(self.env, self.policy, self.generator)
        advantages, targets = self.advantages(rollout)
        if self.cfg.normalize_advantages:
            advantages = standardize(advantages)

        log_probs = self.policy.log_prob(rollout.obs, rollout.actions)
        policy_loss = -(advantages * log_probs).mean()
        predicted = self.value(rollout.obs)
        value_loss = 0.5 * (predicted - targets).pow(2).mean()
        entropy = self.policy.entropy()
        loss = policy_loss + self.cfg.vf_coef * value_loss - self.cfg.ent_coef * entropy

        grad_norm = self.optimizer_step(loss)
        self.policy.obs_norm.update(rollout.obs)
        return {
            "policy_loss": float(policy_loss.detach()),
            "value_loss": float(value_loss.detach()),
            "explained_variance": explained_variance(predicted.detach(), targets),
            "std": float(self.policy.std().mean().detach()),
            "grad_norm": grad_norm,
        }
