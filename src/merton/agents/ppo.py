"""Proximal policy optimization with a clipped surrogate (Schulman et al., 2017).

Each batch of episodes is reused for ``n_epochs`` passes of minibatch updates on

    L = -mean(min(rho A, clip(rho, 1 - eps, 1 + eps) A)) + c_v * value loss - c_e * entropy,

with rho = pi_new(a|s) / pi_old(a|s) and GAE advantages normalized per minibatch.
"""

from __future__ import annotations

import torch

from merton.agents.base import ActorCritic
from merton.agents.common import collect_rollout, explained_variance, standardize


class PPO(ActorCritic):
    def __init__(self, cfg, env, seed: int) -> None:
        super().__init__(cfg, env, seed)
        self.optimizer = self.make_optimizer()

    def train_iteration(self) -> dict[str, float]:
        rollout = collect_rollout(self.env, self.policy, self.generator)
        advantages, targets = self.advantages(rollout)

        obs = rollout.flat(rollout.obs)
        actions = rollout.flat(rollout.actions)
        old_log_probs = rollout.flat(rollout.log_probs)
        advantages, targets = advantages.reshape(-1), targets.reshape(-1)

        n = obs.shape[0]
        minibatch = max(1, n // self.cfg.n_minibatches)
        clip = self.cfg.clip_coef
        kls, clip_fracs, grad_norms = [], [], []
        for _ in range(self.cfg.n_epochs):
            order = torch.randperm(n, generator=self.generator)
            for start in range(0, n - minibatch + 1, minibatch):
                idx = order[start : start + minibatch]
                log_probs = self.policy.log_prob(obs[idx], actions[idx])
                log_ratio = log_probs - old_log_probs[idx]
                ratio = log_ratio.exp()

                adv = advantages[idx]
                if self.cfg.normalize_advantages:
                    adv = standardize(adv)
                policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
                value_loss = 0.5 * (self.value(obs[idx]) - targets[idx]).pow(2).mean()
                entropy = self.policy.entropy()
                loss = policy_loss + self.cfg.vf_coef * value_loss - self.cfg.ent_coef * entropy
                grad_norms.append(self.optimizer_step(loss))

                with torch.no_grad():  # diagnostics (Schulman's low-variance KL estimator)
                    kls.append(float(((ratio - 1) - log_ratio).mean()))
                    clip_fracs.append(float(((ratio - 1).abs() > clip).float().mean()))

        with torch.no_grad():
            ev = explained_variance(self.value(obs), targets)
        self.policy.obs_norm.update(rollout.obs)
        return {
            "policy_loss": float(policy_loss.detach()),
            "value_loss": float(value_loss.detach()),
            "explained_variance": ev,
            "approx_kl": sum(kls) / len(kls),
            "clip_fraction": sum(clip_fracs) / len(clip_fracs),
            "std": float(self.policy.std().mean().detach()),
            "grad_norm": sum(grad_norms) / len(grad_norms),
        }
