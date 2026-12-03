"""Model-based reference: direct policy optimization through the simulator.

This is *not* reinforcement learning. Because the environment is a differentiable
PyTorch program, expected utility can be maximized by backpropagating through
whole simulated episodes ("pathwise" or reparameterization gradients), as in
Han & E (2016) and Deep Hedging (Buehler et al., 2019):

    grad J = E[ grad_theta U(W_T(theta, z)) ],   z ~ market shocks.

It requires knowing the market model, which the RL agents never see. With the
same network and sample budget, it separates the error due to function
approximation and optimization (shared by both) from the extra error due to
model-free gradient estimation (specific to RL).
"""

from __future__ import annotations

import torch

from merton.agents.base import Agent
from merton.markets.base import rollout


class Pathwise(Agent):
    stochastic = False  # the policy's mean is trained directly; no actions are sampled

    def __init__(self, cfg, env, seed: int) -> None:
        super().__init__(cfg, env, seed)
        # The policy is deterministic here: only the mean network is trained.
        self.optimizer = torch.optim.Adam(self.policy.mean_net.parameters(), lr=cfg.lr, eps=1e-5)

    def train_iteration(self) -> dict[str, float]:
        seen: list[torch.Tensor] = []

        def policy_fn(obs: torch.Tensor) -> torch.Tensor:
            seen.append(obs.detach())
            return self.policy(obs)

        utilities = rollout(self.env, policy_fn)  # gradients flow through the simulator
        loss = -utilities.mean()
        grad_norm = self.optimizer_step(loss)
        self.policy.obs_norm.update(torch.stack(seen))
        return {"policy_loss": float(loss.detach()), "grad_norm": grad_norm}
