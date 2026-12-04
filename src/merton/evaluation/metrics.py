"""Policy-quality metrics.

The primary metric is the *certainty-equivalent welfare loss*: how much sure,
riskless return per year an investor would give up by following the learned
policy instead of the optimal one,

    loss = (log CE_optimal - log CE_policy) / T,   reported in basis points/year.

It is estimated by Monte Carlo with two variance-reduction techniques:

* common random numbers: both policies face exactly the same market shocks, so
  most simulation noise cancels in the difference;
* antithetic variates: every shock path z is paired with -z.

The standard error of the estimate is obtained with the delta method.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from merton.markets.base import PolicyFn, VectorEnv, rollout


@dataclass(frozen=True)
class WelfareResult:
    loss_bps: float  # annualized CE loss, basis points per year
    stderr_bps: float  # Monte Carlo standard error of loss_bps
    log_ce_policy: float
    log_ce_optimal: float


@torch.no_grad()
def welfare_loss(
    env: VectorEnv, policy_fn: PolicyFn, optimal_fn: PolicyFn, *, antithetic: bool = True
) -> WelfareResult:
    """Monte Carlo CE welfare loss of ``policy_fn`` relative to ``optimal_fn``.

    The number of simulated paths is ``env.batch_size``; the paper uses 2**17.
    """
    noise = env.sample_noise(antithetic=antithetic)
    u_opt = rollout(env, optimal_fn, noise).double()
    u_pol = rollout(env, policy_fn, noise).double()
    mean_opt, mean_pol = u_opt.mean().item(), u_pol.mean().item()

    log_ce_opt = env.log_ce_from_mean_utility(mean_opt)
    log_ce_pol = env.log_ce_from_mean_utility(mean_pol)
    scale = 1e4 / env.horizon

    # Delta method: loss ~ g(mean U_opt) - g(mean U_pol), with g = log CE as a function
    # of expected utility, so its per-path influence is g'(.) U_opt - g'(.) U_pol.
    influence = _ce_slope(env, mean_opt) * u_opt - _ce_slope(env, mean_pol) * u_pol
    if antithetic:  # a path and its mirror are dependent: average them first
        half = influence.shape[0] // 2
        influence = 0.5 * (influence[:half] + influence[half:])
    stderr = influence.std().item() / math.sqrt(influence.shape[0])

    return WelfareResult(
        loss_bps=scale * (log_ce_opt - log_ce_pol),
        stderr_bps=scale * stderr,
        log_ce_policy=log_ce_pol,
        log_ce_optimal=log_ce_opt,
    )


def _ce_slope(env: VectorEnv, mean_utility: float, rel_step: float = 1e-6) -> float:
    """Derivative of the log certainty equivalent with respect to expected utility."""
    h = rel_step * max(abs(mean_utility), 1e-12)
    up = env.log_ce_from_mean_utility(mean_utility + h)
    down = env.log_ce_from_mean_utility(mean_utility - h)
    return (up - down) / (2 * h)


@torch.no_grad()
def visited_states(env: VectorEnv, policy_fn: PolicyFn) -> torch.Tensor:
    """All observations at which ``policy_fn`` acts in one batch of episodes, (T * B, obs_dim)."""
    obs = env.reset()
    states = []
    for _ in range(env.n_steps):
        states.append(obs)
        obs, _, _ = env.step(policy_fn(obs))
    return torch.cat(states)


@torch.no_grad()
def policy_rmse(policy_fn: PolicyFn, optimal_fn: PolicyFn, obs: torch.Tensor) -> float:
    """Root-mean-square distance between two policies' actions over a set of states."""
    diff = policy_fn(obs) - optimal_fn(obs)
    return float(diff.pow(2).sum(-1).mean().sqrt())


def tau_wealth_grid(
    taus, log_wealths, dtype: torch.dtype = torch.float32, *, extra=()
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Observations (tau, log W, *extra) on a Cartesian grid, plus the grid shape.

    ``extra`` fixes the remaining observation coordinates (e.g. the Sharpe ratio).
    """
    taus = torch.as_tensor(np.asarray(taus), dtype=dtype)
    log_wealths = torch.as_tensor(np.asarray(log_wealths), dtype=dtype)
    tt, ww = torch.meshgrid(taus, log_wealths, indexing="ij")
    columns = [tt.reshape(-1), ww.reshape(-1)]
    columns += [torch.full_like(columns[0], float(value)) for value in extra]
    obs = torch.stack(columns, dim=-1)
    return obs, (len(taus), len(log_wealths))


@torch.no_grad()
def wealth_sensitivity(policy_fn: PolicyFn, taus, log_wealths, extra=()) -> float:
    """Average standard deviation of the action across wealth levels, at fixed time.

    With CRRA utility the optimal policy does not depend on wealth (homogeneity),
    so a well-trained agent should score close to zero. ``extra`` fixes the other
    state variables, as in :func:`tau_wealth_grid`.
    """
    obs, (n_tau, n_w) = tau_wealth_grid(taus, log_wealths, extra=extra)
    actions = policy_fn(obs).reshape(n_tau, n_w, -1)
    return float(actions.std(dim=1).mean())
