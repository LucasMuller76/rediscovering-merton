"""Exact optimal consumption and investment: Merton (1971) with CRRA utility.

The investor maximizes, with a bequest weight eps > 0,

    E[ int_0^T e^{-rho t} U(C_t) dt + eps e^{-rho T} U(W_T) ].

Continuous time (Merton, 1971). The investor always holds the Merton portfolio
pi* = cov^{-1} e / gamma (e = mu - r) and consumes the fraction c*(t) = 1 / h(T - t)
of wealth per year, where

    h(tau) = (1 - e^{-a tau}) / a + eps^{1/gamma} e^{-a tau},
    a      = (rho - (1 - gamma) (r + theta^2 / (2 gamma))) / gamma,   theta^2 = e' cov^{-1} e.

Discrete time (the environment). At each date t_k = k dt the investor first
consumes C_k = c_k W_k dt, with utility e^{-rho t_k} U(c_k W_k) dt, then invests
the rest with weights pi_k over [t_k, t_k + dt]. By CRRA homogeneity the value
function is V_k(W) = e^{-rho t_k} h_k^gamma U(W), and the Bellman equation reduces
to a scalar backward recursion with an exact solution:

    pi_k = pi*,   c_k = 1 / h_k,   h_N = eps^{1/gamma},   h_k = dt + e^{-a dt} h_{k+1}.

The recursion is a first-order discretization of h' = 1 - a h, so the discrete
optimum converges to the continuous one as dt -> 0, with an O(dt) error. With log
utility (gamma = 1), a = rho and V_k(W) = e^{-rho t_k} h_k log W + K_k.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch

from merton.benchmarks.closed_form import merton_fraction
from merton.markets.base import PolicyFn

if TYPE_CHECKING:
    from merton.markets.consumption import ConsumptionProblem


def squared_sharpe_ratio(problem: ConsumptionProblem) -> float:
    """theta^2 = e' cov^{-1} e, the squared maximal Sharpe ratio of the market."""
    excess = problem.market.excess_return
    return float(excess @ np.linalg.solve(problem.market.cov, excess))


def decay_rate(problem: ConsumptionProblem) -> float:
    """The constant a in h' = 1 - a h (per year)."""
    g = problem.gamma
    growth = problem.market.r + squared_sharpe_ratio(problem) / (2.0 * g)
    return (problem.rho - (1.0 - g) * growth) / g


def continuous_h(problem: ConsumptionProblem, tau) -> np.ndarray:
    """h(tau) of the continuous-time solution; tau is the remaining time in years."""
    tau = np.asarray(tau, dtype=np.float64)
    a = decay_rate(problem)
    annuity = -np.expm1(-a * tau) / a if abs(a) > 1e-12 else tau
    return annuity + problem.bequest ** (1.0 / problem.gamma) * np.exp(-a * tau)


def continuous_consumption_rate(problem: ConsumptionProblem, t) -> np.ndarray:
    """Merton's (1971) optimal consumption rate c*(t) = 1 / h(T - t), per year."""
    return 1.0 / continuous_h(problem, problem.horizon - np.asarray(t, dtype=np.float64))


def discrete_h(problem: ConsumptionProblem) -> np.ndarray:
    """h_0, ..., h_N of the exact discrete-time solution."""
    dt, n = problem.dt, problem.n_steps
    shrink = math.exp(-decay_rate(problem) * dt)
    h = np.empty(n + 1)
    h[n] = problem.bequest ** (1.0 / problem.gamma)
    for k in reversed(range(n)):
        h[k] = dt + shrink * h[k + 1]
    return h


def optimal_consumption_rates(problem: ConsumptionProblem) -> np.ndarray:
    """Optimal consumption rate c_k (fraction of wealth per year) at each decision date."""
    return 1.0 / discrete_h(problem)[:-1]


def optimal_actions(problem: ConsumptionProblem) -> np.ndarray:
    """Optimal environment actions (pi*, u_k) at each decision date, shape (N, n_assets + 1)."""
    pi = merton_fraction(problem.market, problem.gamma)
    u = problem.consumption_action(optimal_consumption_rates(problem))
    return np.column_stack([np.tile(pi, (problem.n_steps, 1)), u])


def optimal_policy_fn(problem: ConsumptionProblem) -> PolicyFn:
    """The optimal strategy as a policy callable: the action depends on the date only."""
    table = torch.as_tensor(optimal_actions(problem))
    n = problem.n_steps

    def policy(obs: torch.Tensor) -> torch.Tensor:
        step = torch.round((1.0 - obs[:, 0].double()) * n).long().clamp(0, n - 1)
        return table.to(dtype=obs.dtype, device=obs.device)[step.to(obs.device)]

    return policy


def _log_value_constant(problem: ConsumptionProblem) -> float:
    """K_0 of the log-utility value function V_0(W) = h_0 log W + K_0."""
    h = discrete_h(problem)
    dt, rho = problem.dt, problem.rho
    log_growth = problem.market.r + 0.5 * squared_sharpe_ratio(problem)  # E log R / dt at pi*
    constant = 0.0
    for k in reversed(range(problem.n_steps)):
        rate = 1.0 / h[k]
        next_weight = math.exp(-rho * (k + 1) * dt) * h[k + 1]  # H_{k+1}
        constant += math.exp(-rho * k * dt) * dt * math.log(rate)
        constant += next_weight * (math.log1p(-rate * dt) + log_growth * dt)
    return constant


def optimal_value(problem: ConsumptionProblem, w0: float | None = None) -> float:
    """Expected total utility of the optimal strategy from initial wealth ``w0``."""
    w0 = problem.w0 if w0 is None else w0
    h0, g = discrete_h(problem)[0], problem.gamma
    if g == 1.0:
        return h0 * math.log(w0) + _log_value_constant(problem)
    return h0**g * w0 ** (1.0 - g) / (1.0 - g)


def log_wealth_equivalent(problem: ConsumptionProblem, expected_utility: float) -> float:
    """log of the initial wealth from which the *optimal* strategy earns ``expected_utility``.

    The gap log w0 - log_wealth_equivalent(J) is the wealth-equivalent loss of a
    strategy with expected utility J: the fraction of initial wealth (in log terms)
    an investor would give up to switch from it to the optimal strategy.
    """
    h0, g = discrete_h(problem)[0], problem.gamma
    if g == 1.0:
        return (float(expected_utility) - _log_value_constant(problem)) / h0
    scaled = (1.0 - g) * float(expected_utility)
    if scaled <= 0.0:
        raise ValueError(f"utility {expected_utility} is outside the range of U for gamma={g}")
    return (math.log(scaled) - g * math.log(h0)) / (1.0 - g)
