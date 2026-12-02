"""Closed-form solution of the Merton (1969) problem with CRRA utility.

For a constant weight vector pi held with continuous rebalancing, terminal log
wealth is Gaussian:

    log W_T ~ N(log w0 + (r + pi'e - pi' cov pi / 2) T,  pi' cov pi T),   e = mu - r.

Hence, in closed form,

    E[U(W_T)]   = exp((1-g) m + (1-g)^2 v / 2) / (1-g)       (m for g = 1)
    log CE(pi)  = m + (1-g) v / 2 = log w0 + (r + pi'e - g pi' cov pi / 2) T,

which is maximized by the Merton portfolio pi* = cov^{-1} e / g, giving

    log CE*     = log w0 + (r + e' cov^{-1} e / (2 g)) T.

Merton (1969) shows that pi* is optimal among *all* (state- and time-dependent)
strategies, not only constant ones.
"""

from __future__ import annotations

import math

import numpy as np

from merton.markets.base import PolicyFn, constant_policy
from merton.markets.merton import MertonMarket, MertonProblem
from merton.utility import check_gamma


def merton_fraction(market: MertonMarket, gamma: float) -> np.ndarray:
    """Optimal risky weights pi* = cov^{-1} (mu - r) / gamma."""
    check_gamma(gamma)
    return np.linalg.solve(market.cov, market.excess_return) / gamma


def optimal_policy(problem: MertonProblem) -> np.ndarray:
    return merton_fraction(problem.market, problem.gamma)


def optimal_policy_fn(problem: MertonProblem) -> PolicyFn:
    """The Merton strategy as a policy callable usable in any rollout."""
    return constant_policy(optimal_policy(problem))


def log_wealth_moments(problem: MertonProblem, pi) -> tuple[float, float]:
    """Mean and variance of log W_T under the constant strategy ``pi``."""
    market = problem.market
    pi = _weights(pi, market.n_assets)
    variance_rate = float(pi @ market.cov @ pi)
    drift = market.r + float(pi @ market.excess_return) - 0.5 * variance_rate
    return math.log(problem.w0) + drift * problem.horizon, variance_rate * problem.horizon


def expected_utility(problem: MertonProblem, pi) -> float:
    """E[U(W_T)] under the constant strategy ``pi``."""
    mean, var = log_wealth_moments(problem, pi)
    if problem.gamma == 1.0:
        return mean
    a = 1.0 - problem.gamma
    return math.exp(a * mean + 0.5 * a**2 * var) / a


def log_certainty_equivalent(problem: MertonProblem, pi) -> float:
    """log CE of terminal wealth under the constant strategy ``pi``."""
    mean, var = log_wealth_moments(problem, pi)
    return mean + 0.5 * (1.0 - problem.gamma) * var


def optimal_log_certainty_equivalent(problem: MertonProblem) -> float:
    market = problem.market
    excess = market.excess_return
    squared_sharpe = float(excess @ np.linalg.solve(market.cov, excess))
    rate = market.r + squared_sharpe / (2.0 * problem.gamma)
    return math.log(problem.w0) + rate * problem.horizon


def welfare_loss_bps(problem: MertonProblem, pi) -> float:
    """Annualized certainty-equivalent loss of ``pi`` versus pi*, in basis points per year.

    Equals 1e4 * (gamma / 2) (pi - pi*)' cov (pi - pi*).
    """
    gap = optimal_log_certainty_equivalent(problem) - log_certainty_equivalent(problem, pi)
    return 1e4 * gap / problem.horizon


def _weights(pi, n_assets: int) -> np.ndarray:
    pi = np.atleast_1d(np.asarray(pi, dtype=np.float64))
    if pi.shape != (n_assets,):
        raise ValueError(f"expected {n_assets} weights, got shape {pi.shape}")
    return pi
