"""Exact value of exploring (Gaussian) policies in the consumption task.

Policy gradient trains the stochastic policy it explores with, so it converges
(at best) to the *best response to its own exploration noise*: the mean actions
that maximize the expected utility of the noisy policy, not of its mean. This
module computes both exactly for the policies of the consumption task
(:mod:`merton.markets.consumption`), when they depend on the date only, as the
optimal policy does:

    pi_k ~ N(p_k, s_pi^2),   u_k ~ N(m_k, s_u^2) clipped to the environment's bounds,

with the consumption rate c_k = exp(u_k) / T, and noise independent across dates.

With gamma != 1, CRRA homogeneity gives V_k(W) = A_k W^(1 - gamma) / (1 - gamma) and

    A_N = eps e^{-rho T},
    A_k = e^{-rho t_k} dt E[c_k^(1 - gamma)]
          + A_{k+1} E[(1 - c_k dt)^(1 - gamma)] E[R_k^(1 - gamma)].

The portfolio return R_k = exp((r + pi e - pi^2 sigma^2 / 2) dt + pi sigma sqrt(dt) z)
gives E[R^(1 - gamma) | pi] = exp((1 - gamma) r dt + a pi + b pi^2), with
a = (1 - gamma) e dt and b = -(1 - gamma) gamma sigma^2 dt / 2. For pi ~ N(p, s^2),

    E[exp(a pi + b pi^2)] = kappa^{-1/2} exp(((a s^2 + p)^2 / kappa - p^2) / (2 s^2)),
    kappa = 1 - 2 b s^2,

which is extremal at p = -a / (2b) = pi* whatever s: the best response holds the
Merton portfolio. The consumption expectations are integrals over the (clipped)
normal, computed on a fine grid. Each A_k depends on (m_k, p_k) given A_{k+1}
only, so the best response follows by backward induction, one scalar problem per
date. With log utility the value is additive, V = sum of discounted E[log c_k W_k]
plus the bequest, and the best response is again one scalar problem per date.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import minimize_scalar

from merton.benchmarks.closed_form import merton_fraction
from merton.benchmarks.consumption import log_wealth_equivalent, optimal_actions

if TYPE_CHECKING:
    from merton.markets.consumption import ConsumptionProblem

_GRID = np.linspace(-12.0, 12.0, 6001)  # standard-normal grid for the consumption noise
_WEIGHTS = np.exp(-0.5 * _GRID**2) / np.exp(-0.5 * _GRID**2).sum()
_SEARCH = (-12.0, 6.0)  # range searched for a best-response consumption action


def _single_asset(problem: ConsumptionProblem) -> tuple[float, float]:
    market = problem.market
    if market.n_assets != 1:
        raise ValueError("exploring-policy values are implemented for a single risky asset")
    return float(market.excess_return[0]), float(market.cov[0, 0])


def _consumption_rates(problem, mean: float, std: float, bounds) -> np.ndarray:
    """Consumption rates on the normal grid for u ~ N(mean, std^2), clipped to ``bounds``."""
    u = mean + std * _GRID
    if bounds is not None:
        u = np.clip(u, *bounds)
    return problem.consumption_rate(u)


def _portfolio_moment(problem, p: float, s: float) -> float:
    """E[R^(1 - gamma)] over one period for pi ~ N(p, s^2)."""
    g, dt = problem.gamma, problem.dt
    excess, variance = _single_asset(problem)
    a, b = (1.0 - g) * excess * dt, -(1.0 - g) * g * variance * dt / 2.0
    log_moment = (1.0 - g) * problem.market.r * dt
    if s == 0.0:
        return math.exp(log_moment + a * p + b * p * p)
    kappa = 1.0 - 2.0 * b * s * s
    if kappa <= 0.0:
        return math.inf  # the portfolio noise is so large that E[R^(1 - gamma)] diverges
    spread = ((a * s * s + p) ** 2 / kappa - p * p) / (2.0 * s * s)
    return math.exp(log_moment + spread) / math.sqrt(kappa)


def _step_coefficient(problem, k: int, m: float, s_u: float, bounds, next_a: float, moment: float):
    """A_k as a function of the consumption mean m_k (gamma != 1)."""
    g, dt = problem.gamma, problem.dt
    c = _consumption_rates(problem, m, s_u, bounds)
    consume = math.exp(-problem.rho * k * dt) * dt * float(_WEIGHTS @ c ** (1.0 - g))
    return consume + next_a * float(_WEIGHTS @ (1.0 - c * dt) ** (1.0 - g)) * moment


def _log_weights(problem) -> np.ndarray:
    """H_k: total discounted weight on log W_k of the utility from date k on (gamma = 1)."""
    dt, n = problem.dt, problem.n_steps
    h = np.empty(n + 1)
    h[n] = problem.bequest * math.exp(-problem.rho * problem.horizon)
    for k in reversed(range(n)):
        h[k] = math.exp(-problem.rho * k * dt) * dt + h[k + 1]
    return h


def _log_step(problem, k: int, m: float, s_u: float, bounds, next_h: float) -> float:
    """The part of the log-utility value that depends on the consumption mean m_k."""
    dt = problem.dt
    c = _consumption_rates(problem, m, s_u, bounds)
    consume = math.exp(-problem.rho * k * dt) * dt * float(_WEIGHTS @ np.log(c))
    return consume + next_h * float(_WEIGHTS @ np.log1p(-c * dt))


def _log_growth(problem, p: float, s: float) -> float:
    """E[log R] over one period for pi ~ N(p, s^2)."""
    excess, variance = _single_asset(problem)
    return (problem.market.r + p * excess - 0.5 * (p * p + s * s) * variance) * problem.dt


def gaussian_policy_value(
    problem: ConsumptionProblem,
    consumption_actions,
    risky_weights,
    consumption_std: float = 0.0,
    risky_std: float = 0.0,
    bounds: tuple[float, float] | None = None,
) -> float:
    """Expected utility, from wealth ``problem.w0``, of a date-only Gaussian policy.

    ``consumption_actions`` (m_k) and ``risky_weights`` (p_k) are the mean actions at
    each decision date; the standard deviations are those of the exploration noise
    (0 for the deterministic policy). ``bounds`` clips the consumption action as the
    environment does (``ConsumptionEnv.consumption_bounds``).
    """
    m = np.broadcast_to(np.asarray(consumption_actions, dtype=np.float64), (problem.n_steps,))
    p = np.broadcast_to(np.asarray(risky_weights, dtype=np.float64), (problem.n_steps,))
    g = problem.gamma
    if g == 1.0:
        weights = _log_weights(problem)
        value = weights[0] * math.log(problem.w0)
        for k in range(problem.n_steps):
            value += _log_step(problem, k, m[k], consumption_std, bounds, weights[k + 1])
            value += weights[k + 1] * _log_growth(problem, p[k], risky_std)
        return value
    a = problem.bequest * math.exp(-problem.rho * problem.horizon)
    for k in reversed(range(problem.n_steps)):
        moment = _portfolio_moment(problem, p[k], risky_std)
        a = _step_coefficient(problem, k, m[k], consumption_std, bounds, a, moment)
    return a * problem.w0 ** (1.0 - g) / (1.0 - g)


def noise_best_response(
    problem: ConsumptionProblem,
    consumption_std: float,
    risky_std: float = 0.0,
    bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    """Mean actions (pi_k, u_k) that maximize the expected utility of the noisy policy.

    Returns an array of shape (N, 2) like :func:`~merton.benchmarks.consumption.optimal_actions`.
    The risky weight is the Merton fraction pi* at every date, whatever the noise.
    """
    pi_star = float(merton_fraction(problem.market, problem.gamma)[0])
    _single_asset(problem)
    g, n = problem.gamma, problem.n_steps
    m = np.empty(n)
    if g == 1.0:
        weights = _log_weights(problem)
        for k in range(n):

            def objective(x, k=k):
                return -_log_step(problem, k, x, consumption_std, bounds, weights[k + 1])

            m[k] = _minimize(objective)
    else:
        # Minimize A_k for gamma > 1 (V = A W^(1-g) / (1-g) with 1 - g < 0), maximize it below.
        sign = 1.0 if g > 1.0 else -1.0
        moment = _portfolio_moment(problem, pi_star, risky_std)
        a = problem.bequest * math.exp(-problem.rho * problem.horizon)
        for k in reversed(range(n)):

            def objective(x, k=k, a=a):
                return sign * _step_coefficient(problem, k, x, consumption_std, bounds, a, moment)

            m[k] = _minimize(objective)
            a = _step_coefficient(problem, k, m[k], consumption_std, bounds, a, moment)
    return np.column_stack([np.full(n, pi_star), m])


def _minimize(objective) -> float:
    result = minimize_scalar(objective, bounds=_SEARCH, method="bounded", options={"xatol": 1e-9})
    return float(result.x)


def welfare_loss_bps(problem: ConsumptionProblem, expected_utility: float) -> float:
    """Wealth-equivalent loss (bps of wealth per year) of a strategy with this expected utility.

    The same measure as the Monte Carlo evaluation of the consumption task.
    """
    lost = math.log(problem.w0) - log_wealth_equivalent(problem, expected_utility)
    return 1e4 * lost / problem.horizon


def optimal_policy_value(problem: ConsumptionProblem, bounds=None) -> float:
    """Expected utility of the optimal (deterministic) policy, through the same recursion."""
    actions = optimal_actions(problem)
    return gaussian_policy_value(problem, actions[:, 1], actions[:, 0], bounds=bounds)
