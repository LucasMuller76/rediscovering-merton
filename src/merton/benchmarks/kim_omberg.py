"""Exact optimal portfolios with predictable returns: Kim and Omberg (1996).

Continuous time. With terminal CRRA utility the value function is

    J(W, X, tau) = W^{1-gamma} / (1 - gamma) exp(a(tau) + b(tau) X + c(tau) X^2 / 2),

tau the remaining time, and the optimal risky weight splits into a myopic and an
intertemporal hedging demand (Merton, 1973):

    pi*(tau, X) = X / (gamma sigma)  +  rho sigma_X / (gamma sigma) (b(tau) + c(tau) X).

With delta = (1 - gamma) / gamma, the coefficients solve the Riccati system

    c' = delta (1 + rho sigma_X c)^2 - 2 lambda c + sigma_X^2 c^2,
    b' = delta rho sigma_X (1 + rho sigma_X c) b + lambda X_bar c - lambda b + sigma_X^2 b c,
    a' = (1 - gamma) r + delta rho^2 sigma_X^2 b^2 / 2 + lambda X_bar b + sigma_X^2 (b^2 + c) / 2,

from a = b = c = 0 at tau = 0 (Kim and Omberg, 1996; Wachter, 2002, uses the same
system). With log utility b = c = 0 and the investor is myopic.

Discrete time (the environment). The investor holds pi over each period of length h.
Given X_t = x, the period's log return is Gaussian and affine in x and pi, and so is
the next state X', so the value function keeps the exponential-quadratic form:
V_k(W, x) = W^{1-gamma} / (1 - gamma) f_k(x), f_k(x) = exp(A_k + B_k x + C_k x^2 / 2).
The Bellman equation reduces to a Gaussian integral that is a quadratic form in
z = (1, x, pi), so the optimal policy is affine in x at every date and the
coefficients follow an exact backward recursion (:func:`discrete_solution`). It
converges to the continuous solution as h -> 0, which the tests check.

The *myopic* policy of the discrete problem is the one-period optimum (the policy of
the last decision date), and hedging demand is the difference between the optimal and
the myopic policy. Even with rho = 0 the discrete optimum has a small hedging term,
of order h: within a period, the shock to the integral of X moves both the period's
return and the next state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.integrate import solve_ivp

from merton.markets.base import PolicyFn

if TYPE_CHECKING:
    from merton.markets.kim_omberg import KimOmbergProblem


# ---------------------------------------------------------------------------
# continuous time
# ---------------------------------------------------------------------------


def riccati_coefficients(problem: KimOmbergProblem, taus) -> tuple[np.ndarray, ...]:
    """(a, b, c) of the continuous-time value function at remaining times ``taus`` (years)."""
    taus = np.atleast_1d(np.asarray(taus, dtype=np.float64))
    if np.any(taus < 0) or np.any(taus > problem.horizon + 1e-12):
        raise ValueError("remaining times must lie in [0, horizon]")
    g = problem.gamma
    if g == 1.0:
        return np.zeros_like(taus), np.zeros_like(taus), np.zeros_like(taus)
    m = problem.market
    lam, vol, rho, x_bar = m.mean_reversion, m.sharpe_vol, m.correlation, m.sharpe_mean
    delta = (1.0 - g) / g

    def rhs(_, y):
        _, b, c = y
        tilt = 1.0 + rho * vol * c
        dc = delta * tilt**2 - 2.0 * lam * c + vol**2 * c**2
        db = delta * rho * vol * tilt * b + lam * x_bar * c - lam * b + vol**2 * b * c
        da = (1.0 - g) * m.r + 0.5 * delta * (rho * vol * b) ** 2 + lam * x_bar * b
        da += 0.5 * vol**2 * (b**2 + c)
        return [da, db, dc]

    if taus.max() == 0.0:
        return np.zeros_like(taus), np.zeros_like(taus), np.zeros_like(taus)
    sol = solve_ivp(
        rhs,
        (0.0, float(taus.max())),
        [0.0, 0.0, 0.0],
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(f"Riccati integration failed: {sol.message}")
    a, b, c = sol.sol(taus)
    return a, b, c


def continuous_myopic_demand(problem: KimOmbergProblem, x) -> np.ndarray:
    """X / (gamma sigma): the optimal weight of an investor with a one-instant horizon."""
    return np.asarray(x, dtype=np.float64) / (problem.gamma * problem.market.sigma)


def continuous_hedging_demand(problem: KimOmbergProblem, tau, x) -> np.ndarray:
    """rho sigma_X / (gamma sigma) (b(tau) + c(tau) X), broadcast over ``tau`` and ``x``."""
    tau, x = np.broadcast_arrays(np.asarray(tau, np.float64), np.asarray(x, np.float64))
    _, b, c = riccati_coefficients(problem, tau.ravel())
    m = problem.market
    scale = m.correlation * m.sharpe_vol / (problem.gamma * m.sigma)
    return (scale * (b + c * x.ravel())).reshape(x.shape)


def continuous_policy(problem: KimOmbergProblem, tau, x) -> np.ndarray:
    """Kim and Omberg's (1996) optimal weight at remaining time ``tau`` and Sharpe ratio ``x``."""
    return continuous_myopic_demand(problem, x) + continuous_hedging_demand(problem, tau, x)


# ---------------------------------------------------------------------------
# discrete time (the environment)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiscreteSolution:
    """Exact solution of the discrete-time problem.

    log f_k(x) = A[k] + B[k] x + C[k] x^2 / 2 for k = 0..N (zero at k = N), and the
    optimal weight at date k is intercept[k] + slope[k] x for k = 0..N-1.
    With log utility the value is V_k = log W + A[k] + B[k] x + C[k] x^2 / 2 instead.
    """

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    intercept: np.ndarray
    slope: np.ndarray

    def policy(self, k: int, x) -> np.ndarray:
        return self.intercept[k] + self.slope[k] * np.asarray(x, dtype=np.float64)


@dataclass(frozen=True)
class PeriodModel:
    """The affine one-period dynamics: m_I(x) = i0 + i1 x, m_X(x) = x0 + x1 x."""

    i0: float
    i1: float
    x0: float
    x1: float
    var_eta: float  # wealth shock eta = (I innovation) + (Z_S increment)
    cov_eta_xi: float  # with the innovation xi of the next Sharpe ratio
    var_xi: float


def period_model(problem: KimOmbergProblem) -> PeriodModel:
    from merton.markets.kim_omberg import transition_moments

    m, h = problem.market, problem.dt
    tm = transition_moments(m, h)
    cov = tm.cov
    return PeriodModel(
        i0=m.sharpe_mean * (h - tm.weight),
        i1=tm.weight,
        x0=m.sharpe_mean * (1.0 - tm.decay),
        x1=tm.decay,
        var_eta=cov[1, 1] + 2.0 * cov[1, 2] + cov[2, 2],
        cov_eta_xi=cov[0, 1] + cov[0, 2],
        var_xi=cov[0, 0],
    )


def _bellman_form(problem: KimOmbergProblem, pm: PeriodModel, a: float, b: float, c: float):
    """Quadratic form Q in z = (1, x, pi) with log E[e^{(1-gamma) dlog W} f(X')] = z'Qz + const.

    Returns (Q, const), const = -log(1 - c var_xi) / 2.
    """
    g, m, h = problem.gamma, problem.market, problem.dt
    k = 1.0 - g
    s = m.sigma
    det = 1.0 - c * pm.var_xi
    if det <= 0:
        raise ValueError("value function is not integrable (1 - C var(xi) <= 0)")
    sigma2 = np.array([[pm.var_eta, pm.cov_eta_xi], [pm.cov_eta_xi, pm.var_xi]])
    d = np.diag([0.0, c])
    p = np.linalg.solve(np.eye(2) - sigma2 @ d, sigma2)  # (Sigma^{-1} - D)^{-1}
    p = 0.5 * (p + p.T)

    q = np.zeros((3, 3))
    q[0, 0] = k * m.r * h + a + b * pm.x0 + 0.5 * c * pm.x0**2
    q[0, 1] = q[1, 0] = 0.5 * (b * pm.x1 + c * pm.x0 * pm.x1)
    q[1, 1] = 0.5 * c * pm.x1**2
    q[0, 2] = q[2, 0] = 0.5 * k * s * pm.i0
    q[1, 2] = q[2, 1] = 0.5 * k * s * pm.i1
    q[2, 2] = -0.5 * k * s**2 * h
    gmat = np.array([[0.0, 0.0, k * s], [b + c * pm.x0, c * pm.x1, 0.0]])
    q += 0.5 * gmat.T @ p @ gmat
    return q, -0.5 * math.log(det)


def discrete_solution(problem: KimOmbergProblem) -> DiscreteSolution:
    """Backward recursion for the exact optimum of the discrete-time problem."""
    n, pm = problem.n_steps, period_model(problem)
    big_a, big_b, big_c = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1)
    intercept, slope = np.empty(n), np.empty(n)

    if problem.gamma == 1.0:
        m, h = problem.market, problem.dt
        for k in reversed(range(n)):
            a, b, c = big_a[k + 1], big_b[k + 1], big_c[k + 1]
            intercept[k], slope[k] = pm.i0 / (m.sigma * h), pm.i1 / (m.sigma * h)
            big_a[k] = m.r * h + pm.i0**2 / (2 * h) + a + b * pm.x0
            big_a[k] += 0.5 * c * (pm.x0**2 + pm.var_xi)
            big_b[k] = pm.i0 * pm.i1 / h + b * pm.x1 + c * pm.x0 * pm.x1
            big_c[k] = pm.i1**2 / h + c * pm.x1**2
        return DiscreteSolution(big_a, big_b, big_c, intercept, slope)

    for k in reversed(range(n)):
        q, const = _bellman_form(problem, pm, big_a[k + 1], big_b[k + 1], big_c[k + 1])
        curvature = q[2, 2]
        if curvature * (problem.gamma - 1.0) <= 0:  # need a minimum for gamma > 1, a max below
            raise ValueError(f"Bellman objective has no interior optimum at step {k}")
        intercept[k], slope[k] = -q[2, 0] / curvature, -q[2, 1] / curvature
        reduced = q[:2, :2] - np.outer(q[:2, 2], q[2, :2]) / curvature
        big_a[k] = reduced[0, 0] + const
        big_b[k] = 2.0 * reduced[0, 1]
        big_c[k] = 2.0 * reduced[1, 1]
    return DiscreteSolution(big_a, big_b, big_c, intercept, slope)


def myopic_coefficients(problem: KimOmbergProblem) -> tuple[float, float]:
    """(intercept, slope) of the one-period optimum pi(x) = intercept + slope x.

    It maximizes expected utility of wealth one period ahead, as if the investment
    opportunity set were to stay fixed afterwards.
    """
    pm, s, h, g = period_model(problem), problem.market.sigma, problem.dt, problem.gamma
    scale = s * (h + (g - 1.0) * pm.var_eta)
    return pm.i0 / scale, pm.i1 / scale


def unconditional_weight(problem: KimOmbergProblem) -> float:
    """Myopic weight at the long-run Sharpe ratio: the investor who ignores predictability."""
    intercept, slope = myopic_coefficients(problem)
    return intercept + slope * problem.market.sharpe_mean


def _step_index(obs: torch.Tensor, n: int) -> torch.Tensor:
    return torch.round((1.0 - obs[:, 0].double()) * n).long().clamp(0, n - 1)


def optimal_policy_fn(problem: KimOmbergProblem) -> PolicyFn:
    """The exact discrete-time optimum as a policy callable on (tau, log W, X)."""
    sol = discrete_solution(problem)
    intercept, slope = torch.as_tensor(sol.intercept), torch.as_tensor(sol.slope)
    n = problem.n_steps

    def policy(obs: torch.Tensor) -> torch.Tensor:
        k = _step_index(obs, n)
        pi = intercept[k] + slope[k] * obs[:, 2].double()
        return pi.to(dtype=obs.dtype, device=obs.device).unsqueeze(-1)

    return policy


def myopic_policy_fn(problem: KimOmbergProblem) -> PolicyFn:
    """The one-period optimum at every date: market timing without hedging demand."""
    intercept, slope = myopic_coefficients(problem)

    def policy(obs: torch.Tensor) -> torch.Tensor:
        return (intercept + slope * obs[:, 2:3].double()).to(obs.dtype)

    return policy


def unconditional_policy_fn(problem: KimOmbergProblem) -> PolicyFn:
    """Constant weight :func:`unconditional_weight`, whatever the state."""
    w = unconditional_weight(problem)

    def policy(obs: torch.Tensor) -> torch.Tensor:
        return torch.full((obs.shape[0], 1), w, dtype=obs.dtype, device=obs.device)

    return policy


def optimal_value(problem: KimOmbergProblem, w0: float | None = None) -> float:
    """Expected terminal utility of the optimal strategy.

    The initial Sharpe ratio is ``problem.x0`` if set, else drawn from its stationary
    law N(X_bar, s^2), over which the exponential-quadratic f_0 integrates in closed form.
    """
    w0 = problem.w0 if w0 is None else w0
    sol, g, m = discrete_solution(problem), problem.gamma, problem.market
    a, b, c = sol.A[0], sol.B[0], sol.C[0]
    if problem.x0 is not None:
        x0 = float(problem.x0)
        exponent = a + b * x0 + 0.5 * c * x0**2
        if g == 1.0:
            return math.log(w0) + exponent
        return w0 ** (1.0 - g) / (1.0 - g) * math.exp(exponent)

    x_bar, s2 = m.sharpe_mean, m.stationary_sd**2
    if g == 1.0:
        return math.log(w0) + a + b * x_bar + 0.5 * c * (x_bar**2 + s2)
    det = 1.0 - c * s2
    if det <= 0:
        raise ValueError("value is infinite under the stationary initial law")
    log_mean_f = a + b * x_bar + 0.5 * c * x_bar**2 + 0.5 * (b + c * x_bar) ** 2 * s2 / det
    log_mean_f -= 0.5 * math.log(det)
    return w0 ** (1.0 - g) / (1.0 - g) * math.exp(log_mean_f)
