"""Numerical dynamic programming for the predictable-returns problem.

An independent check of the exact recursion in :mod:`merton.benchmarks.kim_omberg`,
which also solves the problem under a leverage limit |pi| <= L (no closed form).

By CRRA homogeneity the value is V_k(W, x) = W^{1-gamma} / (1 - gamma) f_k(x), or
log W + g_k(x) with log utility, so the only state left is the Sharpe ratio x.
log f_k (or g_k) is stored on a grid of x and interpolated with a cubic spline:
without the leverage limit it is exactly quadratic in x, which a not-a-knot cubic
spline reproduces exactly, extrapolation included. The expectation over the next
period's Gaussian shocks (eta, xi) uses tensor Gauss-Hermite quadrature, and the
optimal weight at each grid point comes from a golden-section search on [-L, L]
(for gamma > 1 the objective is log-convex in pi, hence unimodal).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import logsumexp

from merton.benchmarks.kim_omberg import period_model

if TYPE_CHECKING:
    from merton.markets.kim_omberg import KimOmbergProblem

_GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0


@dataclass(frozen=True)
class GridSolution:
    """Value and policy on a grid of Sharpe ratios, at every decision date."""

    grid: np.ndarray  # (G,)
    log_f: np.ndarray  # (N + 1, G): log f_k, or g_k with log utility
    policy: np.ndarray  # (N, G)

    def log_f_at(self, k: int, x) -> np.ndarray:
        return CubicSpline(self.grid, self.log_f[k])(np.asarray(x, dtype=np.float64))

    def policy_at(self, k: int, x) -> np.ndarray:
        return np.interp(np.asarray(x, dtype=np.float64), self.grid, self.policy[k])


def gauss_hermite_2d(cov: np.ndarray, n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes (Q, 2) and weights (Q,) integrating against N(0, cov) in two dimensions."""
    t, w = np.polynomial.hermite_e.hermegauss(n_nodes)
    w = w / math.sqrt(2.0 * math.pi)
    u = np.stack(np.meshgrid(t, t, indexing="ij"), axis=-1).reshape(-1, 2)
    weights = np.outer(w, w).reshape(-1)
    return u @ np.linalg.cholesky(cov).T, weights


def solve_grid(
    problem: KimOmbergProblem,
    *,
    max_leverage: float = 50.0,
    n_grid: int = 121,
    width: float = 6.0,
    n_nodes: int = 16,
    tol: float = 1e-10,
) -> GridSolution:
    """Backward induction on a grid of X_bar +- ``width`` stationary standard deviations."""
    m, h, g = problem.market, problem.dt, problem.gamma
    pm = period_model(problem)
    grid = np.linspace(-width, width, n_grid) * m.stationary_sd + m.sharpe_mean
    cov = np.array([[pm.var_eta, pm.cov_eta_xi], [pm.cov_eta_xi, pm.var_xi]])
    nodes, weights = gauss_hermite_2d(cov, n_nodes)
    eta, xi = nodes[:, 0], nodes[:, 1]
    log_w = np.log(weights)
    mean_return = pm.i0 + pm.i1 * grid  # E[integral of X over the period | x]
    next_x = pm.x0 + pm.x1 * grid[:, None] + xi[None, :]  # (G, Q)

    n = problem.n_steps
    log_f = np.zeros((n + 1, n_grid))
    policy = np.empty((n, n_grid))
    sign = 1.0 if g > 1.0 else -1.0  # minimize for gamma > 1, maximize below
    bounds = (-max_leverage, max_leverage)
    for k in reversed(range(n)):
        future = CubicSpline(grid, log_f[k + 1])(next_x)  # (G, Q)
        if g == 1.0:
            pi = np.clip(mean_return / (m.sigma * h), -max_leverage, max_leverage)
            expected_log_return = (m.r - 0.5 * (pi * m.sigma) ** 2) * h + pi * m.sigma * mean_return
            log_f[k] = expected_log_return + future @ weights
            policy[k] = pi
            continue

        def objective(pi, future=future):
            """log E[exp((1 - gamma) dlog W) f_{k+1}(X')], one value per grid point."""
            drift = (1.0 - g) * ((m.r - 0.5 * (pi * m.sigma) ** 2) * h + pi * m.sigma * mean_return)
            shock = (1.0 - g) * m.sigma * pi[:, None] * eta[None, :]
            return drift + logsumexp(log_w[None, :] + shock + future, axis=1)

        pi = _golden_section(lambda p, f=objective: sign * f(p), *bounds, n_grid, tol)
        log_f[k] = objective(pi)
        policy[k] = pi
    return GridSolution(grid=grid, log_f=log_f, policy=policy)


def _golden_section(fn, lo: float, hi: float, size: int, tol: float) -> np.ndarray:
    """Vectorized golden-section search for the minimizers of ``size`` unimodal functions."""
    a, b = np.full(size, lo), np.full(size, hi)
    c, d = b - _GOLDEN * (b - a), a + _GOLDEN * (b - a)
    fc, fd = fn(c), fn(d)
    while np.max(b - a) > tol:
        left = fc < fd  # the minimum lies in [a, d], else in [c, b]
        a, b = np.where(left, a, c), np.where(left, d, b)
        # one interior point is reused; only the other one is new
        new_c = np.where(left, b - _GOLDEN * (b - a), d)
        new_d = np.where(left, c, a + _GOLDEN * (b - a))
        f_new = fn(np.where(left, new_c, new_d))
        fc, fd = np.where(left, f_new, fd), np.where(left, fc, f_new)
        c, d = new_c, new_d
    return 0.5 * (a + b)
