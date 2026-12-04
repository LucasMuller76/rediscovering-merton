"""Predictable returns: the Kim and Omberg (1996) market with a mean-reverting Sharpe ratio.

Market. A risk-free rate r and one stock whose expected excess return is sigma X_t,
where the market price of risk (Sharpe ratio) X_t follows an Ornstein-Uhlenbeck
process whose shocks are correlated with stock returns:

    dS / S = (r + sigma X_t) dt + sigma dZ_S,
    dX     = -lambda (X_t - X_bar) dt + sigma_X dZ_X,      d<Z_S, Z_X> = rho dt.

With rho < 0, a fall in the stock comes with a rise in future expected returns, so
returns mean-revert. Estimates based on the dividend-price ratio put rho close to -1
(Barberis, 2000; Campbell and Viceira, 1999).

Environment. As in :mod:`merton.markets.merton`, the investor holds the risky weight pi
constant over each decision period of length h and rebalances continuously within it.
Log wealth then changes *exactly* by

    log W' - log W = (r - pi^2 sigma^2 / 2) h + pi sigma (I + Z_S(t + h) - Z_S(t)),

with I the integral of X over the period. Given X_t, the triple (X_{t+h}, I, Z_S
increment) is Gaussian with known moments (:func:`transition_moments`), so the
simulator has no discretization error.

Observation: (tau, log W, X), with tau = remaining time / horizon in [0, 1].
Reward: CRRA utility of terminal wealth at the final step, 0 before.
The initial X is drawn from its stationary distribution N(X_bar, sigma_X^2 / (2 lambda))
unless the problem fixes it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from merton.markets.base import StepResult, VectorEnv, antithetic_pairs
from merton.utility import check_gamma, crra_from_log_wealth, inverse_crra_log


@dataclass(frozen=True)
class KimOmbergMarket:
    """One stock with a mean-reverting Sharpe ratio, plus a risk-free asset (all annualized)."""

    r: float
    sigma: float  # stock volatility
    sharpe_mean: float  # X_bar, the long-run Sharpe ratio
    mean_reversion: float  # lambda, per year
    sharpe_vol: float  # sigma_X, volatility of the Sharpe ratio
    correlation: float  # rho, between stock returns and Sharpe-ratio shocks

    def __post_init__(self) -> None:
        if not (self.sigma > 0 and self.mean_reversion > 0 and self.sharpe_vol > 0):
            raise ValueError("sigma, mean_reversion and sharpe_vol must be positive")
        if not -1.0 < self.correlation < 1.0:
            raise ValueError("correlation must lie strictly between -1 and 1")

    @property
    def n_assets(self) -> int:
        return 1

    @property
    def stationary_sd(self) -> float:
        """Standard deviation of the stationary distribution of X."""
        return self.sharpe_vol / math.sqrt(2.0 * self.mean_reversion)


@dataclass(frozen=True)
class TransitionMoments:
    """Conditional moments of one period of length h, given X_t = x.

    E[X_{t+h}] = X_bar + decay (x - X_bar) and E[I] = X_bar h + weight (x - X_bar);
    ``cov`` is the covariance matrix of the innovations of (X_{t+h}, I, Z_S increment).
    """

    decay: float  # e^{-lambda h}
    weight: float  # (1 - e^{-lambda h}) / lambda
    cov: np.ndarray  # (3, 3)


def transition_moments(market: KimOmbergMarket, h: float) -> TransitionMoments:
    """Exact moments of the Sharpe ratio, its integral and the stock shock over a period.

    With v the time left in the period, the innovations are stochastic integrals
    against dZ_X with kernels sigma_X e^{-lambda v} (for X_{t+h}) and
    sigma_X (1 - e^{-lambda v}) / lambda (for I), and dZ_S = rho dZ_X + sqrt(1 - rho^2) dZ_perp.
    """
    lam, vol, rho = market.mean_reversion, market.sharpe_vol, market.correlation
    e1 = -math.expm1(-lam * h) / lam  # int_0^h e^{-lambda v} dv
    e2 = -math.expm1(-2.0 * lam * h) / (2.0 * lam)  # int_0^h e^{-2 lambda v} dv
    var_x = vol**2 * e2
    cov_xi = vol**2 * (e1 - e2) / lam
    var_i = (vol / lam) ** 2 * (h - 2.0 * e1 + e2)
    cov_xs = rho * vol * e1
    cov_is = rho * vol * (h - e1) / lam
    cov = np.array([[var_x, cov_xi, cov_xs], [cov_xi, var_i, cov_is], [cov_xs, cov_is, h]])
    return TransitionMoments(decay=math.exp(-lam * h), weight=e1, cov=cov)


@dataclass(frozen=True, eq=False)
class KimOmbergProblem:
    """Terminal-wealth CRRA investment problem with predictable returns."""

    market: KimOmbergMarket
    gamma: float
    horizon: float = 10.0  # years
    n_steps: int = 40  # decision dates (40 = quarterly over ten years)
    w0: float = 1.0
    x0: float | None = None  # initial Sharpe ratio; None draws it from the stationary law

    def __post_init__(self) -> None:
        check_gamma(self.gamma)
        if self.horizon <= 0 or self.n_steps < 1 or self.w0 <= 0:
            raise ValueError("horizon, n_steps and w0 must be positive")

    @property
    def dt(self) -> float:
        return self.horizon / self.n_steps


class KimOmbergEnv(VectorEnv):
    """Vectorized, differentiable simulator of the predictable-returns problem.

    Shocks have four channels: the first three drive each period's innovations, and
    the fourth channel of the *first* period sets the initial Sharpe ratio, so that
    rollouts sharing a noise tensor also share their initial states (and antithetic
    paths start from mirrored states).
    """

    obs_dim = 3
    act_dim = 1
    noise_dim = 4

    def __init__(
        self,
        problem: KimOmbergProblem,
        batch_size: int,
        *,
        max_leverage: float = 5.0,
        init_log_wealth_spread: float = 0.0,
        seed: int | None = None,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        self.problem = problem
        self.batch_size = batch_size
        self.n_steps = problem.n_steps
        self.horizon = problem.horizon
        self.max_leverage = max_leverage
        self.init_log_wealth_spread = init_log_wealth_spread
        self.dtype = dtype
        self.device = torch.device(device)

        self.generator = torch.Generator(device=self.device)
        if seed is None:
            self.generator.seed()
        else:
            self.generator.manual_seed(seed)

        moments = transition_moments(problem.market, problem.dt)
        self._decay, self._weight = moments.decay, moments.weight
        self._chol_t = torch.as_tensor(
            np.linalg.cholesky(moments.cov).T, dtype=dtype, device=self.device
        )
        self.t = 0
        self.log_wealth = torch.empty(0)
        self.sharpe = torch.empty(0)

    def reset(self, noise: torch.Tensor | None = None) -> torch.Tensor:
        self.t = 0
        shape, kw = (self.batch_size,), {"dtype": self.dtype, "device": self.device}
        log_w = torch.full(shape, math.log(self.problem.w0), **kw)
        if self.init_log_wealth_spread > 0:
            u = torch.rand(shape, generator=self.generator, **kw)
            log_w = log_w + self.init_log_wealth_spread * (2.0 * u - 1.0)
        market = self.problem.market
        if self.problem.x0 is not None:
            sharpe = torch.full(shape, float(self.problem.x0), **kw)
        else:
            if noise is None:
                z = torch.randn(shape, generator=self.generator, **kw)
            else:
                z = noise[0, :, 3]
            sharpe = market.sharpe_mean + market.stationary_sd * z
        self.log_wealth, self.sharpe = log_w, sharpe
        return self._obs()

    def step(self, action: torch.Tensor, noise: torch.Tensor | None = None) -> StepResult:
        if self.t >= self.n_steps:
            raise RuntimeError("episode is over; call reset()")
        if action.shape != (self.batch_size, self.act_dim):
            expected = (self.batch_size, self.act_dim)
            raise ValueError(f"expected action shape {expected}, got {tuple(action.shape)}")
        z = self._draw_shocks() if noise is None else noise
        innovations = z[:, :3] @ self._chol_t  # (batch, 3): X_{t+h}, I, Z_S increment
        market, h = self.problem.market, self.problem.dt
        pi = action[:, 0].clamp(-self.max_leverage, self.max_leverage)

        gap = self.sharpe - market.sharpe_mean
        integral = market.sharpe_mean * h + self._weight * gap + innovations[:, 1]
        drift = (market.r - 0.5 * (pi * market.sigma) ** 2) * h
        shock = pi * market.sigma * (integral + innovations[:, 2])
        self.log_wealth = self.log_wealth + drift + shock
        self.sharpe = market.sharpe_mean + self._decay * gap + innovations[:, 0]
        self.t += 1

        done = self.t == self.n_steps
        if done:
            reward = crra_from_log_wealth(self.log_wealth, self.problem.gamma)
        else:
            reward = torch.zeros_like(self.log_wealth)
        return StepResult(self._obs(), reward, done)

    def sample_noise(self, antithetic: bool = False) -> torch.Tensor:
        if antithetic and self.batch_size % 2:
            raise ValueError("antithetic sampling needs an even batch size")
        n_draws = self.batch_size // 2 if antithetic else self.batch_size
        z = torch.randn(
            (self.n_steps, n_draws, self.noise_dim),
            generator=self.generator,
            dtype=self.dtype,
            device=self.device,
        )
        return antithetic_pairs(z) if antithetic else z

    def log_ce_from_mean_utility(self, mean_utility: float) -> float:
        return inverse_crra_log(mean_utility, self.problem.gamma)

    def _draw_shocks(self) -> torch.Tensor:
        return torch.randn(
            (self.batch_size, self.noise_dim),
            generator=self.generator,
            dtype=self.dtype,
            device=self.device,
        )

    def _obs(self) -> torch.Tensor:
        tau = torch.full_like(self.log_wealth, 1.0 - self.t / self.n_steps)
        return torch.stack([tau, self.log_wealth, self.sharpe], dim=-1)
