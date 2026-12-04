"""Merton (1969) portfolio problem with one or several correlated risky assets.

Market: a risk-free rate ``r`` and ``n`` risky assets following geometric Brownian
motions with drift vector ``mu`` and covariance matrix ``cov`` (both annualized).

Environment: the investor holds the vector of risky weights ``pi`` (fractions of
wealth) constant over each decision period of length ``dt`` and rebalances
continuously within it. Log wealth then evolves *exactly* as

    log W' = log W + (r + pi'(mu - r) - pi' cov pi / 2) dt + sqrt(dt) pi' L z,

with ``L`` the Cholesky factor of ``cov`` and ``z ~ N(0, I)``. There is no
discretization error, wealth stays positive, and the continuous-time Merton
solution is also the exact optimum of the discrete-time environment.

Observation: (tau, log W), with tau = remaining time / horizon in [0, 1].
Reward: 0 at intermediate steps and CRRA utility U(W_T) at the final step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from merton.markets.base import StepResult, VectorEnv, antithetic_pairs
from merton.utility import check_gamma, crra_from_log_wealth, inverse_crra_log


@dataclass(frozen=True, eq=False)
class MertonMarket:
    """Constant investment opportunity set: risk-free rate plus correlated GBM assets."""

    r: float
    mu: np.ndarray
    cov: np.ndarray

    def __post_init__(self) -> None:
        mu = np.atleast_1d(np.asarray(self.mu, dtype=np.float64))
        cov = np.atleast_2d(np.asarray(self.cov, dtype=np.float64))
        if mu.ndim != 1 or cov.shape != (mu.size, mu.size):
            raise ValueError(f"mu has shape {mu.shape} but cov has shape {cov.shape}")
        if not np.allclose(cov, cov.T):
            raise ValueError("covariance matrix must be symmetric")
        try:
            chol = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError as err:
            raise ValueError("covariance matrix must be positive definite") from err
        object.__setattr__(self, "mu", mu)
        object.__setattr__(self, "cov", cov)
        object.__setattr__(self, "_chol", chol)

    @classmethod
    def single_asset(cls, mu: float, sigma: float, r: float) -> MertonMarket:
        return cls(r=r, mu=np.array([mu]), cov=np.array([[sigma**2]]))

    @classmethod
    def from_vols(cls, mu, vols, corr, r: float) -> MertonMarket:
        """Build the covariance matrix from volatilities and a correlation matrix."""
        vols = np.asarray(vols, dtype=np.float64)
        corr = np.asarray(corr, dtype=np.float64)
        return cls(r=r, mu=np.asarray(mu, dtype=np.float64), cov=np.outer(vols, vols) * corr)

    @property
    def n_assets(self) -> int:
        return self.mu.size

    @property
    def excess_return(self) -> np.ndarray:
        return self.mu - self.r

    @property
    def vols(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    @property
    def corr(self) -> np.ndarray:
        return self.cov / np.outer(self.vols, self.vols)

    @property
    def chol(self) -> np.ndarray:
        return self._chol


@dataclass(frozen=True, eq=False)
class MertonProblem:
    """Terminal-wealth CRRA investment problem over a finite horizon."""

    market: MertonMarket
    gamma: float
    horizon: float = 1.0  # years
    n_steps: int = 12  # decision dates (12 = monthly over one year)
    w0: float = 1.0

    def __post_init__(self) -> None:
        check_gamma(self.gamma)
        if self.horizon <= 0 or self.n_steps < 1 or self.w0 <= 0:
            raise ValueError("horizon, n_steps and w0 must be positive")

    @property
    def dt(self) -> float:
        return self.horizon / self.n_steps


class MertonEnv(VectorEnv):
    """Vectorized, differentiable simulator of the Merton problem."""

    obs_dim = 2

    def __init__(
        self,
        problem: MertonProblem,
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
        self.n_assets = problem.market.n_assets
        self.act_dim = self.n_assets
        self.max_leverage = max_leverage
        self.init_log_wealth_spread = init_log_wealth_spread
        self.dtype = dtype
        self.device = torch.device(device)

        self.generator = torch.Generator(device=self.device)
        if seed is None:
            self.generator.seed()
        else:
            self.generator.manual_seed(seed)

        market = problem.market
        self._excess = self._tensor(market.excess_return)
        self._cov = self._tensor(market.cov)
        self._chol_t = self._tensor(market.chol.T)
        self._sqrt_dt = math.sqrt(problem.dt)

        self.t = 0
        self.log_wealth = torch.empty(0)

    def reset(self, noise: torch.Tensor | None = None) -> torch.Tensor:
        self.t = 0
        log_w = torch.full(
            (self.batch_size,), math.log(self.problem.w0), dtype=self.dtype, device=self.device
        )
        if self.init_log_wealth_spread > 0:
            u = torch.rand(
                self.batch_size, generator=self.generator, dtype=self.dtype, device=self.device
            )
            log_w = log_w + self.init_log_wealth_spread * (2.0 * u - 1.0)
        self.log_wealth = log_w
        return self._obs()

    def step(self, action: torch.Tensor, noise: torch.Tensor | None = None) -> StepResult:
        if self.t >= self.n_steps:
            raise RuntimeError("episode is over; call reset()")
        if action.shape != (self.batch_size, self.act_dim):
            expected = (self.batch_size, self.act_dim)
            raise ValueError(f"expected action shape {expected}, got {tuple(action.shape)}")
        z = self._draw_shocks() if noise is None else noise
        pi = action.clamp(-self.max_leverage, self.max_leverage)

        variance_rate = ((pi @ self._cov) * pi).sum(-1)
        drift = self.problem.market.r + pi @ self._excess - 0.5 * variance_rate
        shock = ((z @ self._chol_t) * pi).sum(-1)
        self.log_wealth = self.log_wealth + drift * self.problem.dt + self._sqrt_dt * shock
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
            (self.n_steps, n_draws, self.n_assets),
            generator=self.generator,
            dtype=self.dtype,
            device=self.device,
        )
        return antithetic_pairs(z) if antithetic else z

    def log_ce_from_mean_utility(self, mean_utility: float) -> float:
        return inverse_crra_log(mean_utility, self.problem.gamma)

    def _tensor(self, x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(x, dtype=self.dtype, device=self.device)

    def _draw_shocks(self) -> torch.Tensor:
        return torch.randn(
            (self.batch_size, self.n_assets),
            generator=self.generator,
            dtype=self.dtype,
            device=self.device,
        )

    def _obs(self) -> torch.Tensor:
        tau = torch.full_like(self.log_wealth, 1.0 - self.t / self.n_steps)
        return torch.stack([tau, self.log_wealth], dim=-1)
