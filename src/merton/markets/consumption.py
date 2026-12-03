"""Merton (1971) consumption-investment problem with CRRA utility and a bequest.

Each decision period of length dt, the investor first consumes the fraction c dt
of wealth (c is a consumption *rate*, per year), then invests the rest with risky
weights pi held over the period with continuous rebalancing, as in
:mod:`merton.markets.merton`. Log wealth evolves exactly as

    log W' = log W + log(1 - c dt) + (r + pi'e - pi' cov pi / 2) dt + sqrt(dt) pi' L z.

Reward: the discounted utility of consumption, e^{-rho t} U(c W) dt, at every step,
plus the bequest eps e^{-rho T} U(W_T) at the last step. Rewards are dense, unlike
the terminal-wealth problem.

Action: (pi_1, ..., pi_n, u), where u is the log consumption rate relative to the
neutral reference 1 / T of spending wealth evenly over the horizon:
c = exp(u) / T. The zero action therefore means "all in cash, consume 1/T per year".

Observation: (tau, log W), as in the terminal-wealth problem.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from merton.benchmarks.consumption import log_wealth_equivalent
from merton.markets.base import StepResult
from merton.markets.merton import MertonEnv, MertonMarket
from merton.utility import check_gamma, crra_from_log_wealth


@dataclass(frozen=True, eq=False)
class ConsumptionProblem:
    """Finite-horizon consumption and investment with discounting and a bequest."""

    market: MertonMarket
    gamma: float
    rho: float = 0.02  # subjective discount rate, per year
    horizon: float = 10.0  # years
    n_steps: int = 40  # decision dates (40 = quarterly over ten years)
    bequest: float = 1.0  # weight eps of the utility of terminal wealth
    w0: float = 1.0

    def __post_init__(self) -> None:
        check_gamma(self.gamma)
        if self.horizon <= 0 or self.n_steps < 1 or self.w0 <= 0:
            raise ValueError("horizon, n_steps and w0 must be positive")
        if not self.bequest > 0:
            raise ValueError("the bequest weight must be positive (else the last step is a corner)")

    @property
    def dt(self) -> float:
        return self.horizon / self.n_steps

    @property
    def decision_times(self) -> np.ndarray:
        """t_k = k dt, k = 0, ..., N - 1 (years)."""
        return np.arange(self.n_steps) * self.dt

    @property
    def consumption_reference(self) -> float:
        """Consumption rate of the zero action: 1 / T per year."""
        return 1.0 / self.horizon

    def consumption_rate(self, u):
        """Consumption rate (per year) of the consumption action ``u``."""
        exp = torch.exp if isinstance(u, torch.Tensor) else np.exp
        return self.consumption_reference * exp(u)

    def consumption_action(self, rate):
        """Inverse of :meth:`consumption_rate`."""
        log = torch.log if isinstance(rate, torch.Tensor) else np.log
        return log(rate / self.consumption_reference)


class ConsumptionEnv(MertonEnv):
    """Vectorized, differentiable simulator of the consumption-investment problem.

    Consumption is kept within [min_consumption_rate, max_consumption_fraction / dt]:
    the upper bound stops a single step from wiping out most of the wealth, which
    with CRRA utility would make returns extremely heavy-tailed.
    """

    def __init__(
        self,
        problem: ConsumptionProblem,
        batch_size: int,
        *,
        max_leverage: float = 5.0,
        max_consumption_fraction: float = 0.5,
        min_consumption_rate: float = 1e-4,
        init_log_wealth_spread: float = 0.0,
        seed: int | None = None,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(
            problem,
            batch_size,
            max_leverage=max_leverage,
            init_log_wealth_spread=init_log_wealth_spread,
            seed=seed,
            dtype=dtype,
            device=device,
        )
        if not 0 < max_consumption_fraction < 1:
            raise ValueError("max_consumption_fraction must be in (0, 1)")
        self.act_dim = self.n_assets + 1
        reference = problem.consumption_reference
        self.consumption_bounds = (
            math.log(min_consumption_rate / reference),
            math.log(max_consumption_fraction / problem.dt / reference),
        )
        self._log_reference = math.log(reference)
        self._discount = self._tensor(np.exp(-problem.rho * problem.decision_times))
        self._bequest_weight = problem.bequest * math.exp(-problem.rho * problem.horizon)

    def step(self, action: torch.Tensor, noise: torch.Tensor | None = None) -> StepResult:
        if self.t >= self.n_steps:
            raise RuntimeError("episode is over; call reset()")
        if action.shape != (self.batch_size, self.act_dim):
            expected = (self.batch_size, self.act_dim)
            raise ValueError(f"expected action shape {expected}, got {tuple(action.shape)}")
        problem, dt = self.problem, self.problem.dt
        z = self._draw_shocks() if noise is None else noise
        pi = action[:, : self.n_assets].clamp(-self.max_leverage, self.max_leverage)
        u = action[:, self.n_assets].clamp(*self.consumption_bounds)
        log_rate = self._log_reference + u

        consumption_utility = crra_from_log_wealth(log_rate + self.log_wealth, problem.gamma)
        reward = self._discount[self.t] * dt * consumption_utility

        variance_rate = ((pi @ self._cov) * pi).sum(-1)
        drift = problem.market.r + pi @ self._excess - 0.5 * variance_rate
        shock = ((z @ self._chol_t) * pi).sum(-1)
        spent = torch.log1p(-torch.exp(log_rate) * dt)
        self.log_wealth = self.log_wealth + spent + drift * dt + self._sqrt_dt * shock
        self.t += 1

        done = self.t == self.n_steps
        if done:
            bequest = crra_from_log_wealth(self.log_wealth, problem.gamma)
            reward = reward + self._bequest_weight * bequest
        return StepResult(self._obs(), reward, done)

    def log_ce_from_mean_utility(self, mean_utility: float) -> float:
        """Log wealth equivalent: the initial wealth giving the optimal investor this utility."""
        return log_wealth_equivalent(self.problem, mean_utility)
