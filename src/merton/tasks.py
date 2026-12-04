"""Benchmark tasks: an environment factory paired with its known optimal policy."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from merton.benchmarks import consumption, kim_omberg
from merton.benchmarks.closed_form import optimal_policy, optimal_policy_fn
from merton.markets import presets
from merton.markets.base import PolicyFn, VectorEnv
from merton.markets.consumption import ConsumptionEnv, ConsumptionProblem
from merton.markets.kim_omberg import KimOmbergEnv, KimOmbergMarket, KimOmbergProblem
from merton.markets.merton import MertonEnv, MertonMarket, MertonProblem
from merton.utils.config import TaskConfig

MARKETS: dict[str, Callable] = {
    "single_asset": presets.single_asset,
    "default_single_asset": presets.default_single_asset,
    "short_sale_pair": presets.short_sale_pair,
    "factor_market": presets.factor_market,
    "predictable_returns": presets.predictable_returns,
}
TASK_KINDS = ("merton", "consumption", "kim_omberg")


@dataclass
class Task:
    name: str
    problem: object
    make_env: Callable[..., VectorEnv]  # make_env(batch_size, seed, training=False)
    optimal_fn: PolicyFn
    optimal_action: np.ndarray | None  # set when the optimal policy is a constant
    decision_taus: np.ndarray  # remaining-time fractions at the decision dates
    # observation coordinates after (tau, log W) at which the policy is probed
    probe_state: tuple[float, ...] = ()
    # simpler strategies whose welfare loss is reported next to the agents'
    references: dict[str, PolicyFn] = field(default_factory=dict)


def build_task(cfg: TaskConfig) -> Task:
    if cfg.kind == "merton":
        return _merton_task(cfg)
    if cfg.kind == "consumption":
        return _consumption_task(cfg)
    if cfg.kind == "kim_omberg":
        return _kim_omberg_task(cfg)
    raise ValueError(f"unknown task kind {cfg.kind!r}; choose from {list(TASK_KINDS)}")


def _market(cfg: TaskConfig, kind: type = MertonMarket):
    try:
        factory = MARKETS[cfg.market]
    except KeyError:
        raise ValueError(f"unknown market {cfg.market!r}; choose from {list(MARKETS)}") from None
    market = factory(**cfg.market_kwargs)
    if not isinstance(market, kind):
        raise ValueError(f"task kind {cfg.kind!r} cannot use market {cfg.market!r}")
    return market


def _merton_task(cfg: TaskConfig) -> Task:
    market = _market(cfg)
    problem = MertonProblem(market, gamma=cfg.gamma, horizon=cfg.horizon, n_steps=cfg.n_steps)

    def make_env(batch_size: int, seed: int, training: bool = False) -> MertonEnv:
        return MertonEnv(
            problem,
            batch_size,
            seed=seed,
            max_leverage=cfg.max_leverage,
            init_log_wealth_spread=cfg.init_log_wealth_spread if training else 0.0,
        )

    return Task(
        name=f"merton[{cfg.market}, gamma={cfg.gamma:g}]",
        problem=problem,
        make_env=make_env,
        optimal_fn=optimal_policy_fn(problem),
        optimal_action=optimal_policy(problem),
        decision_taus=1.0 - np.arange(cfg.n_steps) / cfg.n_steps,
    )


def _consumption_task(cfg: TaskConfig) -> Task:
    problem = ConsumptionProblem(
        _market(cfg),
        gamma=cfg.gamma,
        rho=cfg.rho,
        horizon=cfg.horizon,
        n_steps=cfg.n_steps,
        bequest=cfg.bequest,
    )

    def make_env(batch_size: int, seed: int, training: bool = False) -> ConsumptionEnv:
        return ConsumptionEnv(
            problem,
            batch_size,
            seed=seed,
            max_leverage=cfg.max_leverage,
            init_log_wealth_spread=cfg.init_log_wealth_spread if training else 0.0,
        )

    return Task(
        name=f"consumption[{cfg.market}, gamma={cfg.gamma:g}, rho={cfg.rho:g}]",
        problem=problem,
        make_env=make_env,
        optimal_fn=consumption.optimal_policy_fn(problem),
        optimal_action=None,  # the optimal consumption rate changes over time
        decision_taus=1.0 - np.arange(cfg.n_steps) / cfg.n_steps,
    )


def _kim_omberg_task(cfg: TaskConfig) -> Task:
    market = _market(cfg, KimOmbergMarket)
    problem = KimOmbergProblem(market, gamma=cfg.gamma, horizon=cfg.horizon, n_steps=cfg.n_steps)

    def make_env(batch_size: int, seed: int, training: bool = False) -> KimOmbergEnv:
        return KimOmbergEnv(
            problem,
            batch_size,
            seed=seed,
            max_leverage=cfg.max_leverage,
            init_log_wealth_spread=cfg.init_log_wealth_spread if training else 0.0,
        )

    rho = market.correlation
    return Task(
        name=f"kim_omberg[{cfg.market}, gamma={cfg.gamma:g}, rho={rho:g}, T={cfg.horizon:g}]",
        problem=problem,
        make_env=make_env,
        optimal_fn=kim_omberg.optimal_policy_fn(problem),
        optimal_action=None,  # the optimal weight depends on the Sharpe ratio and the date
        decision_taus=1.0 - np.arange(cfg.n_steps) / cfg.n_steps,
        probe_state=(market.sharpe_mean,),
        references={
            "myopic": kim_omberg.myopic_policy_fn(problem),
            "unconditional": kim_omberg.unconditional_policy_fn(problem),
        },
    )
