"""Smoke tests: every figure builds from tables shaped like results/summary and saves."""

import functools
import itertools

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from merton.analysis import HEDGING_SD, hedging_dates  # noqa: E402
from merton.benchmarks import kim_omberg as ko  # noqa: E402
from merton.benchmarks.closed_form import merton_fraction  # noqa: E402
from merton.benchmarks.consumption import (  # noqa: E402
    continuous_consumption_rate,
    optimal_consumption_rates,
)
from merton.markets.consumption import ConsumptionProblem  # noqa: E402
from merton.markets.kim_omberg import KimOmbergProblem  # noqa: E402
from merton.markets.presets import default_single_asset, predictable_returns  # noqa: E402
from merton.plotting import figures as F  # noqa: E402
from merton.plotting import style as S  # noqa: E402

ALGO = "agent.algo"
ALGOS = list(S.ALGORITHMS)
N_ASSETS = "task.market_kwargs.n_assets"
GAMMAS, RHOS = (1.0, 2.0, 5.0), (0.02, 0.08)
# Deterministic consumption relative to the optimum (the median of a lognormal rate).
MEDIAN_FACTOR = {"reinforce": 0.74, "a2c": 0.75, "ppo": 0.61, "pathwise": 1.0}


@pytest.fixture(autouse=True)
def _style():
    S.apply_style()
    yield
    plt.close("all")


def _learned(value: float, half_width: float = 0.01) -> dict:
    return {
        "learned_iqm": value,
        "learned_ci_low": value - half_width,
        "learned_ci_high": value + half_width,
    }


def actions_table(gammas=(1.0, 2.0, 5.0), algos=ALGOS, shift=0.0) -> pd.DataFrame:
    market = default_single_asset()
    rows = []
    for gamma in gammas:
        optimal = float(merton_fraction(market, gamma)[0])
        for i, algo in enumerate(algos):
            learned = optimal + 0.005 * i + shift
            rows.append({"task.gamma": gamma, ALGO: algo, "asset": 0, "optimal": optimal})
            rows[-1].update(_learned(learned))
    return pd.DataFrame(rows)


def loss_table(key: str, values, algos=ALGOS) -> pd.DataFrame:
    rows = []
    for value in values:
        for i, algo in enumerate(algos):
            loss, rmse = 0.1 * (i + 1), 0.01 * (i + 1)
            rows.append(
                {
                    key: value,
                    ALGO: algo,
                    "loss_iqm_bps": loss,
                    "loss_ci_low": -0.001,  # Monte Carlo noise can push a bound below zero
                    "loss_ci_high": 2 * loss,
                    "rmse_iqm": rmse,
                    "rmse_ci_low": rmse / 2,
                    "rmse_ci_high": 2 * rmse,
                }
            )
    return pd.DataFrame(rows)


def surfaces_table(gamma: float = 2.0, algos=ALGOS) -> pd.DataFrame:
    optimal = float(merton_fraction(default_single_asset(), gamma)[0])
    rows = [
        {
            "task.gamma": gamma,
            ALGO: algo,
            "tau": tau,
            "log_wealth": log_wealth,
            "asset": 0,
            "action_mean": optimal - 0.2 * abs(log_wealth),
            "optimal": optimal,
        }
        for algo in algos
        for tau in np.arange(12, 0, -1) / 12
        for log_wealth in np.linspace(-0.5, 0.5, 11)
    ]
    return pd.DataFrame(rows)


def curves_table(algos=ALGOS) -> pd.DataFrame:
    rows = []
    for algo in algos:
        for iteration in range(0, 101, 10):
            loss = 200 * np.exp(-iteration / 10) + 0.1
            share = 0.75 * (1 - np.exp(-iteration / 20))
            rows.append(
                {
                    ALGO: algo,
                    "iteration": iteration,
                    "episodes": iteration * 4096,
                    "welfare_loss_bps_iqm": loss,
                    "welfare_loss_bps_low": 0.8 * loss,
                    "welfare_loss_bps_high": 1.2 * loss,
                    "action_0_iqm": share,
                    "action_0_low": share - 0.02,
                    "action_0_high": share + 0.02,
                }
            )
    return pd.DataFrame(rows)


def weights_table(optimal, algos=ALGOS, **columns) -> pd.DataFrame:
    rows = []
    for algo in algos:
        for k, weight in enumerate(optimal):
            rows.append({**columns, ALGO: algo, "asset": k, "optimal": weight})
            rows[-1].update(_learned(weight + 0.01))
    return pd.DataFrame(rows)


def factor_table() -> pd.DataFrame:
    tables = [weights_table(np.linspace(0.4, -0.2, n), **{N_ASSETS: n}) for n in (2, 5, 10)]
    return pd.concat(tables, ignore_index=True)


def _band(prefix: str, value: float, half_width: float) -> dict:
    return {
        f"{prefix}_iqm": value,
        f"{prefix}_low": value - half_width,
        f"{prefix}_high": value + half_width,
    }


def profiles_table(gammas=GAMMAS, rhos=RHOS, algos=ALGOS) -> pd.DataFrame:
    """Risky-share and consumption profiles shaped like the export of a consumption sweep."""
    rows = []
    for gamma, rho in itertools.product(gammas, rhos):
        problem = ConsumptionProblem(default_single_asset(), gamma=gamma, rho=rho)
        optimal = optimal_consumption_rates(problem)
        continuous = continuous_consumption_rate(problem, problem.decision_times)
        pi = float(merton_fraction(problem.market, gamma)[0])
        for algo, k in itertools.product(algos, range(problem.n_steps)):
            key = {"task.gamma": gamma, "task.rho": rho, ALGO: algo, "step": k}
            key["time"] = problem.decision_times[k]
            rows.append({**key, "quantity": "pi_0", "optimal": pi, "continuous": pi, "n_runs": 10})
            rows[-1].update(_band("learned", pi + 0.01, 0.02))
            rows[-1].update(_band("stochastic_mean", pi + 0.01, 0.02))
            rate = optimal[k]
            rows.append({**key, "quantity": "consumption", "optimal": rate, "n_runs": 10})
            rows[-1]["continuous"] = continuous[k]
            rows[-1].update(_band("learned", MEDIAN_FACTOR[algo] * rate, 0.05 * rate))
            mean = rate if algo == "pathwise" else 1.03 * rate
            rows[-1].update(_band("stochastic_mean", mean, 0.05 * rate))
    return pd.DataFrame(rows)


def consumption_tables(algos=ALGOS) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Actions, summary and corrected-loss tables of a consumption sweep."""
    keys = [{"task.gamma": g, "task.rho": r} for g, r in itertools.product(GAMMAS, RHOS)]
    actions = pd.concat(
        [actions_table(gammas=GAMMAS, algos=algos).assign(**{"task.rho": rho}) for rho in RHOS],
        ignore_index=True,
    )
    summary = pd.concat(
        [loss_table("task.gamma", GAMMAS, algos).assign(**{"task.rho": rho}) for rho in RHOS],
        ignore_index=True,
    )
    summary["loss_iqm_bps"] *= 1000  # as trained, the stochastic agents lose ~100 bps
    summary["loss_ci_high"] *= 1000
    stochastic = [a for a in algos if a != "pathwise"]
    corrected = pd.DataFrame(
        [
            {
                **key,
                ALGO: algo,
                "loss_iqm_bps": 8.0,
                "loss_ci_low": 6.0,
                "loss_ci_high": 10.0,
                "consumption_std_iqm": 1.0 if algo == "ppo" else 0.78,
            }
            for key, algo in itertools.product(keys, stochastic)
        ]
    )
    return actions, summary, corrected


HORIZON, CORRELATION = "task.horizon", "task.market_kwargs.correlation"
HORIZONS, CORRELATIONS = (1.0, 5.0, 10.0, 20.0), (0.0, -0.5, -0.93)


@functools.cache
def hedging_table(algos=tuple(ALGOS)) -> pd.DataFrame:
    """Learned vs theoretical weights shaped like the export of a predictable-returns sweep."""
    rows = []
    for horizon, correlation in itertools.product(HORIZONS, CORRELATIONS):
        market = predictable_returns(correlation)
        p = KimOmbergProblem(market, gamma=2.0, horizon=horizon, n_steps=int(4 * horizon))
        steps, z = (g.ravel() for g in np.meshgrid(hedging_dates(p.n_steps), HEDGING_SD))
        x = market.sharpe_mean + market.stationary_sd * z
        sol, (intercept, slope) = ko.discrete_solution(p), ko.myopic_coefficients(p)
        theory = pd.DataFrame(
            {
                "step": steps,
                "z": z,
                "time": steps * p.dt,
                "x": x,
                "optimal": sol.intercept[steps] + sol.slope[steps] * x,
                "myopic": intercept + slope * x,
                "continuous": ko.continuous_policy(p, p.horizon - steps * p.dt, x),
                "continuous_myopic": ko.continuous_myopic_demand(p, x),
            }
        )
        for i, algo in enumerate(algos):
            frame = theory.assign(**{HORIZON: horizon, CORRELATION: correlation, ALGO: algo})
            learned = frame["optimal"] + 0.05 * (i - 1.5) + 0.2 * (frame["step"] == steps.max())
            for prefix, value in (("learned", learned), ("hedging", learned - frame["myopic"])):
                frame = frame.assign(**_band(prefix, value, 0.1))
            rows.append(frame.assign(n_runs=10))
    return pd.concat(rows, ignore_index=True)


def predictability_tables(algos=ALGOS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summary and reference-loss tables of a predictable-returns sweep."""
    summary = pd.concat(
        [loss_table(HORIZON, HORIZONS, algos).assign(**{CORRELATION: c}) for c in CORRELATIONS],
        ignore_index=True,
    )
    summary[["loss_iqm_bps", "loss_ci_high"]] *= 30
    references = pd.DataFrame(
        [
            {HORIZON: h, CORRELATION: c, "reference": name, "loss_bps": loss * (1 - c) * h / 20}
            for h, c, (name, loss) in itertools.product(
                HORIZONS, CORRELATIONS, [("myopic", 100.0), ("unconditional", 800.0)]
            )
        ]
    )
    return summary, references


FIGURES = {  # name: (builder, number of axes)
    "gamma_sweep": (
        lambda: F.gamma_sweep(actions_table(), loss_table("task.gamma", (1.0, 2.0, 5.0))),
        2,
    ),
    "parity": (lambda: F.parity([actions_table()]), 4),
    "policy_surfaces": (lambda: F.policy_surfaces(surfaces_table(), gamma=2.0), 5),  # + colorbar
    "learning_curves": (lambda: F.learning_curves(curves_table(), gamma=2.0, optimal=0.75), 2),
    "learning_curves_legend": (
        lambda: F.learning_curves(curves_table(), gamma=2.0, optimal=0.75, optimum_in_legend=True),
        2,
    ),
    "multi_asset_weights": (
        lambda: F.multi_asset_weights(weights_table([1.58, -0.92]), factor_table()),
        2,
    ),
    "dimension_scaling": (lambda: F.dimension_scaling(loss_table(N_ASSETS, (2, 5, 10))), 2),
    "consumption_profiles": (lambda: F.consumption_profiles(profiles_table()), 6),
    "exploration_bias": (
        lambda: F.exploration_bias(
            profiles_table(), gamma=2.0, rho=0.02, corrected=consumption_tables()[2]
        ),
        3,
    ),
    "consumption_summary": (lambda: F.consumption_summary(*consumption_tables()), 4),
    "hedging_vs_horizon": (lambda: F.hedging_vs_horizon(hedging_table()), 3),
    "hedging_profiles": (lambda: F.hedging_profiles(hedging_table()), 4),
    "policy_slices": (lambda: F.policy_slices(hedging_table()), 4),
    "deviation_surfaces": (lambda: F.deviation_surfaces(hedging_table()), 5),  # + colorbar
    "predictability_losses": (lambda: F.predictability_losses(*predictability_tables()), 3),
}


@pytest.mark.parametrize("name", sorted(FIGURES))
def test_figure_builds_and_saves(name, tmp_path):
    build, n_axes = FIGURES[name]
    fig = build()
    assert len(fig.axes) == n_axes
    paths = S.save(fig, name, tmp_path / "pdf", tmp_path / "png")
    assert [p.suffix for p in paths] == [".pdf", ".png"]
    assert all(p.stat().st_size > 1000 for p in paths)


def test_figures_follow_the_algorithms_present():
    fig = F.gamma_sweep(
        actions_table(algos=["ppo", "a2c"]), loss_table("task.gamma", (1.0, 2.0), ["ppo", "a2c"])
    )
    labels = [text.get_text() for text in fig.legends[0].get_texts()]
    assert labels == ["Merton (1969) closed form", "A2C", "PPO"]  # fixed order, not input order
    assert len(F.policy_surfaces(surfaces_table(algos=["pathwise"]), gamma=2.0).axes) == 2


def test_parity_counts_tasks_once():
    base = actions_table(gammas=(1.0, 2.0))
    repeated = actions_table(gammas=(2.0,))  # the same task exported by a second sweep
    same_optimum = actions_table(gammas=(2.0,), shift=0.003)  # another task, same pi*
    fig = F.parity([base, repeated, same_optimum])
    points = fig.axes[0].containers[0].lines[0].get_xdata()  # first algorithm's markers
    assert len(points) == 3


def test_style_helpers():
    assert [S.plain_number(v) for v in (0, 0.01, 1.5, 10, 12345)] == [
        "0",
        "0.01",
        "1.5",
        "10",
        "12,345",
    ]
    np.testing.assert_allclose(S.dodge(1, 0.3), [0.0])
    np.testing.assert_allclose(S.dodge(3, 0.2), [-0.1, 0.0, 0.1])
    _, ax = plt.subplots()
    S.loss_axis(ax, top=0.92)  # the axis ends at a labeled power of ten
    assert ax.get_yscale() == "symlog" and ax.get_ylim() == (0.0, 1.0)
    S.loss_axis(ax, top=12.0)
    assert ax.get_ylim() == (0.0, 100.0)

    fig = plt.figure(figsize=(4, 2))
    fig.add_axes((0.1, 0.1, 0.8, 0.7))
    assert S.legend_y(fig, gap=0.4) == pytest.approx(0.8 + 0.4 / 2)  # 0.4 in above the axes
