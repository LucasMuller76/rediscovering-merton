"""Smoke tests: every figure builds from tables shaped like results/summary and saves."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from merton.benchmarks.closed_form import merton_fraction  # noqa: E402
from merton.markets.presets import default_single_asset  # noqa: E402
from merton.plotting import figures as F  # noqa: E402
from merton.plotting import style as S  # noqa: E402

ALGO = "agent.algo"
ALGOS = list(S.ALGORITHMS)
N_ASSETS = "task.market_kwargs.n_assets"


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


FIGURES = {  # name: (builder, number of axes)
    "gamma_sweep": (
        lambda: F.gamma_sweep(actions_table(), loss_table("task.gamma", (1.0, 2.0, 5.0))),
        2,
    ),
    "parity": (lambda: F.parity([actions_table()]), 4),
    "policy_surfaces": (lambda: F.policy_surfaces(surfaces_table(), gamma=2.0), 5),  # + colorbar
    "learning_curves": (lambda: F.learning_curves(curves_table(), gamma=2.0, optimal=0.75), 2),
    "multi_asset_weights": (
        lambda: F.multi_asset_weights(weights_table([1.58, -0.92]), factor_table()),
        2,
    ),
    "dimension_scaling": (lambda: F.dimension_scaling(loss_table(N_ASSETS, (2, 5, 10))), 2),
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
