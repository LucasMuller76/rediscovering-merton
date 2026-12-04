"""Regenerate every figure from the versioned tables in results/summary (no training).

PDFs go to paper/figures/ (vector, for the paper); the figures used in the README
are also saved as PNG in assets/.

Examples:
    uv run python scripts/make_figures.py
    uv run python scripts/make_figures.py --only e1_gamma_sweep
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from merton.plotting import figures as F  # noqa: E402
from merton.plotting.style import apply_style, save  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "summary"
PDF_DIR = ROOT / "paper" / "figures"
PNG_DIR = ROOT / "assets"
README_FIGURES = {
    "e1_gamma_sweep",
    "e2_weights",
    "e3_consumption_profiles",
    "e4_hedging_horizon",
    "e5_overview",
}


def table(name: str) -> pd.DataFrame:
    path = SUMMARY / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(path.relative_to(ROOT))
    return pd.read_csv(path)


GAMMA, RHO, N_ASSETS = "task.gamma", "task.rho", "task.market_kwargs.n_assets"
HORIZON, CORRELATION = "task.horizon", "task.market_kwargs.correlation"
CONSUMPTION_TASK = {GAMMA: 2.0, RHO: 0.02}  # the E3 task of the ablations
PREDICTABILITY_TASK = {HORIZON: 10.0, CORRELATION: -0.93}  # and the E4 one


def select(frame: pd.DataFrame, values: dict) -> pd.DataFrame:
    """The rows with these configuration values."""
    mask = np.ones(len(frame), dtype=bool)
    for column, value in values.items():
        mask &= np.isclose(frame[column], value)
    return frame[mask]


def overview() -> pd.DataFrame:
    """The tasks of the E5 overview, a few per problem, in display order."""
    parts = []

    def add(problem: str, task: str, rows: pd.DataFrame) -> None:
        parts.append(rows.assign(problem=problem, task=task))

    e1 = table("e1_gamma_summary")
    for gamma in (1.0, 2.0, 5.0):
        add("Merton, one risky asset (E1)", f"γ = {gamma:g}", select(e1, {GAMMA: gamma}))
    several = "Several risky assets (E2)"
    add(several, "Correlated pair", table("e2_short_sale_summary"))
    e2 = table("e2_factor_summary")
    for n in (2, 5, 10):
        add(several, f"One factor, {n} assets", select(e2, {N_ASSETS: n}))
    e3 = table("e3_consumption_summary")
    for gamma in (1.0, 2.0, 5.0):
        rows = select(e3, {GAMMA: gamma, RHO: 0.02})
        add("Consumption and investment, ρ = 2% (E3)", f"γ = {gamma:g}", rows)
    e4 = table("e4_predictability_summary")
    for horizon in (1.0, 5.0, 10.0, 20.0):
        rows = select(e4, {HORIZON: horizon, CORRELATION: -0.93})
        add("Predictable returns, correlation −0.93 (E4)", f"{horizon:g}-year horizon", rows)
    return pd.concat(parts, ignore_index=True)


FIGURES: dict[str, Callable] = {
    "e1_gamma_sweep": lambda: F.gamma_sweep(table("e1_gamma_actions"), table("e1_gamma_summary")),
    "e1_parity": lambda: F.parity([table("e1_gamma_actions"), table("e1_market_actions")]),
    "e1_policy_surfaces": lambda: F.policy_surfaces(table("e1_gamma_surfaces"), gamma=2.0),
    "e1_learning_curves": lambda: F.learning_curves(
        table("e1_gamma_curves"), gamma=2.0, optimal=0.75
    ),
    "e2_weights": lambda: F.multi_asset_weights(
        table("e2_short_sale_actions"), table("e2_factor_actions")
    ),
    "e2_dimension": lambda: F.dimension_scaling(table("e2_factor_summary")),
    "e3_consumption_profiles": lambda: F.consumption_profiles(table("e3_consumption_profiles")),
    "e3_exploration_bias": lambda: F.exploration_bias(
        table("e3_consumption_profiles"),
        gamma=2.0,
        rho=0.02,
        corrected=table("e3_consumption_corrected"),
    ),
    "e3_summary": lambda: F.consumption_summary(
        table("e3_consumption_actions"),
        table("e3_consumption_summary"),
        table("e3_consumption_corrected"),
    ),
    "e3_learning_curves": lambda: F.learning_curves(  # gamma = 5, where the agents fail
        select(table("e3_consumption_curves"), {RHO: 0.02}),
        gamma=5.0,
        optimal=0.3,
        optimum_in_legend=True,
    ),
    "e4_hedging_horizon": lambda: F.hedging_vs_horizon(table("e4_predictability_hedging")),
    "e4_hedging_profiles": lambda: F.hedging_profiles(table("e4_predictability_hedging")),
    "e4_policy_slices": lambda: F.policy_slices(table("e4_predictability_hedging")),
    "e4_deviation_surfaces": lambda: F.deviation_surfaces(table("e4_predictability_hedging")),
    "e4_welfare": lambda: F.predictability_losses(
        table("e4_predictability_summary"), table("e4_predictability_references")
    ),
    "e5_learning_curves": lambda: F.sample_efficiency(
        [
            select(table("e1_gamma_curves"), {GAMMA: 2.0}),
            select(table("e2_factor_curves"), {N_ASSETS: 10}),
            select(table("e3_consumption_curves"), CONSUMPTION_TASK),
            select(table("e4_predictability_curves"), PREDICTABILITY_TASK),
        ],
        ["(a) Merton, one asset", "(b) Ten assets", "(c) Consumption", "(d) Predictable returns"],
    ),
    "e5_overview": lambda: F.algorithm_overview(overview()),
    "a1_exploration": lambda: F.exploration_noise(table("a1_exploration_exploration")),
    "a2_gae_lambda": lambda: F.gae_lambda(
        [table("a2_lambda_consumption_exploration"), table("a2_lambda_predictability_summary")],
        [
            select(table("e3_consumption_summary"), CONSUMPTION_TASK),
            select(table("e4_predictability_summary"), PREDICTABILITY_TASK),
        ],
        ["(a) Consumption, γ = 2", "(b) Predictable returns, 10 years"],
    ),
    "a3_training_budget": lambda: F.training_budget(
        [
            select(table("e2_factor_curves"), {N_ASSETS: 10}),
            select(table("e4_predictability_curves"), PREDICTABILITY_TASK),
        ],
        [table("a3_budget_factor_curves"), table("a3_budget_predictability_curves")],
        ["(a) One-factor market, 10 assets", "(b) Predictable returns, 10 years"],
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", default=None, choices=sorted(FIGURES))
    args = parser.parse_args()

    apply_style()
    for name in args.only or FIGURES:
        try:
            fig = FIGURES[name]()
        except FileNotFoundError as missing:
            print(f"skip {name}: missing {missing}")
            continue
        png_dir = PNG_DIR if name in README_FIGURES else None
        paths = save(fig, name, PDF_DIR, png_dir)
        print(f"{name}: " + ", ".join(str(p.relative_to(ROOT)) for p in paths))


if __name__ == "__main__":
    main()
