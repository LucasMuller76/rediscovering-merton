"""Figure builders. Each takes summary tables from ``results/summary`` and returns a Figure."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from merton.benchmarks.closed_form import merton_fraction
from merton.markets.merton import MertonMarket
from merton.markets.presets import default_single_asset
from merton.plotting import style as S

ALGO = "agent.algo"


def _present(frame: pd.DataFrame) -> list[str]:
    available = set(frame[ALGO])
    return [algo for algo in S.ALGORITHMS if algo in available]


def _algo_handles(algos: list[str]) -> list[Line2D]:
    return [
        Line2D(
            [],
            [],
            color=S.COLORS[a],
            marker=S.MARKERS[a],
            ms=4.5,
            mec=S.SURFACE,
            mew=0.7,
            lw=0,
            label=S.LABELS[a],
        )
        for a in algos
    ]


def _theory_handle(label: str, bar: bool = False) -> Line2D:
    if bar:  # a short horizontal tick, as used for per-asset optima
        return Line2D([], [], color=S.INK, marker="_", ms=9, mew=1.4, lw=0, label=label)
    return Line2D([], [], color=S.INK, lw=1.2, label=label)


def _log_gamma_axis(ax, gammas) -> None:
    ax.set_xscale("log")
    ax.set_xticks(gammas)
    ax.xaxis.set_major_formatter(S.PLAIN)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("Relative risk aversion γ")


# --- E1 ------------------------------------------------------------------------------------


def gamma_sweep(actions: pd.DataFrame, summary: pd.DataFrame) -> plt.Figure:
    """(a) learned risky share vs Merton's formula across gamma; (b) welfare loss."""
    market = default_single_asset()
    algos = _present(actions)
    gammas = sorted(actions["task.gamma"].unique())
    fig, (ax_pi, ax_loss) = plt.subplots(
        1, 2, figsize=(S.FULL_WIDTH, 2.45), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.3}
    )

    grid = np.geomspace(min(gammas) * 0.9, max(gammas) * 1.12, 200)
    ax_pi.plot(grid, [merton_fraction(market, g)[0] for g in grid], color=S.INK, lw=1.2, zorder=2)
    # The curve decreases, so the upper-right corner is always empty; the leader line
    # meets the curve between the first two gammas, away from the markers.
    anchor = math.sqrt(gammas[0] * gammas[1]) if len(gammas) > 1 else gammas[0]
    ax_pi.annotate(
        "π* = (μ − r) / (γσ²)",
        xy=(anchor, merton_fraction(market, anchor)[0]),
        xytext=(0.97, 0.84),
        textcoords="axes fraction",
        ha="right",
        va="center",
        color=S.INK,
        fontsize=7.5,
        arrowprops={"arrowstyle": "-", "color": S.INK_SECONDARY, "lw": 0.6},
    )

    offsets = np.exp(S.dodge(len(algos), 0.16))
    for algo, factor in zip(algos, offsets, strict=True):
        a = actions[actions[ALGO] == algo].sort_values("task.gamma")
        x = a["task.gamma"] * factor
        S.errorbar(ax_pi, x, a.learned_iqm, a.learned_ci_low, a.learned_ci_high, algo)
        s = summary[summary[ALGO] == algo].sort_values("task.gamma")
        S.errorbar(
            ax_loss,
            s["task.gamma"] * factor,
            s.loss_iqm_bps,
            s.loss_ci_low,
            s.loss_ci_high,
            algo,
            label=False,
        )

    for ax in (ax_pi, ax_loss):
        _log_gamma_axis(ax, gammas)
    ax_pi.set_ylim(0, None)
    ax_pi.set_ylabel("Risky share π")
    ax_pi.set_title("(a) Learned vs. optimal risky share")
    S.loss_axis(ax_loss, top=summary["loss_ci_high"].max())
    ax_loss.set_ylabel("Welfare loss (bps per year)")
    ax_loss.set_title("(b) Certainty-equivalent loss vs. π*")

    handles = [_theory_handle("Merton (1969) closed form"), *_algo_handles(algos)]
    S.figure_legend(fig, handles, [h.get_label() for h in handles])
    return fig


def _single_asset_tasks(action_tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Stack the per-task results of several sweeps.

    Different tasks can share the same pi* (e.g. gamma = 1.5 at mu = 8% and gamma = 2
    at mu = 10% both give pi* = 1), so only *identical* runs are dropped: the task
    gamma = 2, mu = 8%, sigma = 20% appears in two sweeps with bit-identical results.
    """
    columns = [ALGO, "optimal", "learned_iqm", "learned_ci_low", "learned_ci_high"]
    frame = pd.concat([t[columns] for t in action_tables], ignore_index=True)
    return frame.drop_duplicates(subset=[ALGO, "optimal", "learned_iqm"]).sort_values("optimal")


def parity(action_tables: list[pd.DataFrame]) -> plt.Figure:
    """Parity of learned and optimal risky shares, in deviation form.

    Plotted as learned vs optimal, every point of every algorithm falls on the
    diagonal within a marker's width, hiding all but the top layer; the deviation
    from pi*, one small multiple per algorithm, shows the size and sign of the errors.
    """
    frame = _single_asset_tasks(action_tables)
    algos = _present(frame)
    fig, axes = plt.subplots(
        1, len(algos), figsize=(S.FULL_WIDTH, 2.0), sharey=True, gridspec_kw={"wspace": 0.12}
    )
    for ax, algo in zip(np.atleast_1d(axes), algos, strict=True):
        a = frame[frame[ALGO] == algo]
        ax.axhline(0.0, color=S.INK, lw=1.0, zorder=2)
        S.errorbar(
            ax,
            a.optimal,
            a.learned_iqm - a.optimal,
            a.learned_ci_low - a.optimal,
            a.learned_ci_high - a.optimal,
            algo,
            size=3.8,
        )
        ax.set_title(S.LABELS[algo])
        ax.set_xlabel("Optimal π*")
    np.atleast_1d(axes)[0].set_ylabel("Learned − optimal π")
    return fig


def policy_surfaces(
    surfaces: pd.DataFrame, gamma: float, market: MertonMarket | None = None, horizon: float = 1.0
) -> plt.Figure:
    """Learned policy minus pi* over (decision month, log wealth), averaged over seeds.

    The outlined band holds 95% of the wealth paths of the optimal investor; outside
    it the networks extrapolate to states they almost never visit.
    """
    market = market or default_single_asset()
    frame = surfaces[(surfaces["task.gamma"] == gamma) & (surfaces["asset"] == 0)].copy()
    frame["deviation"] = frame["action_mean"] - frame["optimal"]
    algos = _present(frame)
    taus = np.sort(frame["tau"].unique())[::-1]
    n_steps = len(taus)
    log_w = np.sort(frame["log_wealth"].unique())
    months = np.arange(n_steps)

    limit = max(0.05, math.ceil(frame["deviation"].abs().max() * 20) / 20)
    fig, axes = plt.subplots(
        1, len(algos), figsize=(S.FULL_WIDTH, 2.05), sharey=True, gridspec_kw={"wspace": 0.08}
    )
    axes = np.atleast_1d(axes)

    pi_star = merton_fraction(market, gamma)[0]
    excess, var = market.excess_return[0], market.cov[0, 0]
    elapsed = np.linspace(0, (n_steps - 1) / n_steps * horizon, 50)
    mean = (market.r + pi_star * excess - 0.5 * pi_star**2 * var) * elapsed
    half_width = 1.96 * pi_star * math.sqrt(var) * np.sqrt(elapsed)
    band_x = elapsed / horizon * n_steps

    dw = np.diff(log_w).mean()
    x_edges = np.arange(n_steps + 1) - 0.5
    y_edges = np.concatenate([log_w - dw / 2, [log_w[-1] + dw / 2]])
    mesh = None
    for ax, algo in zip(axes, algos, strict=True):
        a = frame[frame[ALGO] == algo]
        grid = a.pivot_table(index="log_wealth", columns="tau", values="deviation")
        grid = grid.loc[log_w, taus].to_numpy()
        mesh = ax.pcolormesh(
            x_edges, y_edges, grid, cmap=S.DIVERGING, vmin=-limit, vmax=limit, shading="flat"
        )
        for sign in (-1, 1):
            ax.plot(band_x, mean + sign * half_width, color=S.INK, lw=0.8)
        ax.set_title(S.LABELS[algo])
        ax.set_xticks(months[::3])
        ax.set_xticklabels([str(m) for m in months[::3]])
        ax.set_xlabel("Decision month")
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    # Label the band once, on the panel whose policy is flat (a neutral background).
    axes[-1].annotate(
        "95% of the optimal\ninvestor's paths",
        xy=(band_x[-1], mean[-1] + half_width[-1]),
        xytext=(-2, 6),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=6.5,
        color=S.INK_SECONDARY,
    )
    axes[0].set_ylabel("log wealth")
    colorbar = fig.colorbar(mesh, ax=axes, fraction=0.025, pad=0.02)
    colorbar.set_label("Learned π − π*")
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(color=S.AXIS, labelcolor=S.INK_SECONDARY)
    return fig


def learning_curves(curves: pd.DataFrame, gamma: float, optimal: float) -> plt.Figure:
    """Welfare loss and learned risky share vs simulated episodes (IQM, 95% CI band)."""
    frame = curves[curves["task.gamma"] == gamma] if "task.gamma" in curves else curves
    algos = _present(frame)
    fig, (ax_loss, ax_pi) = plt.subplots(
        1, 2, figsize=(S.FULL_WIDTH, 2.35), gridspec_kw={"wspace": 0.28}
    )
    for i, algo in enumerate(algos):
        a = frame[frame[ALGO] == algo].sort_values("episodes")
        x = a["episodes"] / 1e6
        # Staggered markers keep coinciding curves (A2C = REINFORCE here) both visible.
        style = {"color": S.COLORS[algo], "marker": S.MARKERS[algo], "markevery": (i, len(algos))}
        style.update(ms=3.5, mec=S.SURFACE, mew=0.6, lw=1.4)
        for ax, metric in ((ax_loss, "welfare_loss_bps"), (ax_pi, "action_0")):
            ax.plot(x, a[f"{metric}_iqm"], **style, zorder=3)
            ax.fill_between(
                x, a[f"{metric}_low"], a[f"{metric}_high"], color=S.COLORS[algo], alpha=0.12, lw=0
            )
    ax_pi.axhline(optimal, color=S.INK, lw=1.0, zorder=2)
    ax_pi.annotate(
        f"π* = {optimal:g}",
        xy=(1.0, optimal),
        xycoords=("axes fraction", "data"),
        xytext=(-2, -9),
        textcoords="offset points",
        ha="right",
        fontsize=7.5,
        color=S.INK,
    )
    S.loss_axis(ax_loss)
    ax_loss.set_ylim(0, None)
    ax_loss.set_ylabel("Welfare loss (bps per year)")
    ax_loss.set_title("(a) Certainty-equivalent loss")
    ax_pi.set_ylabel("Learned risky share π")
    ax_pi.set_title("(b) Risky share")
    for ax in (ax_loss, ax_pi):
        ax.set_xlabel("Simulated episodes (millions)")
        ax.set_xlim(0, None)

    handles = [
        Line2D(
            [], [], color=S.COLORS[a], marker=S.MARKERS[a], ms=3.5, mec=S.SURFACE, label=S.LABELS[a]
        )
        for a in algos
    ]
    S.figure_legend(fig, handles, [h.get_label() for h in handles])
    return fig


# --- E2 ------------------------------------------------------------------------------------


def _weights_panel(ax, frame: pd.DataFrame, algos: list[str]) -> None:
    assets = np.sort(frame["asset"].unique())
    for k in assets:
        optimal = frame.loc[frame["asset"] == k, "optimal"].iloc[0]
        ax.hlines(optimal, k - 0.38, k + 0.38, color=S.INK, lw=1.4, zorder=2)
    offsets = S.dodge(len(algos), 0.5)
    for algo, off in zip(algos, offsets, strict=True):
        a = frame[frame[ALGO] == algo].sort_values("asset")
        S.errorbar(
            ax,
            a["asset"] + off,
            a.learned_iqm,
            a.learned_ci_low,
            a.learned_ci_high,
            algo,
            size=3.8,
            label=False,
        )
    ax.axhline(0.0, color=S.AXIS, lw=0.6, zorder=1)
    ax.set_xticks(assets)
    ax.set_xticklabels([str(k + 1) for k in assets])
    ax.set_xlabel("Asset")
    ax.grid(axis="x", visible=False)


def multi_asset_weights(short_sale: pd.DataFrame, factor: pd.DataFrame, n_assets: int = 10):
    """Per-asset learned weights vs the Merton portfolio."""
    factor = factor[factor["task.market_kwargs.n_assets"] == n_assets]
    algos = _present(factor)
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(S.FULL_WIDTH, 2.45), gridspec_kw={"width_ratios": [1, 2.7], "wspace": 0.22}
    )
    _weights_panel(ax_a, short_sale, algos)
    ax_a.set_xlim(-0.6, 1.6)
    ax_a.set_ylabel("Portfolio weight")
    ax_a.set_title("(a) Correlated pair, ρ = 0.9")
    shorted = short_sale[short_sale["asset"] == 1]
    ax_a.annotate(  # right-aligned to the end of the optimum's bar, above the whole cluster
        "positive premium,\noptimally shorted",
        xy=(1.38, max(shorted["learned_ci_high"].max(), shorted["optimal"].iloc[0])),
        xytext=(0, 8),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=7,
        color=S.INK_SECONDARY,
    )
    _weights_panel(ax_b, factor, algos)
    ax_b.set_xlim(-0.6, n_assets - 0.4)
    ax_b.set_title(f"(b) One-factor market, {n_assets} assets")

    handles = [_theory_handle("Merton portfolio (closed form)", bar=True), *_algo_handles(algos)]
    S.figure_legend(fig, handles, [h.get_label() for h in handles])
    return fig


def dimension_scaling(summary: pd.DataFrame) -> plt.Figure:
    """Welfare loss and policy error as the number of assets grows."""
    key = "task.market_kwargs.n_assets"
    algos = _present(summary)
    sizes = np.sort(summary[key].unique())
    fig, (ax_loss, ax_rmse) = plt.subplots(
        1, 2, figsize=(S.FULL_WIDTH, 2.3), gridspec_kw={"wspace": 0.3}
    )
    offsets = S.dodge(len(algos), 0.5)
    for algo, off in zip(algos, offsets, strict=True):
        s = summary[summary[ALGO] == algo].sort_values(key)
        x = s[key] + off
        for ax, prefix in ((ax_loss, "loss"), (ax_rmse, "rmse")):
            point = s["loss_iqm_bps"] if prefix == "loss" else s["rmse_iqm"]
            ax.plot(x, point, color=S.COLORS[algo], lw=1.0, zorder=2)
            S.errorbar(
                ax, x, point, s[f"{prefix}_ci_low"], s[f"{prefix}_ci_high"], algo, label=False
            )
    S.loss_axis(ax_loss, top=summary["loss_ci_high"].max())
    ax_loss.set_ylabel("Welfare loss (bps per year)")
    ax_loss.set_title("(a) Certainty-equivalent loss")
    ax_rmse.set_ylim(0, None)
    ax_rmse.set_ylabel("Policy RMSE ‖π − π*‖")
    ax_rmse.set_title("(b) Distance to the Merton portfolio")
    for ax in (ax_loss, ax_rmse):
        ax.set_xticks(sizes)
        ax.set_xlabel("Number of risky assets")
    handles = _algo_handles(algos)
    S.figure_legend(fig, handles, [h.get_label() for h in handles])
    return fig
