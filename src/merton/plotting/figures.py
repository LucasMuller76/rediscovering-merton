"""Figure builders. Each takes summary tables from ``results/summary`` and returns a Figure."""

from __future__ import annotations

import itertools
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MaxNLocator

from merton.benchmarks.closed_form import merton_fraction
from merton.markets.merton import MertonMarket
from merton.markets.presets import default_single_asset
from merton.plotting import style as S

ALGO = "agent.algo"
# One line style per benchmark strategy, the same in every figure.
DASHED, DOTTED, DASHDOT = (0, (3.5, 1.8)), (0, (1.0, 1.6)), (0, (4.0, 1.5, 1.0, 1.5))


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


def _line_handles(algos: list[str]) -> list[Line2D]:
    """Legend entries for algorithms drawn as lines with markers."""
    return [
        Line2D(
            [], [], color=S.COLORS[a], marker=S.MARKERS[a], ms=3.5, mec=S.SURFACE, label=S.LABELS[a]
        )
        for a in algos
    ]


def _theory_handle(label: str, bar: bool = False) -> Line2D:
    if bar:  # a short horizontal tick, as used for per-asset optima
        return Line2D([], [], color=S.INK, marker="_", ms=9, mew=1.4, lw=0, label=label)
    return Line2D([], [], color=S.INK, lw=1.2, label=label)


def _strategy_handle(label: str, ls) -> Line2D:
    return Line2D([], [], color=S.INK, lw=1.0, ls=ls, label=label)


def _hollow_handle(label: str, algo: str | None = None) -> Line2D:
    """Legend entry for the hollow rings that show part of a loss (see _loss_and_part)."""
    color = S.COLORS[algo] if algo else S.INK_SECONDARY
    marker = S.MARKERS[algo] if algo else "o"
    return Line2D(
        [], [], color=color, marker=marker, ms=RING, mfc=S.SURFACE, mew=1.0, lw=0, label=label
    )


def _groups(ax, values, label: str) -> None:
    """Equally spaced groups along x, one per value, labeled with the value."""
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels([f"{v:g}" for v in values])
    ax.set_xlim(-0.6, len(values) - 0.4)
    ax.grid(False, axis="x")
    ax.set_xlabel(label)


def _log_gamma_axis(ax, gammas) -> None:
    ax.set_xscale("log")
    ax.set_xticks(gammas)
    ax.xaxis.set_major_formatter(S.PLAIN)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("Relative risk aversion γ")


# --- E1 ------------------------------------------------------------------------------------


def _risky_share_vs_gamma(
    ax, actions: pd.DataFrame, algos: list[str], market: MertonMarket, *, annotate: bool = True
) -> None:
    """Merton's pi* as a curve over gamma, with each algorithm's learned share (IQM, 95% CI)."""
    gammas = sorted(actions["task.gamma"].unique())
    grid = np.geomspace(min(gammas) * 0.9, max(gammas) * 1.12, 200)
    ax.plot(grid, [merton_fraction(market, g)[0] for g in grid], color=S.INK, lw=1.2, zorder=2)
    if annotate:
        # The curve decreases, so the upper-right corner is always empty; the leader line
        # meets the curve between the first two gammas, away from the markers.
        anchor = math.sqrt(gammas[0] * gammas[1]) if len(gammas) > 1 else gammas[0]
        ax.annotate(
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
        S.errorbar(ax, x, a.learned_iqm, a.learned_ci_low, a.learned_ci_high, algo)
    _log_gamma_axis(ax, gammas)
    ax.set_ylim(0, None)


def gamma_sweep(actions: pd.DataFrame, summary: pd.DataFrame) -> plt.Figure:
    """(a) learned risky share vs Merton's formula across gamma; (b) welfare loss."""
    algos = _present(actions)
    gammas = sorted(actions["task.gamma"].unique())
    fig, (ax_pi, ax_loss) = plt.subplots(
        1, 2, figsize=(S.FULL_WIDTH, 2.45), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.3}
    )
    _risky_share_vs_gamma(ax_pi, actions, algos, default_single_asset())

    offsets = np.exp(S.dodge(len(algos), 0.16))
    for algo, factor in zip(algos, offsets, strict=True):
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

    _log_gamma_axis(ax_loss, gammas)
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


def learning_curves(
    curves: pd.DataFrame, gamma: float, optimal: float, *, optimum_in_legend: bool = False
) -> plt.Figure:
    """Welfare loss and learned risky share vs simulated episodes (IQM, 95% CI band).

    The optimal share is labeled on its line, or in the legend when the curves crowd it.
    """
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
    if not optimum_in_legend:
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
    if optimum_in_legend:
        handles.insert(0, Line2D([], [], color=S.INK, lw=1.0, label=f"Merton π* = {optimal:g}"))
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


# --- E3 ------------------------------------------------------------------------------------

GAMMA, RHO = "task.gamma", "task.rho"


def _task_rows(frame: pd.DataFrame, gamma: float, rho: float) -> pd.DataFrame:
    return frame[np.isclose(frame[GAMMA], gamma) & np.isclose(frame[RHO], rho)]


def _consumption_axis(ax) -> None:
    """Percent per year on a log scale, so a constant factor is a constant gap."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(S.PLAIN)
    ax.yaxis.set_minor_locator(plt.NullLocator())


def _years_axis(ax, horizon: float) -> None:
    ax.set_xlim(0, horizon)
    ax.set_xticks(np.linspace(0, horizon, 6))
    ax.xaxis.set_major_formatter(S.PLAIN)


def _profile(
    ax,
    rows: pd.DataFrame,
    column: str,
    algo: str,
    *,
    index=0,
    n_series=1,
    scale=100.0,
    x: str = "time",
    **style,
):
    """IQM over seeds of a profile over time (by default in %), with its 95% CI band."""
    x = rows[x]
    line = {"color": S.COLORS[algo], "lw": 1.3, "zorder": 3}
    if style.pop("markers", True):  # staggered, so coinciding paths stay distinguishable
        every = 2 * n_series
        line.update(marker=S.MARKERS[algo], markevery=(2 * index, every), ms=3.5)
        line.update(mec=S.SURFACE, mew=0.6)
    line.update(style)
    ax.plot(x, scale * rows[f"{column}_iqm"], **line)
    low, high = (scale * rows[f"{column}_{bound}"] for bound in ("low", "high"))
    ax.fill_between(x, low, high, color=S.COLORS[algo], alpha=0.12, lw=0, zorder=1)


def _optimum(ax, rows: pd.DataFrame) -> None:
    """The exact optimum; every algorithm's rows carry the same values."""
    first = rows[rows[ALGO] == rows[ALGO].iloc[0]].sort_values("step")
    ax.plot(first["time"], 100 * first["optimal"], color=S.INK, lw=1.1, zorder=5)


def consumption_profiles(profiles: pd.DataFrame, horizon: float = 10.0) -> plt.Figure:
    """Learned vs optimal consumption over the horizon, one panel per (gamma, rho).

    The learned paths are those of the deterministic policies (the mean action), as
    evaluated, at the states visited by the optimal investor.
    """
    frame = profiles[profiles["quantity"] == "consumption"]
    algos = _present(frame)
    gammas, rhos = np.sort(frame[GAMMA].unique()), np.sort(frame[RHO].unique())
    fig, axes = plt.subplots(
        len(rhos),
        len(gammas),
        figsize=(S.FULL_WIDTH, 0.4 + 1.85 * len(rhos)),
        sharex=True,
        sharey=True,
        squeeze=False,
        gridspec_kw={"wspace": 0.08, "hspace": 0.32},
    )
    for (row, rho), (col, gamma) in itertools.product(enumerate(rhos), enumerate(gammas)):
        ax, rows = axes[row, col], _task_rows(frame, gamma, rho)
        for i, algo in enumerate(algos):
            a = rows[rows[ALGO] == algo].sort_values("step")
            _profile(ax, a, "learned", algo, index=i, n_series=len(algos))
        _optimum(ax, rows)
        ax.set_title(f"γ = {gamma:g}, ρ = {100 * rho:g}%")
        _consumption_axis(ax)
        _years_axis(ax, horizon)
        if row == len(rhos) - 1:
            ax.set_xlabel("Years")
        if col == 0:
            ax.set_ylabel("Consumption (% of wealth/yr)")

    handles = [_theory_handle("Optimum (exact)"), *_line_handles(algos)]
    S.figure_legend(fig, handles, [h.get_label() for h in handles], y=S.legend_y(fig))
    return fig


def exploration_bias(
    profiles: pd.DataFrame,
    gamma: float,
    rho: float,
    corrected: pd.DataFrame | None = None,
    horizon: float = 10.0,
) -> plt.Figure:
    """Consumption of the deterministic policy vs the mean consumption of the stochastic one.

    The consumption action u enters as exp(u): with exploration noise of std s the
    stochastic policy consumes exp(u + s^2 / 2) / T on average, but its mean action
    only the median, exp(u) / T, a factor e^{-s^2 / 2} less at every date. The dotted
    line is the best response to the policy's own noise (exact, see
    :mod:`merton.benchmarks.exploration`): the mean action that maximizes the expected
    utility of the noisy policy, which is what policy gradient optimizes. Only agents
    trained with sampled actions are shown; given the corrected-loss table, each
    panel's title reports the learned s (IQM over seeds).
    """
    frame = _task_rows(profiles[profiles["quantity"] == "consumption"], gamma, rho)
    algos = [a for a in _present(frame) if a != "pathwise"]
    stds = {}
    if corrected is not None:
        rows = _task_rows(corrected, gamma, rho)
        stds = dict(zip(rows[ALGO], rows["consumption_std_iqm"], strict=True))
    fig, axes = plt.subplots(
        1,
        len(algos),
        figsize=(S.FULL_WIDTH, 2.1),
        sharey=True,
        squeeze=False,
        gridspec_kw={"wspace": 0.08},
    )
    for ax, algo in zip(axes[0], algos, strict=True):
        a = frame[frame[ALGO] == algo].sort_values("step")
        _profile(ax, a, "stochastic_mean", algo, markers=False, ls=DASHED)
        _profile(ax, a, "learned", algo, markevery=(0, 4))
        ax.plot(a["time"], 100 * a["best_response_iqm"], color=S.INK, lw=1.1, ls=DOTTED, zorder=4)
        _optimum(ax, a)
        title = S.LABELS[algo]
        if algo in stds:
            title += f"  (s = {stds[algo]:.2f})"
        ax.set_title(title)
        _consumption_axis(ax)
        _years_axis(ax, horizon)
        ax.set_xlabel("Years")
    axes[0, 0].set_ylabel("Consumption (% of wealth/yr)")

    handles = [
        _theory_handle("Optimum (exact)"),
        _strategy_handle("Best response to the noise (exact)", DOTTED),
        Line2D([], [], color=S.INK_SECONDARY, lw=1.3, label="Mean action, as evaluated"),
        Line2D(
            [], [], color=S.INK_SECONDARY, lw=1.3, ls=DASHED, label="Stochastic policy, on average"
        ),
    ]
    S.figure_legend(fig, handles, [h.get_label() for h in handles], ncol=2, y=S.legend_y(fig))
    return fig


def consumption_summary(
    actions: pd.DataFrame,
    summary: pd.DataFrame,
    corrected: pd.DataFrame,
    market: MertonMarket | None = None,
) -> plt.Figure:
    """Per discount rate: (left) learned vs optimal risky share; (right) welfare loss.

    Filled markers: the policies as trained (mean action). Open markers: the same
    policies with the mean-corrected consumption of :func:`exploration_bias`.
    """
    market = market or default_single_asset()
    algos = _present(summary)
    gammas, rhos = sorted(summary[GAMMA].unique()), np.sort(summary[RHO].unique())
    fig, axes = plt.subplots(
        len(rhos),
        2,
        figsize=(S.FULL_WIDTH, 0.45 + 2.0 * len(rhos)),
        sharex=True,
        squeeze=False,
        gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.3, "hspace": 0.38},
    )
    top = max(summary["loss_ci_high"].max(), summary["loss_iqm_bps"].max())
    offsets = np.exp(S.dodge(len(algos), 0.18))
    letters = iter("abcdefgh")
    for row, rho in enumerate(rhos):
        ax_pi, ax_loss = axes[row]
        at_rho = actions[np.isclose(actions[RHO], rho) & (actions["asset"] == 0)]
        _risky_share_vs_gamma(ax_pi, at_rho, algos, market, annotate=row == 0)
        ax_pi.set_ylabel("Risky share π")
        ax_pi.set_title(f"({next(letters)}) Risky share, ρ = {100 * rho:g}%")

        for algo, factor in zip(algos, offsets, strict=True):
            s = summary[(summary[ALGO] == algo) & np.isclose(summary[RHO], rho)]
            s = s.sort_values(GAMMA)
            x = s[GAMMA] * factor
            S.errorbar(ax_loss, x, s.loss_iqm_bps, s.loss_ci_low, s.loss_ci_high, algo, label=False)
            c = corrected[(corrected[ALGO] == algo) & np.isclose(corrected[RHO], rho)]
            if c.empty:  # agents evaluated as trained (pathwise) have nothing to correct
                continue
            both = s.merge(c, on=GAMMA, suffixes=("", "_corrected"))
            x = both[GAMMA] * factor
            ax_loss.vlines(
                x,
                both.loss_iqm_bps_corrected,
                both.loss_iqm_bps,
                color=S.COLORS[algo],
                lw=0.6,
                alpha=0.6,
                zorder=2,
            )
            S.errorbar(
                ax_loss,
                x,
                both.loss_iqm_bps_corrected,
                both.loss_ci_low_corrected,
                both.loss_ci_high_corrected,
                algo,
                label=False,
                hollow=True,
            )
        S.loss_axis(ax_loss, top=top)
        _log_gamma_axis(ax_loss, gammas)
        ax_loss.set_ylabel("Welfare loss (bps per year)")
        ax_loss.set_title(f"({next(letters)}) Certainty-equivalent loss, ρ = {100 * rho:g}%")
    for ax in axes[:-1].ravel():
        ax.set_xlabel("")

    _label_dumbbell(axes[0, 1], summary, corrected, algos, offsets, rhos[0])

    handles = [_theory_handle("Merton π* (closed form)"), *_algo_handles(algos)]
    S.figure_legend(fig, handles, [h.get_label() for h in handles], y=S.legend_y(fig))
    return fig


def _label_dumbbell(ax, summary, corrected, algos, offsets, rho: float) -> None:
    """Name the two ends of one pair directly: the last corrected algorithm, middle gamma."""
    labelled = [a for a in algos if a in set(corrected[ALGO])]
    if not labelled:
        return
    algo = labelled[-1]
    factor = offsets[algos.index(algo)]
    gammas = sorted(summary[GAMMA].unique())
    gamma = gammas[len(gammas) // 2]
    ends = {
        "as trained": summary[(summary[ALGO] == algo) & np.isclose(summary[GAMMA], gamma)],
        "mean-corrected": corrected[
            (corrected[ALGO] == algo) & np.isclose(corrected[GAMMA], gamma)
        ],
    }
    for text, rows in ends.items():
        rows = rows[np.isclose(rows[RHO], rho)]
        if rows.empty:
            continue
        ax.annotate(
            text,
            xy=(gamma * factor, rows["loss_iqm_bps"].iloc[0]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=6.5,
            color=S.INK_SECONDARY,
        )


# --- E4 ------------------------------------------------------------------------------------

HORIZON, CORRELATION = "task.horizon", "task.market_kwargs.correlation"


def _minus(value: float) -> str:
    """A number with a typographic minus sign."""
    return f"{value:g}".replace("-", "\N{MINUS SIGN}")


def _correlation_title(correlation: float) -> str:
    if correlation == 0:
        return "No correlation"
    return f"Correlation {_minus(correlation)}"


def _correlations(frame: pd.DataFrame) -> list[float]:
    """From no correlation to the most negative one."""
    return sorted(frame[CORRELATION].unique(), reverse=True)


def _one_copy(rows: pd.DataFrame) -> pd.DataFrame:
    """The theory columns repeat for every algorithm: keep the first algorithm's rows."""
    return rows[rows[ALGO] == rows[ALGO].iloc[0]]


# Horizons are drawn as equally spaced groups (see _groups): the algorithms' markers
# spread over GROUP_WIDTH (in group units), wide enough that A2C and REINFORCE, which
# often coincide, stay side by side; each benchmark is a segment across its group.
GROUP_WIDTH, SEGMENT_HALF_WIDTH = 0.6, 0.42


def _benchmark_segments(ax, values, ls="-", lw=1.0) -> None:
    """One horizontal segment per horizon group, behind the markers."""
    x = np.arange(len(values))
    left, right = x - SEGMENT_HALF_WIDTH, x + SEGMENT_HALF_WIDTH
    ax.hlines(values, left, right, colors=S.INK, linestyles=ls, lw=lw, zorder=2)


def _panels(n: int, height: float, wspace: float = 0.08) -> tuple[plt.Figure, np.ndarray]:
    fig, axes = plt.subplots(
        1,
        n,
        figsize=(S.FULL_WIDTH, height),
        sharey=True,
        squeeze=False,
        gridspec_kw={"wspace": wspace},
    )
    return fig, axes[0]


def hedging_vs_horizon(hedging: pd.DataFrame) -> plt.Figure:
    """Hedging demand at the start of the horizon and the long-run Sharpe ratio, vs the horizon.

    Hedging demand is a risky weight minus the myopic weight (the one-period optimum),
    learned (IQM and 95% CI over seeds) or optimal. One panel per correlation between
    stock returns and Sharpe-ratio shocks.
    """
    start = hedging[(hedging["step"] == 0) & np.isclose(hedging["z"], 0.0)]
    algos, correlations = _present(start), _correlations(start)
    horizons = np.sort(start[HORIZON].unique())
    fig, axes = _panels(len(correlations), 2.25)
    offsets = S.dodge(len(algos), GROUP_WIDTH)
    for ax, correlation in zip(axes, correlations, strict=True):
        rows = start[np.isclose(start[CORRELATION], correlation)]
        theory = _one_copy(rows).set_index(HORIZON).loc[horizons]
        ax.axhline(0.0, color=S.AXIS, lw=0.6, zorder=1)
        _benchmark_segments(ax, theory["optimal"] - theory["myopic"], lw=1.1)
        continuous = theory["continuous"] - theory["continuous_myopic"]
        _benchmark_segments(ax, continuous, ls=DASHED)
        for algo, offset in zip(algos, offsets, strict=True):
            a = rows[rows[ALGO] == algo].set_index(HORIZON).loc[horizons]
            x = np.arange(len(horizons)) + offset
            S.errorbar(ax, x, a.hedging_iqm, a.hedging_low, a.hedging_high, algo, label=False)
        _groups(ax, horizons, "Horizon (years)")
        ax.set_title(_correlation_title(correlation))
    axes[0].set_ylabel("Hedging demand at t = 0")

    handles = [
        _theory_handle("Optimum, quarterly decisions (exact)"),
        _strategy_handle("Kim and Omberg (1996), continuous time", DASHED),
        *_algo_handles(algos),
    ]
    S.figure_legend(fig, handles, [h.get_label() for h in handles], ncol=3, y=S.legend_y(fig))
    return fig


def hedging_profiles(hedging: pd.DataFrame, correlation: float = -0.93) -> plt.Figure:
    """Hedging demand at the long-run Sharpe ratio over the investment period, per horizon."""
    rows = hedging[np.isclose(hedging["z"], 0.0) & np.isclose(hedging[CORRELATION], correlation)]
    algos, horizons = _present(rows), sorted(rows[HORIZON].unique())
    fig, axes = _panels(len(horizons), 2.1, wspace=0.16)  # room between the year labels
    for ax, horizon in zip(axes, horizons, strict=True):
        at = rows[np.isclose(rows[HORIZON], horizon)]
        ax.axhline(0.0, color=S.AXIS, lw=0.6, zorder=1)
        for i, algo in enumerate(algos):
            a = at[at[ALGO] == algo].sort_values("step")
            _profile(ax, a, "hedging", algo, index=i, n_series=len(algos), scale=1.0)
        theory = _one_copy(at).sort_values("step")
        ax.plot(theory["time"], theory["optimal"] - theory["myopic"], color=S.INK, lw=1.1, zorder=5)
        ax.set_xlim(0, horizon)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        ax.xaxis.set_major_formatter(S.PLAIN)
        ax.set_title(f"{horizon:g}-year horizon")
        ax.set_xlabel("Years")
    axes[0].set_ylabel("Hedging demand")

    handles = [_theory_handle("Optimum (exact)"), *_line_handles(algos)]
    S.figure_legend(fig, handles, [h.get_label() for h in handles], y=S.legend_y(fig))
    return fig


def policy_slices(hedging: pd.DataFrame, correlation: float = -0.93, step: int = 0) -> plt.Figure:
    """Learned vs optimal and myopic risky weight across Sharpe ratios at one date, per horizon.

    The learned weights are lines (IQM over seeds, 95% CI band) through the evaluated
    Sharpe ratios, with staggered markers: offsetting them sideways instead would
    misplace them against the steep optimal line.
    """
    rows = hedging[(hedging["step"] == step) & np.isclose(hedging[CORRELATION], correlation)]
    algos, horizons = _present(rows), sorted(rows[HORIZON].unique())
    fig, axes = _panels(len(horizons), 2.3)
    for ax, horizon in zip(axes, horizons, strict=True):
        at = rows[np.isclose(rows[HORIZON], horizon)]
        theory = _one_copy(at).sort_values("z")
        ax.plot(theory["x"], theory["myopic"], color=S.INK, lw=1.0, ls=DOTTED, zorder=4)
        ax.plot(theory["x"], theory["optimal"], color=S.INK, lw=1.1, zorder=4)
        for i, algo in enumerate(algos):
            a = at[at[ALGO] == algo].sort_values("z")
            every = (i, len(algos))
            _profile(ax, a, "learned", algo, scale=1.0, x="x", lw=1.1, markevery=every)
        ax.set_title(f"{horizon:g}-year horizon")
        ax.set_xlabel("Sharpe ratio X")
    axes[0].set_ylabel("Risky weight π")

    handles = [
        _theory_handle("Optimum (exact)"),
        _strategy_handle("Myopic", DOTTED),
        *_line_handles(algos),
    ]
    S.figure_legend(fig, handles, [h.get_label() for h in handles], y=S.legend_y(fig))
    return fig


def _cell_edges(centers: np.ndarray) -> np.ndarray:
    """Edges of the cells around sorted centers, halfway between neighbors."""
    inner = 0.5 * (centers[1:] + centers[:-1])
    first = centers[0] - (inner[0] - centers[0])
    last = centers[-1] + (centers[-1] - inner[-1])
    return np.concatenate([[first], inner, [last]])


def deviation_surfaces(
    hedging: pd.DataFrame, correlation: float = -0.93, horizon: float = 20.0
) -> plt.Figure:
    """Learned minus optimal risky weight over (date, Sharpe ratio), IQM over seeds.

    The Sharpe ratio is measured in stationary standard deviations from its long-run
    mean: about 95% of the states the investor visits lie within 2 of them.
    """
    at = np.isclose(hedging[CORRELATION], correlation) & np.isclose(hedging[HORIZON], horizon)
    frame = hedging[at].assign(deviation=lambda f: f["learned_iqm"] - f["optimal"])
    algos = _present(frame)
    times, zs = np.sort(frame["time"].unique()), np.sort(frame["z"].unique())
    limit = max(0.1, math.ceil(frame["deviation"].abs().max() * 10) / 10)
    fig, axes = plt.subplots(
        1, len(algos), figsize=(S.FULL_WIDTH, 2.05), sharey=True, gridspec_kw={"wspace": 0.08}
    )
    axes = np.atleast_1d(axes)
    mesh = None
    for ax, algo in zip(axes, algos, strict=True):
        a = frame[frame[ALGO] == algo]
        grid = a.pivot_table(index="z", columns="time", values="deviation").loc[zs, times]
        mesh = ax.pcolormesh(
            _cell_edges(times),
            _cell_edges(zs),
            grid.to_numpy(),
            cmap=S.DIVERGING,
            vmin=-limit,
            vmax=limit,
            shading="flat",
        )
        ax.set_title(S.LABELS[algo])
        ax.set_xlim(0, horizon)
        locator = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10], prune="upper")  # panels abut
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(S.PLAIN)
        ax.set_xlabel("Years")
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_yticks([-2, -1, 0, 1, 2])
    axes[0].yaxis.set_major_formatter(S.PLAIN)
    axes[0].set_ylabel("Sharpe ratio (sd from mean)")
    colorbar = fig.colorbar(mesh, ax=axes, fraction=0.025, pad=0.02)
    colorbar.set_label("Learned π − optimal π")
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(color=S.AXIS, labelcolor=S.INK_SECONDARY)
    return fig


def predictability_losses(summary: pd.DataFrame, references: pd.DataFrame) -> plt.Figure:
    """Welfare loss vs the horizon, next to that of the myopic and the unconditional investor.

    The myopic investor times the market but does not hedge; the unconditional one
    holds the myopic weight at the long-run Sharpe ratio, ignoring predictability.
    """
    algos, correlations = _present(summary), _correlations(summary)
    horizons = np.sort(summary[HORIZON].unique())
    fig, axes = _panels(len(correlations), 2.35)
    top = max(summary["loss_ci_high"].max(), references["loss_bps"].max())
    offsets = S.dodge(len(algos), GROUP_WIDTH)
    styles = {"unconditional": DASHDOT, "myopic": DOTTED}
    for ax, correlation in zip(axes, correlations, strict=True):
        refs = references[np.isclose(references[CORRELATION], correlation)]
        for name, ls in styles.items():
            r = refs[refs["reference"] == name].set_index(HORIZON).loc[horizons]
            _benchmark_segments(ax, r["loss_bps"], ls=ls)
        at = summary[np.isclose(summary[CORRELATION], correlation)]
        for algo, offset in zip(algos, offsets, strict=True):
            s = at[at[ALGO] == algo].set_index(HORIZON).loc[horizons]
            x = np.arange(len(horizons)) + offset
            S.errorbar(ax, x, s.loss_iqm_bps, s.loss_ci_low, s.loss_ci_high, algo, label=False)
        S.loss_axis(ax, top=top)
        _groups(ax, horizons, "Horizon (years)")
        ax.set_title(_correlation_title(correlation))
    axes[0].set_ylabel("Welfare loss (bps per year)")

    handles = [
        _strategy_handle("Unconditional investor", DASHDOT),
        _strategy_handle("Myopic investor", DOTTED),
        *_algo_handles(algos),
    ]
    S.figure_legend(fig, handles, [h.get_label() for h in handles], ncol=3, y=S.legend_y(fig))
    return fig


# --- Ablations (A1-A3) and E5 --------------------------------------------------------------

INIT_STD, GAE_LAMBDA = "agent.init_std", "agent.gae_lambda"
LOSS_LABEL = "Welfare loss (bps per year)"
RING = 6.5  # marker size of the hollow rings around a filled marker


def _loss_and_part(ax, x, rows: pd.DataFrame, algo: str, part: str = "exploration") -> None:
    """The loss (filled marker) and the part of it due to ``part`` (a hollow ring), joined.

    The ring is the larger of the two and lies behind, so a loss due entirely to
    ``part`` reads as a filled marker inside its ring.
    """
    ax.vlines(
        x,
        rows[f"{part}_iqm_bps"],
        rows["loss_iqm_bps"],
        color=S.COLORS[algo],
        lw=0.6,
        alpha=0.6,
        zorder=2,
    )
    S.errorbar(
        ax,
        x,
        rows[f"{part}_iqm_bps"],
        rows[f"{part}_ci_low"],
        rows[f"{part}_ci_high"],
        algo,
        label=False,
        hollow=True,
        size=RING,
    )
    S.errorbar(
        ax,
        x,
        rows.loss_iqm_bps,
        rows.loss_ci_low,
        rows.loss_ci_high,
        algo,
        label=False,
        size=4.0,
        zorder=4,
    )


def exploration_noise(exploration: pd.DataFrame) -> plt.Figure:
    """Welfare loss vs the initial exploration noise, and the part of it the noise explains.

    Filled markers: the learned policies, as evaluated (IQM and 95% CI over seeds).
    Hollow markers: the loss of the exact best response to each policy's final noise,
    where exploration alone would lead policy gradient. One panel per gamma.
    """
    algos = _present(exploration)
    gammas = np.sort(exploration[GAMMA].unique())
    stds = np.sort(exploration[INIT_STD].unique())
    fig, axes = _panels(len(gammas), 2.3)
    top = exploration[["loss_ci_high", "exploration_ci_high"]].to_numpy().max()
    offsets = S.dodge(len(algos), 0.3)
    for ax, gamma in zip(axes, gammas, strict=True):
        at = exploration[np.isclose(exploration[GAMMA], gamma)]
        for algo, offset in zip(algos, offsets, strict=True):
            rows = at[at[ALGO] == algo].set_index(INIT_STD).loc[stds]
            _loss_and_part(ax, np.arange(len(stds)) + offset, rows, algo)
        S.loss_axis(ax, top=top)
        _groups(ax, stds, "Initial exploration std")
        ax.set_title(f"γ = {gamma:g}")
    axes[0].set_ylabel(LOSS_LABEL)

    handles = [*_algo_handles(algos), _hollow_handle("Due to the noise alone (exact)")]
    S.figure_legend(fig, handles, [h.get_label() for h in handles], y=S.legend_y(fig))
    return fig


def _reference_line(ax, rows: pd.DataFrame, algo: str) -> None:
    """Another algorithm's loss on the same task, across the panel, with its 95% CI band."""
    ax.axhline(rows["loss_iqm_bps"].iloc[0], color=S.COLORS[algo], lw=1.0, zorder=2)
    low, high = rows["loss_ci_low"].iloc[0], rows["loss_ci_high"].iloc[0]
    ax.axhspan(low, high, color=S.COLORS[algo], alpha=0.12, lw=0, zorder=1)


def gae_lambda(
    sweeps: list[pd.DataFrame], references: list[pd.DataFrame], titles: list[str]
) -> plt.Figure:
    """A2C's welfare loss vs its GAE lambda, against the other algorithms on the same task.

    One panel per task: A2C over lambda (IQM and 95% CI over seeds), and as horizontal
    lines the losses of the algorithms in ``references`` (rows of the main experiment
    on that task). With lambda = 1, A2C's advantage is REINFORCE's. Where a sweep
    carries the exploration split, hollow markers show the part due to the noise.
    """
    algo = "a2c"
    others = [a for a in _present(pd.concat(references)) if a not in (algo, "pathwise")]
    fig, axes = plt.subplots(
        1, len(sweeps), figsize=(S.FULL_WIDTH, 2.3), squeeze=False, gridspec_kw={"wspace": 0.25}
    )
    split = False
    for ax, sweep, reference, title in zip(axes[0], sweeps, references, titles, strict=True):
        lambdas = np.sort(sweep[GAE_LAMBDA].unique())
        rows = sweep[sweep[ALGO] == algo].set_index(GAE_LAMBDA).loc[lambdas]
        x = np.arange(len(lambdas))
        for other in others:
            _reference_line(ax, reference[reference[ALGO] == other], other)
        if "exploration_iqm_bps" in rows:
            split = True
            _loss_and_part(ax, x, rows, algo)
        else:
            S.errorbar(ax, x, rows.loss_iqm_bps, rows.loss_ci_low, rows.loss_ci_high, algo)
        ax.set_ylim(0, None)
        _groups(ax, lambdas, "GAE λ")
        ax.set_title(title)
    axes[0, 0].set_ylabel(LOSS_LABEL)

    handles = _algo_handles([algo])
    handles += [Line2D([], [], color=S.COLORS[a], lw=1.0, label=S.LABELS[a]) for a in others]
    if split:
        handles.append(_hollow_handle("A2C, due to the noise alone (exact)", algo))
    S.figure_legend(fig, handles, [h.get_label() for h in handles], y=S.legend_y(fig))
    return fig


def _curve(ax, rows: pd.DataFrame, algo: str, index: int = 0, n_series: int = 1, **style):
    """Welfare loss vs simulated episodes: IQM over seeds with its 95% CI band.

    About six markers per curve, staggered across the ``n_series`` curves of a panel.
    """
    rows = rows.sort_values("episodes")
    x = rows["episodes"] / 1e6
    line = {"color": S.COLORS[algo], "lw": 1.3, "zorder": 3}
    if style.pop("markers", True):
        step = max(n_series, round(len(rows) / 6))
        line.update(marker=S.MARKERS[algo], markevery=(index * step // n_series, step))
        line.update(ms=3.5, mec=S.SURFACE, mew=0.6)
    line.update(style)
    ax.plot(x, rows["welfare_loss_bps_iqm"], **line)
    low, high = rows["welfare_loss_bps_low"], rows["welfare_loss_bps_high"]
    ax.fill_between(x, low, high, color=S.COLORS[algo], alpha=0.12, lw=0, zorder=1)


def _episodes_axis(ax) -> None:
    ax.set_xlim(0, None)
    ax.xaxis.set_major_formatter(S.PLAIN)
    ax.set_xlabel("Episodes (millions)")


def training_budget(
    base: list[pd.DataFrame], longer: list[pd.DataFrame], titles: list[str]
) -> plt.Figure:
    """Learning curves at the standard training budget and at four times as many iterations.

    One panel per task, for the algorithms of the longer runs. Each run anneals its
    learning rate over its own length, so the two curves differ from the start.
    """
    algos = _present(pd.concat(longer))
    fig, axes = plt.subplots(
        1,
        len(base),
        figsize=(S.FULL_WIDTH, 2.3),
        sharey=True,
        squeeze=False,
        gridspec_kw={"wspace": 0.12},
    )
    top = 0.0
    for ax, short, long, title in zip(axes[0], base, longer, titles, strict=True):
        for i, algo in enumerate(algos):
            _curve(ax, short[short[ALGO] == algo], algo, markers=False, ls=DASHED, lw=1.1)
            _curve(ax, long[long[ALGO] == algo], algo, index=i, n_series=len(algos))
            for frame in (short, long):
                top = max(top, frame.loc[frame[ALGO] == algo, "welfare_loss_bps_high"].max())
        _episodes_axis(ax)
        ax.set_title(title)
    S.loss_axis(axes[0, 0], top=top)
    axes[0, 0].set_ylabel(LOSS_LABEL)

    handles = [
        *_line_handles(algos),
        Line2D([], [], color=S.INK_SECONDARY, lw=1.3, label="4× the iterations"),
        Line2D([], [], color=S.INK_SECONDARY, lw=1.1, ls=DASHED, label="Standard budget"),
    ]
    S.figure_legend(fig, handles, [h.get_label() for h in handles], y=S.legend_y(fig))
    return fig


def sample_efficiency(curves: list[pd.DataFrame], titles: list[str]) -> plt.Figure:
    """Welfare loss vs simulated episodes on one task per problem (IQM, 95% CI band)."""
    algos = _present(pd.concat(curves))
    fig, axes = plt.subplots(
        1,
        len(curves),
        figsize=(S.FULL_WIDTH, 2.2),
        sharey=True,
        squeeze=False,
        gridspec_kw={"wspace": 0.1},
    )
    for ax, frame, title in zip(axes[0], curves, titles, strict=True):
        for i, algo in enumerate(algos):
            _curve(ax, frame[frame[ALGO] == algo], algo, index=i, n_series=len(algos))
        _episodes_axis(ax)
        ax.set_title(title)
    S.loss_axis(axes[0, 0], top=max(c["welfare_loss_bps_high"].max() for c in curves))
    axes[0, 0].set_ylabel(LOSS_LABEL)

    handles = _line_handles(algos)
    S.figure_legend(fig, handles, [h.get_label() for h in handles], y=S.legend_y(fig))
    return fig


def algorithm_overview(overview: pd.DataFrame) -> plt.Figure:
    """Welfare loss of every algorithm on a selection of tasks from each problem.

    ``overview`` holds one row per task and algorithm, in display order: a ``problem``
    and a ``task`` label and the loss's IQM and 95% CI over seeds. Each problem is a
    block of rows under its name.
    """
    algos = _present(overview)
    blocks = [
        (p, list(t.groupby("task", sort=False))) for p, t in overview.groupby("problem", sort=False)
    ]
    n_rows = sum(1 + len(tasks) for _, tasks in blocks)
    fig, ax = plt.subplots(figsize=(S.FULL_WIDTH, 0.45 + 0.2 * n_rows))
    offsets = -S.dodge(len(algos), 0.6)  # the first algorithm on top
    ticks, labels, y = [], [], 0.0
    for problem, tasks in blocks:
        ax.annotate(
            problem,
            xy=(0.0, y),
            xycoords=("axes fraction", "data"),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.5,
            fontweight="medium",
            color=S.INK,
        )
        y -= 1.0
        for task, rows in tasks:
            ticks.append(y)
            labels.append(task)
            for algo, offset in zip(algos, offsets, strict=True):
                r = rows[rows[ALGO] == algo]
                if not r.empty:
                    S.errorbar(
                        ax,
                        r.loss_iqm_bps,
                        np.full(len(r), y + offset),
                        r.loss_ci_low,
                        r.loss_ci_high,
                        algo,
                        label=False,
                        size=3.8,
                        horizontal=True,
                    )
            y -= 1.0
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y + 0.4, 0.6)
    ax.grid(False, axis="y")
    S.loss_axis(ax, which="x", top=overview["loss_ci_high"].max())
    ax.set_xlabel(LOSS_LABEL)

    handles = _algo_handles(algos)
    S.figure_legend(fig, handles, [h.get_label() for h in handles], y=S.legend_y(fig, 0.1))
    return fig
