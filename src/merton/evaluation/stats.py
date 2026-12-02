"""Robust aggregation of results across random seeds.

Follows the recommendations of Agarwal et al. (2021), "Deep Reinforcement Learning
at the Edge of the Statistical Precipice": report the interquartile mean (IQM)
with percentile confidence intervals from a *stratified* bootstrap, which
resamples runs independently within each task.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import trim_mean


def iqm(x, axis=None):
    """Interquartile mean: the mean of the middle 50% of the values."""
    return trim_mean(np.asarray(x, dtype=np.float64), proportiontocut=0.25, axis=axis)


def stratified_bootstrap_ci(
    scores,
    statistic: Callable = iqm,
    *,
    n_boot: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and percentile CI of an aggregate statistic.

    ``scores`` has shape (n_runs, n_tasks); a 1-D array is treated as one task.
    ``statistic`` must accept an array and an ``axis`` keyword; it is applied to
    all scores of a (resampled) table at once.
    Returns (point, lower, upper).
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim == 1:
        scores = scores[:, None]
    if scores.ndim != 2 or scores.shape[0] < 2:
        raise ValueError("scores must have shape (n_runs >= 2, n_tasks)")
    n_runs, n_tasks = scores.shape

    rng = np.random.default_rng(seed)
    run_idx = rng.integers(0, n_runs, size=(n_boot, n_runs, n_tasks))
    resampled = scores[run_idx, np.arange(n_tasks)]  # (n_boot, n_runs, n_tasks)
    boot = statistic(resampled.reshape(n_boot, -1), axis=1)

    alpha = 1.0 - confidence
    lower, upper = np.quantile(boot, [alpha / 2, 1.0 - alpha / 2])
    point = float(statistic(scores.reshape(-1), axis=None))
    return point, float(lower), float(upper)


def bootstrap_ci(samples, statistic: Callable = iqm, **kwargs) -> tuple[float, float, float]:
    """Percentile bootstrap CI for a single set of runs (one task)."""
    return stratified_bootstrap_ci(np.asarray(samples).reshape(-1), statistic, **kwargs)
