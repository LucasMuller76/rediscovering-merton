import numpy as np
import pytest

from merton.evaluation import bootstrap_ci, iqm, stratified_bootstrap_ci


def test_iqm_drops_the_outer_quartiles():
    assert iqm(np.arange(1, 9)) == pytest.approx(4.5)  # mean of 3, 4, 5, 6
    assert iqm([1.0, 2.0, 3.0, 1000.0]) == pytest.approx(2.5)  # robust to an outlier


def test_bootstrap_ci_brackets_the_point_estimate():
    samples = np.random.default_rng(0).normal(10.0, 2.0, size=50)
    point, lower, upper = bootstrap_ci(samples)
    assert lower < point < upper
    assert lower < 10.0 < upper


def test_ci_narrows_with_more_runs():
    rng = np.random.default_rng(1)
    _, lo_small, hi_small = bootstrap_ci(rng.normal(size=10))
    _, lo_large, hi_large = bootstrap_ci(rng.normal(size=1000))
    assert hi_large - lo_large < hi_small - lo_small


def test_stratified_bootstrap_is_reproducible_and_handles_tasks():
    scores = np.random.default_rng(2).normal(size=(10, 6))
    first = stratified_bootstrap_ci(scores, seed=3, n_boot=2000)
    second = stratified_bootstrap_ci(scores, seed=3, n_boot=2000)
    assert first == second
    assert first[0] == pytest.approx(iqm(scores.ravel()))


def test_constant_scores_give_degenerate_interval():
    point, lower, upper = stratified_bootstrap_ci(np.full((5, 3), 7.0))
    assert point == lower == upper == 7.0


def test_rejects_single_run():
    with pytest.raises(ValueError):
        stratified_bootstrap_ci(np.ones((1, 4)))
