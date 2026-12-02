import numpy as np
import pytest
from scipy.optimize import minimize

from merton.benchmarks import (
    expected_utility,
    log_certainty_equivalent,
    merton_fraction,
    optimal_log_certainty_equivalent,
    optimal_policy,
    welfare_loss_bps,
)
from merton.markets import MertonMarket, MertonProblem
from merton.markets.presets import default_single_asset, factor_market, short_sale_pair
from merton.utility import inverse_crra_log


@pytest.mark.parametrize("gamma", [1.0, 1.5, 2.0, 3.0, 5.0, 8.0])
def test_single_asset_formula(gamma):
    market = default_single_asset()
    expected = (0.08 - 0.02) / (gamma * 0.20**2)
    np.testing.assert_allclose(merton_fraction(market, gamma), [expected])


def test_multi_asset_solves_first_order_condition():
    market = factor_market(10, seed=3)
    gamma = 2.0
    pi = merton_fraction(market, gamma)
    np.testing.assert_allclose(gamma * market.cov @ pi, market.excess_return, atol=1e-12)


def test_diagonal_covariance_reduces_to_independent_single_assets():
    market = MertonMarket.from_vols(mu=[0.07, 0.10], vols=[0.15, 0.30], corr=np.eye(2), r=0.02)
    expected = [(0.07 - 0.02) / (3 * 0.15**2), (0.10 - 0.02) / (3 * 0.30**2)]
    np.testing.assert_allclose(merton_fraction(market, 3.0), expected)


def test_short_sale_pair_shorts_an_asset_with_positive_premium():
    market = short_sale_pair()
    pi = merton_fraction(market, 2.0)
    assert market.excess_return[1] > 0
    assert pi[1] < 0
    np.testing.assert_allclose(pi, [1.5789, -0.9211], atol=1e-4)


@pytest.mark.parametrize("gamma", [1.0, 2.0, 5.0])
def test_merton_portfolio_maximizes_certainty_equivalent(gamma):
    # Generic numerical optimizer (finite-difference gradients), independent of the formula.
    problem = MertonProblem(factor_market(5, seed=1), gamma=gamma)
    result = minimize(
        lambda p: -log_certainty_equivalent(problem, p), x0=np.zeros(5), method="BFGS", tol=1e-12
    )
    np.testing.assert_allclose(result.x, optimal_policy(problem), atol=1e-4)
    assert -result.fun == pytest.approx(optimal_log_certainty_equivalent(problem), abs=1e-9)


@pytest.mark.parametrize("gamma", [1.0, 2.0, 5.0])
def test_expected_utility_is_consistent_with_certainty_equivalent(gamma):
    problem = MertonProblem(default_single_asset(), gamma=gamma, horizon=3.0, w0=2.0)
    pi = [0.6]
    log_ce = inverse_crra_log(expected_utility(problem, pi), gamma)
    assert log_ce == pytest.approx(log_certainty_equivalent(problem, pi), abs=1e-12)


def test_welfare_loss_quadratic_form():
    problem = MertonProblem(short_sale_pair(), gamma=2.0, horizon=2.0)
    pi_star = optimal_policy(problem)
    pi = pi_star + np.array([0.3, -0.1])
    gap = pi - pi_star
    expected = 1e4 * 0.5 * problem.gamma * gap @ problem.market.cov @ gap
    assert welfare_loss_bps(problem, pi) == pytest.approx(expected, rel=1e-10)
    assert welfare_loss_bps(problem, pi_star) == pytest.approx(0.0, abs=1e-10)


def test_rejects_invalid_covariance():
    with pytest.raises(ValueError):
        MertonMarket(r=0.02, mu=[0.05, 0.06], cov=[[0.04, 0.05], [0.05, 0.04]])
