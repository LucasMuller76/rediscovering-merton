import numpy as np
import pytest
import torch

from merton.benchmarks import (
    optimal_log_certainty_equivalent,
    optimal_policy,
    optimal_policy_fn,
    welfare_loss_bps,
)
from merton.evaluation import policy_rmse, tau_wealth_grid, wealth_sensitivity, welfare_loss
from merton.markets import MertonEnv, MertonProblem, constant_policy
from merton.markets.presets import default_single_asset, short_sale_pair

N_PATHS = 2**17


def make_env(problem, seed=0):
    return MertonEnv(problem, N_PATHS, seed=seed, dtype=torch.float64)


def test_optimal_policy_has_zero_loss():
    problem = MertonProblem(default_single_asset(), gamma=2.0)
    optimal = optimal_policy_fn(problem)
    result = welfare_loss(make_env(problem), optimal, optimal)
    assert result.loss_bps == pytest.approx(0.0, abs=1e-9)


def test_monte_carlo_optimum_matches_closed_form():
    problem = MertonProblem(default_single_asset(), gamma=3.0, horizon=2.0, n_steps=24)
    optimal = optimal_policy_fn(problem)
    result = welfare_loss(make_env(problem), optimal, optimal)
    assert result.log_ce_optimal == pytest.approx(
        optimal_log_certainty_equivalent(problem), abs=2e-3
    )


@pytest.mark.parametrize(
    ("market", "gamma", "offset"),
    [
        (default_single_asset(), 2.0, [-0.25]),  # 25 bps/year
        (default_single_asset(), 5.0, [0.4]),
        (short_sale_pair(), 2.0, [-0.3, 0.2]),
    ],
)
def test_suboptimal_loss_matches_closed_form(market, gamma, offset):
    problem = MertonProblem(market, gamma=gamma)
    pi = optimal_policy(problem) + np.array(offset)
    result = welfare_loss(make_env(problem), constant_policy(pi), optimal_policy_fn(problem))
    expected = welfare_loss_bps(problem, pi)
    assert 0 < result.stderr_bps < 0.1 * expected
    assert abs(result.loss_bps - expected) < 4 * result.stderr_bps


def test_antithetic_sampling_reduces_standard_error():
    problem = MertonProblem(short_sale_pair(), gamma=2.0)
    pi = constant_policy(optimal_policy(problem) + np.array([-0.3, 0.2]))
    optimal = optimal_policy_fn(problem)
    plain = welfare_loss(make_env(problem), pi, optimal, antithetic=False)
    paired = welfare_loss(make_env(problem), pi, optimal, antithetic=True)
    assert paired.stderr_bps < 0.5 * plain.stderr_bps


def test_standard_error_is_calibrated():
    # Across independent seeds, (estimate - truth) / stderr should be roughly N(0, 1).
    problem = MertonProblem(default_single_asset(), gamma=3.0)
    pi = constant_policy(optimal_policy(problem) + 0.2)
    optimal = optimal_policy_fn(problem)
    expected = welfare_loss_bps(problem, optimal_policy(problem) + 0.2)
    z_scores = []
    for seed in range(40):
        env = MertonEnv(problem, 2**12, seed=seed, dtype=torch.float64)
        result = welfare_loss(env, pi, optimal)
        z_scores.append((result.loss_bps - expected) / result.stderr_bps)
    assert 0.7 < np.std(z_scores) < 1.4
    assert abs(np.mean(z_scores)) < 0.6


def test_policy_rmse():
    obs, _ = tau_wealth_grid([1.0, 0.5], [0.0, 0.1])
    rmse = policy_rmse(constant_policy([0.3, 0.4]), constant_policy([0.0, 0.0]), obs)
    assert rmse == pytest.approx(0.5)


def test_wealth_sensitivity():
    taus, log_ws = np.linspace(0, 1, 5), np.linspace(-0.5, 0.5, 11)
    assert wealth_sensitivity(constant_policy([0.75]), taus, log_ws) == pytest.approx(0.0)
    wealth_dependent = wealth_sensitivity(lambda obs: obs[:, 1:2], taus, log_ws)
    assert wealth_dependent == pytest.approx(float(torch.tensor(log_ws).std()), rel=1e-5)
