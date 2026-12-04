import math

import numpy as np
import pytest
import torch

from merton.benchmarks import consumption as C
from merton.benchmarks import exploration as X
from merton.markets.consumption import ConsumptionEnv, ConsumptionProblem
from merton.markets.presets import default_single_asset, factor_market

GAMMAS = [0.5, 1.0, 2.0, 5.0]


def problem(gamma: float, **kw) -> ConsumptionProblem:
    return ConsumptionProblem(default_single_asset(), gamma=gamma, **kw)


def bounds(p: ConsumptionProblem) -> tuple[float, float]:
    return ConsumptionEnv(p, 2).consumption_bounds


def noisy_value_mc(p, actions, risky_std, consumption_std, n=2**15, seed=0):
    """Mean and standard error of the total utility of the noisy policy, simulated."""
    env = ConsumptionEnv(p, n, seed=seed, dtype=torch.float64)
    generator = torch.Generator().manual_seed(seed + 1)
    scale = torch.tensor([risky_std, consumption_std], dtype=torch.float64)
    env.reset()
    total = torch.zeros(n, dtype=torch.float64)
    for k in range(p.n_steps):
        eps = torch.randn(n, 2, generator=generator, dtype=torch.float64)
        total += env.step(torch.as_tensor(actions[k]) + scale * eps).reward
    return total.mean().item(), total.std().item() / math.sqrt(n)


@pytest.mark.parametrize("gamma", GAMMAS)
def test_recursion_gives_the_optimal_value(gamma):
    p = problem(gamma)
    assert X.optimal_policy_value(p, bounds(p)) == pytest.approx(C.optimal_value(p), rel=1e-10)
    assert X.welfare_loss_bps(p, C.optimal_value(p)) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("gamma", GAMMAS)
def test_best_response_to_no_noise_is_the_optimum(gamma):
    p = problem(gamma)
    best = X.noise_best_response(p, 0.0, 0.0, bounds(p))
    np.testing.assert_allclose(best, C.optimal_actions(p), atol=1e-6)


@pytest.mark.parametrize(("gamma", "std"), [(1.0, 0.8), (2.0, 0.8), (5.0, 0.4)])
def test_noisy_policy_value_matches_monte_carlo(gamma, std):
    p = problem(gamma, horizon=2.0, n_steps=8)
    actions = C.optimal_actions(p) + np.array([0.1, -0.3])  # off the optimum
    exact = X.gaussian_policy_value(p, actions[:, 1], actions[:, 0], std, std, bounds(p))
    mean, stderr = noisy_value_mc(p, actions, std, std)
    assert abs(mean - exact) < 4 * stderr


@pytest.mark.parametrize(("gamma", "std"), [(1.0, 0.8), (2.0, 0.8), (5.0, 0.8), (0.5, 0.8)])
def test_best_response_maximizes_the_noisy_value(gamma, std):
    p = problem(gamma, horizon=2.0, n_steps=8)
    best = X.noise_best_response(p, std, std, bounds(p))

    def value(actions):
        return X.gaussian_policy_value(p, actions[:, 1], actions[:, 0], std, std, bounds(p))

    top = value(best)
    assert top > value(C.optimal_actions(p))
    for k in (0, 4, 7):
        for column, step in ((0, 0.05), (1, 0.05)):
            for sign in (-1.0, 1.0):
                moved = best.copy()
                moved[k, column] += sign * step
                assert value(moved) < top


def test_exploration_noise_cuts_consumption_for_risk_averse_investors():
    # Under gamma = 2 the best response saves for future noise; the deterministic
    # evaluation of its mean action, the median consumption, is lower still.
    p = problem(2.0)
    best = X.noise_best_response(p, 0.8, 0.8, bounds(p))
    ratio = np.exp(best[:, 1] - C.optimal_actions(p)[:, 1])
    assert 0.6 < ratio[0] < 0.8
    np.testing.assert_allclose(best[:, 0], C.optimal_actions(p)[:, 0])  # still Merton's pi*
    value = X.gaussian_policy_value(p, best[:, 1], best[:, 0], bounds=bounds(p))
    loss = X.welfare_loss_bps(p, value)
    assert 50 < loss < 150
    small = X.noise_best_response(p, 0.1, 0.1, bounds(p))
    small_loss = X.welfare_loss_bps(
        p, X.gaussian_policy_value(p, small[:, 1], small[:, 0], bounds=bounds(p))
    )
    assert 0 < small_loss < loss / 30  # the shift scales with the noise variance


def test_needs_a_single_risky_asset():
    p = ConsumptionProblem(factor_market(n_assets=3), gamma=2.0)
    with pytest.raises(ValueError, match="single risky asset"):
        X.noise_best_response(p, 0.5)
