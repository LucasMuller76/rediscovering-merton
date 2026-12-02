import math

import numpy as np
import pytest
import torch

from merton.benchmarks import expected_utility, log_wealth_moments, optimal_policy
from merton.markets import MertonEnv, MertonProblem, constant_policy, rollout
from merton.markets.presets import default_single_asset, factor_market

N_PATHS = 200_000


def make_env(problem, batch_size=8, **kwargs):
    kwargs.setdefault("seed", 0)
    return MertonEnv(problem, batch_size, **kwargs)


@pytest.fixture
def problem():
    return MertonProblem(default_single_asset(), gamma=2.0, horizon=1.0, n_steps=12)


def test_reset_and_episode_structure(problem):
    env = make_env(problem)
    obs = env.reset()
    assert obs.shape == (8, 2)
    torch.testing.assert_close(obs[:, 0], torch.ones(8))
    torch.testing.assert_close(obs[:, 1], torch.zeros(8))

    action = torch.full((8, 1), 0.5)
    for t in range(problem.n_steps):
        obs, reward, done = env.step(action)
        assert done == (t == problem.n_steps - 1)
        assert obs[0, 0].item() == pytest.approx(1 - (t + 1) / problem.n_steps)
        if not done:
            assert torch.all(reward == 0)
    assert torch.all(reward < 0)  # gamma = 2 => U(W) = -1/W
    with pytest.raises(RuntimeError):
        env.step(action)


def test_rejects_wrong_action_shape(problem):
    env = make_env(problem)
    env.reset()
    with pytest.raises(ValueError):
        env.step(torch.zeros(8))


def test_same_seed_is_deterministic(problem):
    a = rollout(make_env(problem, seed=7), constant_policy([0.75]))
    b = rollout(make_env(problem, seed=7), constant_policy([0.75]))
    c = rollout(make_env(problem, seed=8), constant_policy([0.75]))
    torch.testing.assert_close(a, b)
    assert not torch.allclose(a, c)


def test_common_random_numbers(problem):
    noise = make_env(problem, seed=1).sample_noise()
    a = rollout(make_env(problem, seed=2), constant_policy([0.75]), noise)
    b = rollout(make_env(problem, seed=3), constant_policy([0.75]), noise)
    torch.testing.assert_close(a, b)


def test_antithetic_noise_mirrors_the_first_half(problem):
    noise = make_env(problem).sample_noise(antithetic=True)
    assert noise.shape == (problem.n_steps, 8, 1)
    torch.testing.assert_close(noise[:, 4:], -noise[:, :4])
    with pytest.raises(ValueError):
        make_env(problem, batch_size=7).sample_noise(antithetic=True)


def test_leverage_is_clipped(problem):
    noise = make_env(problem).sample_noise()
    huge = rollout(make_env(problem, max_leverage=2.0), constant_policy([100.0]), noise)
    capped = rollout(make_env(problem, max_leverage=2.0), constant_policy([2.0]), noise)
    torch.testing.assert_close(huge, capped)


def test_initial_wealth_spread(problem):
    env = make_env(problem, batch_size=1000, init_log_wealth_spread=0.5)
    log_w = env.reset()[:, 1]
    assert log_w.min() >= -0.5 and log_w.max() <= 0.5
    assert log_w.std() > 0.2


def test_rollout_is_differentiable_in_the_action(problem):
    env = make_env(problem, batch_size=64)
    weight = torch.tensor([0.3], requires_grad=True)
    total = rollout(env, lambda obs: weight.expand(obs.shape[0], 1))
    total.mean().backward()
    assert weight.grad is not None and torch.isfinite(weight.grad).all()
    assert weight.grad.item() > 0  # below pi* = 0.75, more risk raises expected utility


def test_terminal_log_wealth_matches_closed_form_moments():
    problem = MertonProblem(factor_market(5, seed=0), gamma=2.0, horizon=2.0, n_steps=24, w0=1.5)
    pi = optimal_policy(problem)
    env = make_env(problem, batch_size=N_PATHS, dtype=torch.float64)
    rollout(env, constant_policy(pi))
    log_w = env.log_wealth.numpy()

    mean, var = log_wealth_moments(problem, pi)
    assert abs(log_w.mean() - mean) < 5 * math.sqrt(var / N_PATHS)
    assert abs(log_w.var() - var) < 5 * var * math.sqrt(2 / N_PATHS)


@pytest.mark.parametrize("gamma", [1.0, 2.0, 5.0])
def test_expected_utility_matches_closed_form(gamma):
    problem = MertonProblem(default_single_asset(), gamma=gamma, horizon=1.0, n_steps=12)
    pi = [0.6]
    env = make_env(problem, batch_size=N_PATHS, dtype=torch.float64)
    utilities = rollout(env, constant_policy(pi)).numpy()
    standard_error = utilities.std() / math.sqrt(N_PATHS)
    assert abs(utilities.mean() - expected_utility(problem, pi)) < 5 * standard_error


def test_float32_and_float64_agree(problem):
    noise = make_env(problem, dtype=torch.float64).sample_noise()
    u64 = rollout(make_env(problem, dtype=torch.float64), constant_policy([0.75]), noise)
    u32 = rollout(make_env(problem, dtype=torch.float32), constant_policy([0.75]), noise.float())
    np.testing.assert_allclose(u32.numpy(), u64.numpy(), rtol=1e-5)
