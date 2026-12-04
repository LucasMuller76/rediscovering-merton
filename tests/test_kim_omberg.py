import math

import numpy as np
import pytest
import torch

from merton.benchmarks import closed_form
from merton.benchmarks import kim_omberg as ko
from merton.benchmarks.dynamic_programming import gauss_hermite_2d, solve_grid
from merton.markets.base import constant_policy, rollout
from merton.markets.kim_omberg import (
    KimOmbergEnv,
    KimOmbergMarket,
    KimOmbergProblem,
    transition_moments,
)
from merton.markets.merton import MertonMarket, MertonProblem
from merton.markets.presets import predictable_returns
from merton.tasks import build_task
from merton.utils.config import TaskConfig

MARKET = predictable_returns()


def problem(gamma=2.0, horizon=5.0, n_steps=20, correlation=-0.93, **kwargs) -> KimOmbergProblem:
    return KimOmbergProblem(
        predictable_returns(correlation), gamma=gamma, horizon=horizon, n_steps=n_steps, **kwargs
    )


def test_calibration_annualizes_the_monthly_estimates():
    assert MARKET.r == pytest.approx(0.0432)
    assert MARKET.sigma == pytest.approx(0.151, abs=5e-4)
    assert MARKET.sharpe_mean == pytest.approx(0.334, abs=5e-4)
    assert MARKET.mean_reversion == pytest.approx(0.508, abs=1e-3)
    assert MARKET.sharpe_vol == pytest.approx(0.485, abs=1e-3)
    assert MARKET.stationary_sd == pytest.approx(MARKET.sharpe_vol / math.sqrt(1.0152), rel=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [{"correlation": -1.0}, {"correlation": 1.0}, {"mean_reversion": 0.0}, {"sharpe_vol": -0.1}],
)
def test_market_validation(kwargs):
    params = dict(
        r=0.02, sigma=0.15, sharpe_mean=0.3, mean_reversion=0.5, sharpe_vol=0.4, correlation=-0.5
    )
    with pytest.raises(ValueError):
        KimOmbergMarket(**{**params, **kwargs})


def test_transition_moments_match_a_fine_simulation():
    h, n_sub, n_paths = 0.25, 400, 200_000
    rng = np.random.default_rng(0)
    m, dt = MARKET, h / n_sub
    x = np.zeros(n_paths)  # innovations only: start at X_bar with the mean removed
    integral, stock = np.zeros(n_paths), np.zeros(n_paths)
    for _ in range(n_sub):
        dz_x = rng.standard_normal(n_paths) * math.sqrt(dt)
        dz_perp = rng.standard_normal(n_paths) * math.sqrt(dt)
        dz_s = m.correlation * dz_x + math.sqrt(1 - m.correlation**2) * dz_perp
        integral += (x + 0.5 * (-m.mean_reversion * x * dt + m.sharpe_vol * dz_x)) * dt
        x = x - m.mean_reversion * x * dt + m.sharpe_vol * dz_x
        stock += dz_s
    empirical = np.cov(np.stack([x, integral, stock]))
    moments = transition_moments(m, h)
    np.testing.assert_allclose(empirical, moments.cov, rtol=0.02, atol=2e-5)
    assert moments.decay == pytest.approx(math.exp(-m.mean_reversion * h))
    assert moments.weight == pytest.approx((1 - math.exp(-m.mean_reversion * h)) / m.mean_reversion)


def test_transition_moments_small_period_limit():
    h, m = 1e-4, MARKET
    cov = transition_moments(m, h).cov
    vol, rho = m.sharpe_vol, m.correlation
    expected = np.array(
        [
            [vol**2 * h, vol**2 * h**2 / 2, rho * vol * h],
            [vol**2 * h**2 / 2, vol**2 * h**3 / 3, rho * vol * h**2 / 2],
            [rho * vol * h, rho * vol * h**2 / 2, h],
        ]
    )
    np.testing.assert_allclose(cov, expected, rtol=1e-3)


def test_discrete_solution_converges_to_the_riccati_solution():
    errors = []
    for n in (20, 80, 320):
        p = problem(n_steps=n)
        sol = ko.discrete_solution(p)
        taus = p.horizon - np.arange(n + 1) * p.dt
        _, b, c = ko.riccati_coefficients(p, taus)
        x = MARKET.sharpe_mean + MARKET.stationary_sd * np.array([-2.0, 0.0, 2.0])
        policy_gap = np.abs(sol.policy(0, x) - ko.continuous_policy(p, p.horizon, x)).max()
        errors.append((np.abs(sol.B - b).max(), np.abs(sol.C - c).max(), policy_gap))
    errors = np.array(errors)
    ratios = errors[:-1] / errors[1:]  # error reduction per 4x refinement of the dates
    assert (ratios[:, :2] > 12).all()  # B and C: second order in dt
    assert (ratios[:, 2] > 3).all()  # the policy: first order in dt
    assert errors[-1, 2] < 0.02 and errors[-1, :2].max() < 1e-5


def test_riccati_matches_the_closed_form_c():
    """c(tau) solves a scalar Riccati equation with a known solution (Kim and Omberg, 1996)."""
    p = problem(gamma=5.0, horizon=20.0)
    m, g = MARKET, 5.0
    delta = (1 - g) / g
    # c' = alpha c^2 + beta c + delta with constant coefficients
    alpha = delta * (m.correlation * m.sharpe_vol) ** 2 + m.sharpe_vol**2
    beta = 2 * delta * m.correlation * m.sharpe_vol - 2 * m.mean_reversion
    disc = math.sqrt(beta**2 - 4 * alpha * delta)
    taus = np.linspace(0.0, 20.0, 9)
    closed = 2 * delta * np.tanh(disc * taus / 2) / (disc - beta * np.tanh(disc * taus / 2))
    _, _, c = ko.riccati_coefficients(p, taus)
    np.testing.assert_allclose(c, closed, rtol=1e-8, atol=1e-12)


def test_log_utility_is_myopic():
    p = problem(gamma=1.0)
    sol = ko.discrete_solution(p)
    intercept, slope = ko.myopic_coefficients(p)
    np.testing.assert_allclose(sol.intercept, intercept)
    np.testing.assert_allclose(sol.slope, slope)
    x = np.linspace(-1.0, 1.5, 5)
    np.testing.assert_allclose(ko.continuous_hedging_demand(p, 3.0, x), 0.0)
    np.testing.assert_allclose(ko.continuous_policy(p, 3.0, x), x / MARKET.sigma)


def test_hedging_demand_grows_with_the_horizon_when_returns_mean_revert():
    hedging = []
    for horizon in (1.0, 5.0, 10.0, 20.0):
        p = problem(horizon=horizon, n_steps=int(4 * horizon))
        sol = ko.discrete_solution(p)
        intercept, slope = ko.myopic_coefficients(p)
        x = MARKET.sharpe_mean
        hedging.append(sol.policy(0, x) - (intercept + slope * x))
    assert hedging[0] > 0 and (np.diff(hedging) > 0).all()
    assert hedging[-1] > 0.5  # a large share of the optimal weight at long horizons


def test_hedging_vanishes_without_correlation_as_dt_shrinks():
    x = MARKET.sharpe_mean + MARKET.stationary_sd * np.array([-2.0, 0.0, 2.0])
    p0 = problem(correlation=0.0)
    np.testing.assert_allclose(ko.continuous_hedging_demand(p0, p0.horizon, x), 0.0)
    gaps = []
    for n in (20, 80):
        p = problem(correlation=0.0, n_steps=n)
        intercept, slope = ko.myopic_coefficients(p)
        gaps.append(np.abs(ko.discrete_solution(p).policy(0, x) - (intercept + slope * x)).max())
    assert gaps[0] < 0.1 and gaps[1] < gaps[0] / 3  # an O(dt) effect


def test_constant_sharpe_ratio_reduces_to_merton():
    m = KimOmbergMarket(
        r=0.03, sigma=0.2, sharpe_mean=0.3, mean_reversion=0.5, sharpe_vol=1e-9, correlation=-0.5
    )
    p = KimOmbergProblem(m, gamma=3.0, horizon=4.0, n_steps=16, x0=0.3)
    sol = ko.discrete_solution(p)
    pi_star = 0.3 / (3.0 * 0.2)
    np.testing.assert_allclose(sol.policy(np.arange(16), 0.3), pi_star, rtol=1e-6)
    market = MertonMarket.single_asset(mu=0.03 + 0.2 * 0.3, sigma=0.2, r=0.03)
    merton = MertonProblem(market, gamma=3.0, horizon=4.0, n_steps=16)
    expected = closed_form.expected_utility(merton, pi_star)
    assert ko.optimal_value(p) == pytest.approx(expected, rel=1e-7)


def assert_monte_carlo_close(p: KimOmbergProblem, seed: int, n_paths: int = 2**17) -> None:
    """Expected utility of the optimal policy in the simulator vs the closed form."""
    env = KimOmbergEnv(p, n_paths, max_leverage=1e6, seed=seed, dtype=torch.float64)
    utility = rollout(env, ko.optimal_policy_fn(p), env.sample_noise(antithetic=True))
    pairs = utility.reshape(2, -1).mean(0)  # antithetic pairs are independent of each other
    stderr = pairs.std().item() / math.sqrt(pairs.numel())
    assert utility.mean().item() == pytest.approx(ko.optimal_value(p), abs=4 * stderr)


@pytest.mark.parametrize("gamma", [1.0, 2.0])
def test_optimal_value_matches_monte_carlo(gamma):
    assert_monte_carlo_close(problem(gamma=gamma), seed=1)


def test_optimal_value_with_a_fixed_initial_sharpe_ratio():
    p = problem(x0=0.8)
    sol = ko.discrete_solution(p)
    log_f = sol.A[0] + sol.B[0] * 0.8 + 0.5 * sol.C[0] * 0.8**2
    assert ko.optimal_value(p, w0=2.0) == pytest.approx(-0.5 * math.exp(log_f))  # gamma = 2
    assert_monte_carlo_close(p, seed=2)


def test_perturbing_the_optimal_policy_lowers_utility():
    p = problem(horizon=10.0, n_steps=40)
    env = KimOmbergEnv(p, 2**15, max_leverage=1e6, seed=3, dtype=torch.float64)
    noise = env.sample_noise(antithetic=True)
    best_fn = ko.optimal_policy_fn(p)
    best = rollout(env, best_fn, noise).mean().item()
    perturbations = [
        lambda obs: best_fn(obs) + 0.3,
        lambda obs: best_fn(obs) - 0.3,
        lambda obs: best_fn(obs) * 1.15,
        ko.myopic_policy_fn(p),
        ko.unconditional_policy_fn(p),
    ]
    for fn in perturbations:
        assert rollout(env, fn, noise).mean().item() < best


def test_grid_dynamic_programming_matches_the_exact_recursion():
    for gamma in (2.0, 5.0, 0.7):
        p = problem(gamma=gamma, horizon=2.0, n_steps=8)
        sol, dp = ko.discrete_solution(p), solve_grid(p)
        core = np.abs(dp.grid - MARKET.sharpe_mean) <= 3 * MARKET.stationary_sd
        for k in (0, 4, 7):
            exact = sol.A[k] + sol.B[k] * dp.grid + 0.5 * sol.C[k] * dp.grid**2
            np.testing.assert_allclose(dp.log_f[k][core], exact[core], atol=1e-9)
            np.testing.assert_allclose(dp.policy[k][core], sol.policy(k, dp.grid[core]), atol=1e-5)


def test_grid_dynamic_programming_with_a_leverage_limit():
    p = problem(horizon=2.0, n_steps=8)
    free, limited = solve_grid(p), solve_grid(p, max_leverage=1.0)
    assert np.abs(limited.policy).max() <= 1.0 + 1e-9
    binding = free.policy[0] > 2.0
    assert binding.any()
    np.testing.assert_allclose(limited.policy[0][binding], 1.0, atol=1e-6)
    # gamma > 1: V = -f / W, so a binding limit can only raise f
    assert (limited.log_f[0] >= free.log_f[0] - 1e-12).all()


def test_gauss_hermite_2d_integrates_gaussian_moments():
    cov = np.array([[0.3, -0.1], [-0.1, 0.2]])
    nodes, weights = gauss_hermite_2d(cov, 8)
    assert weights.sum() == pytest.approx(1.0)
    np.testing.assert_allclose((nodes * weights[:, None]).sum(0), 0.0, atol=1e-14)
    np.testing.assert_allclose(nodes.T @ (nodes * weights[:, None]), cov, rtol=1e-12)
    mgf = (weights * np.exp(nodes @ np.array([0.5, 1.0]))).sum()
    assert mgf == pytest.approx(math.exp(0.5 * np.array([0.5, 1.0]) @ cov @ [0.5, 1.0]))


# ---------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------


def test_env_shapes_and_termination():
    p = problem(horizon=1.0, n_steps=4)
    env = KimOmbergEnv(p, 6, seed=0)
    obs = env.reset()
    assert obs.shape == (6, 3) and env.obs_dim == 3 and env.act_dim == 1
    torch.testing.assert_close(obs[:, :2], torch.tensor([[1.0, 0.0]]).expand(6, 2))
    for t in range(4):
        obs, reward, done = env.step(torch.ones(6, 1))
        assert obs.shape == (6, 3) and reward.shape == (6,)
        assert done == (t == 3)
        assert (reward < 0).all() if done else (reward == 0).all()
    with pytest.raises(RuntimeError):
        env.step(torch.ones(6, 1))
    env.reset()
    with pytest.raises(ValueError):
        env.step(torch.ones(6, 2))


def test_initial_sharpe_ratio_comes_from_the_noise():
    env = KimOmbergEnv(problem(), 8, seed=0)
    noise = env.sample_noise(antithetic=True)
    x0 = env.reset(noise)[:, 2]
    torch.testing.assert_close(x0, MARKET.sharpe_mean + MARKET.stationary_sd * noise[0, :, 3])
    torch.testing.assert_close(x0[:4] + x0[4:], torch.full((4,), 2 * MARKET.sharpe_mean))
    fixed = KimOmbergEnv(problem(x0=0.5), 8, seed=0)
    torch.testing.assert_close(fixed.reset(noise)[:, 2], torch.full((8,), 0.5))


def test_common_random_numbers_reproduce_rollouts():
    p = problem(n_steps=8, horizon=2.0)
    first, second = KimOmbergEnv(p, 64, seed=0), KimOmbergEnv(p, 64, seed=99)
    noise = first.sample_noise()
    policy = ko.optimal_policy_fn(p)
    torch.testing.assert_close(rollout(first, policy, noise), rollout(second, policy, noise))


def test_sharpe_ratio_stays_stationary_and_cash_earns_the_risk_free_rate():
    p = problem(horizon=10.0, n_steps=40)
    env = KimOmbergEnv(p, 2**16, seed=4, dtype=torch.float64)
    env.reset()
    for _ in range(p.n_steps):
        obs, _, _ = env.step(torch.zeros(env.batch_size, 1))
    x = obs[:, 2]
    assert x.mean().item() == pytest.approx(MARKET.sharpe_mean, abs=0.01)
    assert x.std().item() == pytest.approx(MARKET.stationary_sd, rel=0.02)
    torch.testing.assert_close(obs[:, 1], torch.full_like(x, MARKET.r * p.horizon))


def test_env_reproduces_the_one_period_log_return_moments():
    p = problem(horizon=0.25, n_steps=1, x0=0.6)
    env = KimOmbergEnv(p, 2**18, seed=5, dtype=torch.float64)
    env.reset()
    log_w = env.step(torch.full((env.batch_size, 1), 2.0)).obs[:, 1]
    pm, h, pi = ko.period_model(p), p.dt, 2.0
    drift = (MARKET.r - 0.5 * (pi * MARKET.sigma) ** 2) * h
    mean = drift + pi * MARKET.sigma * (pm.i0 + pm.i1 * 0.6)
    sd = pi * MARKET.sigma * math.sqrt(pm.var_eta)
    assert log_w.mean().item() == pytest.approx(mean, abs=4 * sd / math.sqrt(env.batch_size))
    assert log_w.std().item() == pytest.approx(sd, rel=0.01)


def test_leverage_is_clipped():
    p = problem(horizon=1.0, n_steps=4)
    limited, free = KimOmbergEnv(p, 32, max_leverage=2.0, seed=0), KimOmbergEnv(p, 32, seed=0)
    noise = limited.sample_noise()
    torch.testing.assert_close(
        rollout(limited, constant_policy([50.0]), noise),
        rollout(free, constant_policy([2.0]), noise),
    )


# ---------------------------------------------------------------------------
# task
# ---------------------------------------------------------------------------


def test_kim_omberg_task():
    cfg = TaskConfig(
        kind="kim_omberg",
        market="predictable_returns",
        market_kwargs={"correlation": -0.5},
        horizon=5.0,
        n_steps=20,
        max_leverage=10.0,
    )
    task = build_task(cfg)
    assert task.problem.market.correlation == -0.5
    assert task.optimal_action is None
    assert task.probe_state == (MARKET.sharpe_mean,)
    assert set(task.references) == {"myopic", "unconditional"}
    env = task.make_env(16, seed=0)
    assert env.max_leverage == 10.0 and env.obs_dim == 3
    obs = env.reset()
    assert task.optimal_fn(obs).shape == (16, 1)
    assert task.references["unconditional"](obs).unique().numel() == 1


@pytest.mark.parametrize(
    "kind, market", [("kim_omberg", "default_single_asset"), ("merton", "predictable_returns")]
)
def test_tasks_reject_markets_of_the_wrong_type(kind, market):
    with pytest.raises(ValueError, match="cannot use market"):
        build_task(TaskConfig(kind=kind, market=market))
