import math

import numpy as np
import pytest
import torch
from scipy.optimize import minimize_scalar

from merton.benchmarks import consumption as C
from merton.benchmarks.closed_form import merton_fraction
from merton.evaluation.metrics import welfare_loss
from merton.markets.base import constant_policy, rollout
from merton.markets.consumption import ConsumptionEnv, ConsumptionProblem
from merton.markets.presets import default_single_asset, short_sale_pair
from merton.tasks import build_task
from merton.utility import crra_from_log_wealth
from merton.utils.config import TaskConfig


def make_problem(gamma=2.0, *, market=None, **kwargs) -> ConsumptionProblem:
    return ConsumptionProblem(market or default_single_asset(), gamma=gamma, **kwargs)


# --- benchmark ---------------------------------------------------------------------


def test_continuous_h_solves_its_ode():
    problem = make_problem(3.0, rho=0.05, bequest=4.0)
    tau, eps = np.linspace(0.1, 10.0, 50), 1e-5
    slope = (C.continuous_h(problem, tau + eps) - C.continuous_h(problem, tau - eps)) / (2 * eps)
    expected = 1.0 - C.decay_rate(problem) * C.continuous_h(problem, tau)
    np.testing.assert_allclose(slope, expected, rtol=1e-6)
    assert C.continuous_h(problem, 0.0) == pytest.approx(4.0 ** (1 / 3))


@pytest.mark.parametrize("gamma", [1.0, 2.0, 5.0])
def test_discrete_optimum_converges_to_merton_1971(gamma):
    errors = []
    for n_steps in (40, 400):
        problem = make_problem(gamma, n_steps=n_steps)
        exact = C.continuous_consumption_rate(problem, problem.decision_times)
        errors.append(np.max(np.abs(C.optimal_consumption_rates(problem) / exact - 1.0)))
    assert errors[0] < 0.01
    assert errors[1] == pytest.approx(errors[0] / 10, rel=0.15)  # first-order convergence in dt


@pytest.mark.parametrize("gamma", [0.5, 2.0, 5.0])
def test_bellman_consumption_choice_is_optimal(gamma):
    """Maximize each one-step Bellman problem numerically, given the next value function."""
    problem = make_problem(gamma, rho=0.04, n_steps=5, horizon=5.0, bequest=2.0)
    dt, h = problem.dt, C.discrete_h(problem)
    pi = merton_fraction(problem.market, gamma)
    excess, cov = problem.market.excess_return, problem.market.cov
    variance = pi @ cov @ pi
    log_return_rate = problem.market.r + pi @ excess - 0.5 * variance
    # E[R^(1-g)] for the lognormal one-period return of the Merton portfolio
    moment = math.exp((1 - gamma) * (log_return_rate + 0.5 * (1 - gamma) * variance) * dt)
    for k in range(problem.n_steps):
        continuation = math.exp(-problem.rho * dt) * h[k + 1] ** gamma * moment

        def negative_value(x, continuation=continuation):  # V_k / (e^{-rho t_k} U(W)), x = c dt
            current = dt**gamma * x ** (1 - gamma)
            return -(current + continuation * (1 - x) ** (1 - gamma)) / (1 - gamma)

        best = minimize_scalar(
            negative_value, bounds=(1e-9, 1 - 1e-9), method="bounded", options={"xatol": 1e-12}
        )
        assert best.x == pytest.approx(dt / h[k], rel=1e-5)
        assert -best.fun == pytest.approx(h[k] ** gamma / (1 - gamma), rel=1e-9)


def test_log_utility_consumption_ignores_the_market():
    one, two = make_problem(1.0), make_problem(1.0, market=short_sale_pair())
    np.testing.assert_allclose(C.optimal_consumption_rates(one), C.optimal_consumption_rates(two))
    assert not np.allclose(
        C.optimal_consumption_rates(make_problem(3.0)),
        C.optimal_consumption_rates(make_problem(3.0, market=short_sale_pair())),
    )


@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0, 5.0])
def test_wealth_equivalent_inverts_the_value_function(gamma):
    problem = make_problem(gamma)
    for wealth in (0.5, 1.0, 3.0):
        value = C.optimal_value(problem, wealth)
        assert C.log_wealth_equivalent(problem, value) == pytest.approx(math.log(wealth), abs=1e-9)


def test_optimal_policy_fn():
    problem = make_problem(2.0, market=short_sale_pair(), n_steps=8, horizon=4.0)
    policy = C.optimal_policy_fn(problem)
    taus = torch.tensor([1.0, 1.0 - 3 / 8, 1 / 8])  # steps 0, 3 and 7
    actions = policy(torch.stack([taus, torch.zeros(3)], dim=-1))
    assert actions.shape == (3, 3)
    pi_star = merton_fraction(problem.market, 2.0)
    np.testing.assert_allclose(actions[:, :2], np.tile(pi_star, (3, 1)))
    rates = C.optimal_consumption_rates(problem)[[0, 3, 7]]
    np.testing.assert_allclose(problem.consumption_rate(actions[:, 2].numpy()), rates, rtol=1e-6)


# --- environment --------------------------------------------------------------------


def test_cash_only_episode_matches_hand_computation():
    problem = make_problem(2.0, rho=0.05, n_steps=4, horizon=2.0, bequest=3.0)
    env = ConsumptionEnv(problem, 3, seed=0, dtype=torch.float64)
    u = 0.4
    rate, dt, r = math.exp(u) / problem.horizon, problem.dt, problem.market.r
    env.reset()
    log_w = 0.0
    for k in range(problem.n_steps):
        out = env.step(torch.tensor([[0.0, u]] * 3, dtype=torch.float64))
        expected = math.exp(-0.05 * k * dt) * dt * crra_from_log_wealth(math.log(rate) + log_w, 2.0)
        log_w += math.log1p(-rate * dt) + r * dt
        if k == problem.n_steps - 1:
            expected += 3.0 * math.exp(-0.05 * problem.horizon) * crra_from_log_wealth(log_w, 2.0)
        np.testing.assert_allclose(out.reward, expected, rtol=1e-12)
        np.testing.assert_allclose(out.obs[:, 1], log_w, rtol=1e-12)
        assert out.obs[0, 0] == pytest.approx(1 - (k + 1) / problem.n_steps)
    assert out.done


def test_consumption_is_bounded():
    problem = make_problem(2.0, n_steps=4, horizon=2.0)
    env = ConsumptionEnv(problem, 2, seed=0, max_consumption_fraction=0.5, dtype=torch.float64)
    env.reset()
    out = env.step(torch.tensor([[0.0, 50.0], [0.0, -50.0]], dtype=torch.float64))
    r_dt = problem.market.r * problem.dt
    assert out.obs[0, 1].item() == pytest.approx(math.log(0.5) + r_dt)  # at most half the wealth
    assert out.obs[1, 1].item() == pytest.approx(math.log1p(-1e-4 * problem.dt) + r_dt)


def test_shapes():
    problem = make_problem(2.0, market=short_sale_pair(), n_steps=6)
    env = ConsumptionEnv(problem, 8, seed=0)
    assert (env.act_dim, env.n_assets, env.obs_dim) == (3, 2, 2)
    assert env.sample_noise(antithetic=True).shape == (6, 8, 2)
    with pytest.raises(ValueError, match="action shape"):
        env.reset()
        env.step(torch.zeros(8, 2))


@pytest.mark.parametrize("gamma", [1.0, 2.0, 5.0])
def test_env_reproduces_the_optimal_value(gamma):
    problem = make_problem(gamma)
    env = ConsumptionEnv(problem, 2**15, seed=1, dtype=torch.float64)
    utilities = rollout(env, C.optimal_policy_fn(problem), env.sample_noise(antithetic=True))
    half = utilities.shape[0] // 2
    pairs = 0.5 * (utilities[:half] + utilities[half:])  # antithetic pairs are independent
    stderr = pairs.std().item() / math.sqrt(half)
    assert abs(utilities.mean().item() - C.optimal_value(problem)) < 4 * stderr + 1e-9


@pytest.mark.parametrize("gamma", [1.0, 3.0])
def test_perturbing_the_optimum_lowers_expected_utility(gamma):
    problem = make_problem(gamma, n_steps=6, horizon=3.0)
    env = ConsumptionEnv(problem, 2**15, seed=2, dtype=torch.float64)
    noise = env.sample_noise(antithetic=True)
    optimal = C.optimal_policy_fn(problem)
    best = rollout(env, optimal, noise).mean().item()
    for step in (0, 5):
        for dim, delta in ((0, 0.4), (0, -0.4), (1, 0.3), (1, -0.3)):

            def perturbed(obs, step=step, dim=dim, delta=delta):
                actions = optimal(obs).clone()
                at_step = torch.round((1 - obs[:, 0]) * problem.n_steps).long() == step
                actions[at_step, dim] += delta
                return actions

            assert rollout(env, perturbed, noise).mean().item() < best


def test_welfare_loss_on_the_consumption_task():
    task = build_task(TaskConfig(kind="consumption", gamma=2.0, horizon=10.0, n_steps=40))
    assert task.optimal_action is None
    env = task.make_env(2**12, seed=0)
    assert isinstance(env, ConsumptionEnv)
    assert welfare_loss(env, task.optimal_fn, task.optimal_fn).loss_bps == pytest.approx(0.0)
    # optimal portfolio, but constant consumption of 1/T per year: a large loss
    naive = constant_policy([merton_fraction(task.problem.market, 2.0)[0], 0.0])
    result = welfare_loss(task.make_env(2**12, seed=0), naive, task.optimal_fn)
    assert result.loss_bps > 100 and result.stderr_bps < 1


def test_unknown_task_kind():
    with pytest.raises(ValueError, match="unknown task kind"):
        build_task(TaskConfig(kind="lottery"))
