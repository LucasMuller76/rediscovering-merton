import math

import numpy as np
import pytest
import torch

from merton.agents import AGENTS, make_agent
from merton.agents.common import (
    RunningMeanStd,
    collect_rollout,
    generalized_advantages,
    returns_to_go,
)
from merton.agents.policy import GaussianPolicy, ObsNormalizer
from merton.markets import MertonEnv, MertonProblem, rollout
from merton.markets.presets import default_single_asset
from merton.utils.config import AgentConfig
from merton.utils.seeding import make_generator, seed_everything


def one_step_env(batch_size: int, seed: int = 0) -> MertonEnv:
    """Single decision, log utility: J(m) = (r + m e - (m^2 + s^2) sigma^2 / 2) T."""
    problem = MertonProblem(default_single_asset(), gamma=1.0, horizon=1.0, n_steps=1)
    return MertonEnv(problem, batch_size, seed=seed)


# --- policy -------------------------------------------------------------------------------


def test_initial_policy_is_almost_all_cash():
    seed_everything(0)
    policy = GaussianPolicy(2, 3)
    obs = torch.randn(100, 2)
    assert policy.act(obs).abs().max() < 0.1


def test_log_prob_matches_torch_distribution():
    seed_everything(0)
    policy = GaussianPolicy(2, 3, init_std=0.4)
    obs, actions = torch.randn(50, 2), torch.randn(50, 3)
    mean, std = policy.distribution_params(obs)
    expected = torch.distributions.Normal(mean, std).log_prob(actions).sum(-1)
    torch.testing.assert_close(policy.log_prob(obs, actions), expected)
    expected_entropy = torch.distributions.Normal(mean[0], std[0]).entropy().sum()
    torch.testing.assert_close(policy.entropy(), expected_entropy)


def test_std_floor_and_fixed_std():
    policy = GaussianPolicy(2, 1, init_std=0.3, min_std=0.05)
    with torch.no_grad():
        policy.log_std.fill_(-10.0)
    assert policy.std().item() == pytest.approx(0.05)
    fixed = GaussianPolicy(2, 1, learn_std=False)
    assert "log_std" not in dict(fixed.named_parameters())


def test_observation_normalizer():
    norm = ObsNormalizer(2)
    data = torch.randn(10_000, 2) * torch.tensor([0.1, 5.0]) + torch.tensor([0.5, -3.0])
    for chunk in data.split(1000):
        norm.update(chunk)
    z = norm(data)
    torch.testing.assert_close(z.mean(0), torch.zeros(2), atol=1e-3, rtol=0)
    torch.testing.assert_close(z.std(0), torch.ones(2), atol=1e-3, rtol=0)
    assert norm(torch.tensor([[100.0, 0.0]])).max() == norm.clip
    disabled = ObsNormalizer(2, enabled=False)
    disabled.update(data)
    torch.testing.assert_close(disabled(data), data)


# --- returns and advantages ---------------------------------------------------------------


def test_returns_to_go():
    rewards = torch.tensor([[1.0], [2.0], [3.0]])
    torch.testing.assert_close(returns_to_go(rewards), torch.tensor([[6.0], [5.0], [3.0]]))


def test_gae_limits():
    rewards = torch.tensor([[0.0, 1.0], [0.0, -1.0], [2.0, 0.5]])
    values = torch.tensor([[0.3, 0.2], [0.1, -0.4], [1.5, 0.0]])
    adv1, targets1 = generalized_advantages(rewards, values, lam=1.0)
    torch.testing.assert_close(adv1, returns_to_go(rewards) - values)
    torch.testing.assert_close(targets1, returns_to_go(rewards))
    adv0, _ = generalized_advantages(rewards, values, lam=0.0)
    next_values = torch.cat([values[1:], torch.zeros(1, 2)])
    torch.testing.assert_close(adv0, rewards + next_values - values)


def test_running_mean_std_matches_numpy():
    data = np.random.default_rng(0).normal(3.0, 2.0, size=5000)
    stats = RunningMeanStd()
    for chunk in np.array_split(data, 7):
        stats.update(torch.tensor(chunk))
    assert stats.mean == pytest.approx(data.mean(), abs=1e-3)
    assert stats.std == pytest.approx(data.std(), rel=1e-3)


# --- gradient estimators ------------------------------------------------------------------


def analytic_gradient(m: float) -> float:
    market = default_single_asset()
    return float(market.excess_return[0] - m * market.cov[0, 0])  # (e - m sigma^2) T, T = 1


def test_reinforce_gradient_is_unbiased():
    seed_everything(0)
    cfg = AgentConfig(algo="reinforce", baseline="batch_mean", normalize_advantages=False)
    batch = 2**18
    agent = make_agent(cfg, one_step_env(batch), seed=0)
    rollout_ = collect_rollout(agent.env, agent.policy, agent.generator)
    loss, _ = agent.loss(rollout_)
    loss.backward()

    bias = agent.policy.mean_net[-1].bias
    m = float(agent.policy.act(rollout_.obs[0, :1]))
    estimate = -float(bias.grad)
    # per-sample variance ~ Var(R) / s^2; generous 6-sigma band
    stderr = math.sqrt(0.09 * 0.04 / 0.09 / batch)
    assert estimate == pytest.approx(analytic_gradient(m), abs=6 * stderr)


def test_pathwise_gradient_is_unbiased():
    seed_everything(0)
    agent = make_agent(AgentConfig(algo="pathwise"), one_step_env(2**16), seed=0)
    loss = -rollout(agent.env, agent.policy).mean()
    loss.backward()
    m = float(agent.policy.act(agent.env.reset()[:1]))
    estimate = -float(agent.policy.mean_net[-1].bias.grad)
    assert estimate == pytest.approx(analytic_gradient(m), abs=6 * 0.2 / math.sqrt(2**16))


def test_rollout_log_probs_match_policy():
    seed_everything(0)
    policy = GaussianPolicy(2, 1)
    env = MertonEnv(MertonProblem(default_single_asset(), gamma=2.0), 64, seed=0)
    ro = collect_rollout(env, policy, make_generator(1))
    assert ro.obs.shape == (12, 64, 2) and ro.actions.shape == (12, 64, 1)
    torch.testing.assert_close(policy.log_prob(ro.obs, ro.actions), ro.log_probs)


# --- learning -----------------------------------------------------------------------------


@pytest.mark.parametrize("algo", sorted(AGENTS))
def test_one_iteration_runs_and_reports(algo):
    seed_everything(0)
    env = MertonEnv(MertonProblem(default_single_asset(), gamma=2.0), 256, seed=0)
    agent = make_agent(AgentConfig(algo=algo, batch_size=256), env, seed=0)
    stats = agent.train_iteration()
    assert all(math.isfinite(v) for v in stats.values())
    assert set(agent.state_dict()) >= {"policy"}


def train_briefly(algo: str, lr: float, iterations: int) -> float:
    """Mean action at the initial state after a short training run (pi* = 0.75)."""
    seed_everything(0)
    env = MertonEnv(MertonProblem(default_single_asset(), gamma=2.0), 1024, seed=0)
    agent = make_agent(AgentConfig(algo=algo, lr=lr, batch_size=1024), env, seed=0)
    for _ in range(iterations):
        agent.train_iteration()
    return float(agent.act(env.reset()).mean())


def test_pathwise_converges_to_merton_fraction():
    assert train_briefly("pathwise", lr=1e-2, iterations=150) == pytest.approx(0.75, abs=0.1)


@pytest.mark.parametrize("algo", ["reinforce", "a2c", "ppo"])
def test_rl_agents_learn_to_invest(algo):
    # The initial policy is ~0 (all cash); a positive risk premium must push it up.
    assert train_briefly(algo, lr=3e-3, iterations=30) > 0.2


def test_unknown_algorithm():
    with pytest.raises(ValueError):
        make_agent(AgentConfig(algo="dqn"), one_step_env(8), seed=0)
