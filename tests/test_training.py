import json

import numpy as np
import pandas as pd
import pytest

from merton.sweeps import collect_results, summarize
from merton.tasks import build_task
from merton.training import evaluate, run_experiment, train
from merton.utils.config import AgentConfig, ExperimentConfig, TaskConfig, TrainConfig


def small_config(algo: str = "a2c", seed: int = 0, **task) -> ExperimentConfig:
    return ExperimentConfig(
        name="test",
        seed=seed,
        task=TaskConfig(**task),
        agent=AgentConfig(algo=algo, batch_size=128, n_minibatches=2, n_epochs=2),
        train=TrainConfig(iterations=4, eval_every=2, eval_paths=1024, final_eval_paths=2048),
    )


def test_optimal_policy_scores_perfectly():
    task = build_task(TaskConfig(market="short_sale_pair", gamma=2.0))
    metrics = evaluate(task, task.optimal_fn, n_paths=2048, seed=0)
    assert metrics["welfare_loss_bps"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["policy_rmse"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["action_1"] == pytest.approx(task.optimal_action[1], abs=1e-6)


def test_build_task_rejects_unknown_market():
    with pytest.raises(ValueError):
        build_task(TaskConfig(market="moon"))


@pytest.mark.parametrize("algo", ["reinforce", "a2c", "ppo", "pathwise"])
def test_training_is_reproducible(algo):
    first = train(small_config(algo, seed=3)).final
    second = train(small_config(algo, seed=3)).final
    other = train(small_config(algo, seed=4)).final
    for key in ("welfare_loss_bps", "action_0", "policy_rmse"):
        assert first[key] == second[key]
    assert first["action_0"] != other["action_0"]


@pytest.mark.parametrize("algo", ["reinforce", "a2c", "ppo", "pathwise"])
def test_agents_train_on_the_consumption_task(algo):
    cfg = small_config(algo, kind="consumption", horizon=2.0, n_steps=4)
    first, second = train(cfg).final, train(cfg).final
    assert first["optimal_action"] is None  # consumption changes over time
    for key in ("welfare_loss_bps", "action_0", "action_1", "policy_rmse"):
        assert np.isfinite(first[key]) and first[key] == second[key]


@pytest.mark.parametrize("algo", ["reinforce", "a2c", "ppo", "pathwise"])
def test_agents_train_on_the_predictable_returns_task(algo):
    cfg = small_config(
        algo, kind="kim_omberg", market="predictable_returns", horizon=2.0, n_steps=4
    )
    first, second = train(cfg).final, train(cfg).final
    assert first["optimal_action"] is None  # the optimal weight depends on the state
    for key in ("welfare_loss_bps", "action_0", "policy_rmse", "wealth_sensitivity"):
        assert np.isfinite(first[key]) and first[key] == second[key]


def test_optimal_policy_scores_perfectly_on_the_predictable_returns_task():
    cfg = TaskConfig(kind="kim_omberg", market="predictable_returns", horizon=5.0, n_steps=20)
    task = build_task(cfg)
    metrics = evaluate(task, task.optimal_fn, n_paths=2048, seed=0)
    assert metrics["welfare_loss_bps"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["policy_rmse"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["wealth_sensitivity"] == pytest.approx(0.0, abs=1e-6)


def test_run_experiment_writes_a_complete_record(tmp_path):
    final = run_experiment(
        small_config(market="factor_market", market_kwargs={"n_assets": 3}), tmp_path
    )
    assert {"config.yaml", "history.csv", "final.json", "policy.pt"} <= {
        p.name for p in tmp_path.iterdir()
    }
    history = pd.read_csv(tmp_path / "history.csv")
    assert list(history["iteration"]) == [0, 2, 4]
    assert len(final["optimal_action"]) == 3
    assert json.loads((tmp_path / "final.json").read_text()) == final


def test_collect_and_summarize(tmp_path):
    for seed in (0, 1):
        run_experiment(small_config(seed=seed), tmp_path / f"seed={seed}")
    results = collect_results(tmp_path)
    assert len(results) == 2 and "agent.algo" in results.columns
    summary = summarize(results, ["agent.algo"])
    assert summary.loc[0, "n_runs"] == 2
    assert summary.loc[0, "loss_ci_low"] <= summary.loc[0, "loss_iqm_bps"]
