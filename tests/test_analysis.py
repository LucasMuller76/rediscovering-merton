import json
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from merton.agents.policy import GaussianPolicy
from merton.analysis import (
    collect_curves,
    exploration_best_response,
    export_sweep,
    hedging_dates,
    load_policy,
    load_run_config,
    mean_corrected_policy,
    summarize_actions,
    sweep_group_keys,
)
from merton.benchmarks.exploration import noise_best_response
from merton.sweeps import expand_sweep, run_id
from merton.tasks import build_task
from merton.training import evaluate, run_experiment
from merton.utils.config import TaskConfig, build_config

TINY = {
    "name": "tiny",
    "task": {"market": "short_sale_pair", "gamma": 2.0},
    "agent": {"batch_size": 128, "n_minibatches": 2, "n_epochs": 2},
    "train": {"iterations": 4, "eval_every": 2, "eval_paths": 1024, "final_eval_paths": 2048},
    "sweep": {"seeds": [0, 1], "grid": {"agent.algo": ["a2c", "pathwise"]}},
}


@pytest.fixture(scope="module")
def tiny_sweep(tmp_path_factory):
    """Four finished runs (2 algorithms x 2 seeds) plus one interrupted run."""
    sweep_dir = tmp_path_factory.mktemp("runs") / "tiny"
    runs = expand_sweep(TINY)
    for overrides in runs:
        run_experiment(build_config(TINY, overrides), sweep_dir / run_id(overrides))
    unfinished = sweep_dir / "unfinished"  # config and history on disk, no final.json
    unfinished.mkdir()
    for name in ("config.yaml", "history.csv"):
        shutil.copy(sweep_dir / run_id(runs[0]) / name, unfinished / name)
    return sweep_dir


def test_sweep_group_keys():
    assert sweep_group_keys(TINY) == ["agent.algo"]
    grid = {"sweep": {"grid": {"task.gamma": [1.0, 2.0], "agent.algo": ["ppo"]}}}
    assert sweep_group_keys(grid) == ["task.gamma", "agent.algo"]
    assert sweep_group_keys({"sweep": {"seeds": [0]}}) == ["agent.algo"]
    fixed_algo = {"sweep": {"grid": {"agent.gae_lambda": [0.9, 1.0]}}}
    assert sweep_group_keys(fixed_algo) == ["agent.gae_lambda", "agent.algo"]


def test_loaded_policy_reproduces_the_final_evaluation(tiny_sweep):
    for final_path in sorted(tiny_sweep.glob("*/final.json")):
        run_dir = final_path.parent
        cfg = load_run_config(run_dir)
        metrics = evaluate(
            build_task(cfg.task),
            load_policy(run_dir).act,
            cfg.train.final_eval_paths,
            cfg.train.eval_seed,
        )
        final = json.loads(final_path.read_text())
        for key in ("welfare_loss_bps", "action_0", "action_1", "wealth_sensitivity"):
            assert metrics[key] == pytest.approx(final[key], rel=1e-6, abs=1e-9)


def test_export_sweep_writes_every_table(tiny_sweep, tmp_path):
    paths = export_sweep(TINY, tiny_sweep, tmp_path, surfaces=True)
    assert set(paths) == {"runs", "summary", "actions", "curves", "surfaces"}
    assert all(path == tmp_path / f"tiny_{name}.csv" for name, path in paths.items())
    optimal = build_task(build_config(TINY).task).optimal_action

    runs = pd.read_csv(paths["runs"])
    assert len(runs) == 4  # the interrupted run is ignored
    assert "optimal_action" not in runs
    np.testing.assert_allclose(runs[["optimal_0", "optimal_1"]].iloc[0], optimal, rtol=1e-5)

    summary = pd.read_csv(paths["summary"])
    assert sorted(summary["agent.algo"]) == ["a2c", "pathwise"]
    assert (summary["n_runs"] == 2).all()
    assert (summary["loss_ci_low"] <= summary["loss_iqm_bps"]).all()

    actions = pd.read_csv(paths["actions"])
    assert len(actions) == 4  # 2 algorithms x 2 assets
    for k, value in enumerate(optimal):
        exported = actions.loc[actions["asset"] == k, "optimal"].to_numpy()
        assert exported == pytest.approx(value, rel=1e-5)  # CSVs keep 6 significant digits

    curves = pd.read_csv(paths["curves"])
    assert sorted(curves["iteration"].unique()) == [0, 2, 4]
    assert {"action_0_iqm", "action_0_low", "action_0_high"} <= set(curves.columns)

    surfaces = pd.read_csv(paths["surfaces"])
    n_states = 12 * 11  # decision times x log-wealth grid
    assert len(surfaces) == 2 * n_states * 2  # algorithms x states x assets
    assert (surfaces["n_runs"] == 2).all()
    assert (surfaces["action_std"] >= 0).all()


def test_learning_curves_skip_unfinished_runs(tiny_sweep):
    curves = collect_curves(tiny_sweep, ["agent.algo"])
    assert (curves["n_runs"] == 2).all()
    first = curves[(curves["agent.algo"] == "pathwise") & (curves["iteration"] == 0)]
    assert first["welfare_loss_bps_low"].iloc[0] <= first["welfare_loss_bps_iqm"].iloc[0]


def test_summarize_actions():
    rng = np.random.default_rng(0)
    results = pd.DataFrame(
        {
            "agent.algo": ["a"] * 8 + ["b"],
            "action_0": np.concatenate([0.5 + 0.01 * rng.standard_normal(8), [0.7]]),
            "optimal_0": 0.5,
        }
    )
    table = summarize_actions(results, ["agent.algo"]).set_index("agent.algo")
    a, b = table.loc["a"], table.loc["b"]
    assert a["n_runs"] == 8 and a["optimal"] == 0.5
    assert a["learned_ci_low"] <= a["learned_iqm"] <= a["learned_ci_high"]
    assert 0 < a["abs_error_iqm"] < 0.03
    # a single run has no interval
    assert b["learned_iqm"] == pytest.approx(0.7) and np.isnan(b["learned_ci_low"])
    assert b["abs_error_iqm"] == pytest.approx(0.2)


def test_profiles_on_a_consumption_task(tmp_path):
    raw = {
        "name": "tiny_consumption",
        "task": {"kind": "consumption", "horizon": 2.0, "n_steps": 4},
        "agent": {"batch_size": 128, "n_minibatches": 2, "n_epochs": 2},
        "train": {"iterations": 2, "eval_every": 2, "eval_paths": 512, "final_eval_paths": 1024},
        "sweep": {"seeds": [0, 1], "grid": {"agent.algo": ["reinforce", "pathwise"]}},
    }
    sweep_dir = tmp_path / "runs"
    for overrides in expand_sweep(raw):
        run_experiment(build_config(raw, overrides), sweep_dir / run_id(overrides))
    paths = export_sweep(
        raw, sweep_dir, tmp_path / "summary", profiles=True, corrected=True, exploration=True
    )
    actions = pd.read_csv(paths["actions"])  # the risky weight only: its optimum is constant
    assert actions["asset"].tolist() == [0, 0]
    np.testing.assert_allclose(actions["optimal"], 0.75)  # pi* at gamma = 2

    corrected = pd.read_csv(paths["corrected"])  # agents trained with sampled actions only
    assert corrected["agent.algo"].tolist() == ["reinforce"]
    assert corrected["n_runs"].iloc[0] == 2
    assert np.isfinite(corrected[["loss_iqm_bps", "consumption_std_iqm"]].to_numpy()).all()

    profiles = pd.read_csv(paths["profiles"])
    assert set(profiles["quantity"]) == {"pi_0", "consumption"}
    assert len(profiles) == 2 * 2 * 4  # algorithms x quantities x decision dates
    assert (profiles["n_runs"] == 2).all()

    rates = profiles[profiles["quantity"] == "consumption"]
    for _, algo in rates.groupby("agent.algo"):
        assert (np.diff(algo.sort_values("step")["optimal"]) > 0).all()  # consumption rises
    np.testing.assert_allclose(rates["continuous"], rates["optimal"], rtol=0.05)
    sampled = rates[rates["agent.algo"] == "reinforce"]
    assert (sampled["stochastic_mean_iqm"] > sampled["learned_iqm"]).all()  # lognormal mean
    pathwise = rates[rates["agent.algo"] == "pathwise"]
    np.testing.assert_allclose(pathwise["stochastic_mean_iqm"], pathwise["learned_iqm"])

    # Best response to the exploration noise: the optimum for an agent that does not
    # explore, Merton's pi* for the risky weight, and (saving for the noise to come)
    # less consumption at the start under gamma = 2.
    np.testing.assert_allclose(pathwise["best_response_iqm"], pathwise["optimal"], rtol=1e-5)
    weights = profiles[profiles["quantity"] == "pi_0"]
    np.testing.assert_allclose(weights["best_response_iqm"], 0.75, rtol=1e-5)
    first = sampled.sort_values("step").iloc[0]
    assert first["best_response_iqm"] < first["optimal"]

    exploration = pd.read_csv(paths["exploration"])  # agents trained with sampled actions only
    assert exploration["agent.algo"].tolist() == ["reinforce"]
    row = exploration.iloc[0]
    assert row["n_runs"] == 2
    assert row["exploration_iqm_bps"] > 0
    assert row["consumption_std_iqm"] == pytest.approx(corrected["consumption_std_iqm"].iloc[0])
    runs = pd.read_csv(paths["runs"])
    loss = runs[runs["agent.algo"] == "reinforce"]["welfare_loss_bps"].mean()
    assert row["loss_iqm_bps"] == pytest.approx(loss, rel=1e-5)  # IQM of two values = mean


def test_exploration_best_response_uses_the_policy_noise():
    task = build_task(TaskConfig(kind="consumption", horizon=2.0, n_steps=4))
    policy = GaussianPolicy(2, 2, init_std=0.5)
    best = exploration_best_response(task, policy)
    bounds = task.make_env(2, seed=0).consumption_bounds
    np.testing.assert_allclose(best, noise_best_response(task.problem, 0.5, 0.5, bounds))
    merton = build_task(TaskConfig(kind="merton"))
    assert exploration_best_response(merton, GaussianPolicy(2, 1)) is None


def test_hedging_dates():
    assert hedging_dates(4).tolist() == [0, 1, 2, 3]
    assert hedging_dates(21).tolist() == list(range(21))
    assert hedging_dates(40).tolist() == [*range(0, 40, 2), 39]
    assert hedging_dates(80).tolist() == [*range(0, 80, 4), 79]
    assert hedging_dates(1).tolist() == [0]


def test_hedging_and_reference_tables_on_a_predictable_returns_task(tmp_path):
    raw = {
        "name": "tiny_predictability",
        "task": {"kind": "kim_omberg", "market": "predictable_returns", "max_leverage": 10.0},
        "agent": {"batch_size": 128},
        "train": {"iterations": 2, "eval_every": 2, "eval_paths": 512, "final_eval_paths": 4096},
        "sweep": {
            "seeds": [0, 1],
            "grid": {
                "task.horizon,task.n_steps": [[1.0, 4], [5.0, 30]],
                "agent.algo": ["pathwise"],
            },
        },
    }
    sweep_dir = tmp_path / "runs"
    for overrides in expand_sweep(raw):
        run_experiment(build_config(raw, overrides), sweep_dir / run_id(overrides))
    paths = export_sweep(raw, sweep_dir, tmp_path / "summary", hedging=True)
    assert {"hedging", "references"} <= set(paths)
    assert "actions" not in paths  # the optimal weight is not a constant

    hedging = pd.read_csv(paths["hedging"])
    assert (hedging["n_runs"] == 2).all()
    short = hedging[hedging["task.horizon"] == 1.0]
    long = hedging[hedging["task.horizon"] == 5.0]
    assert len(short) == 4 * 9 and len(long) == len(hedging_dates(30)) * 9
    difference = hedging["learned_iqm"] - hedging["myopic"]  # tables keep 6 significant digits
    np.testing.assert_allclose(hedging["hedging_iqm"], difference, rtol=1e-4, atol=1e-4)
    last = long[long["step"] == 29]
    np.testing.assert_allclose(last["optimal"], last["myopic"], rtol=1e-5)  # one period left
    start = long[(long["step"] == 0) & (long["z"] == 0.0)].iloc[0]
    assert start["x"] == pytest.approx(build_task(build_config(raw).task).probe_state[0])
    assert start["optimal"] > start["myopic"] + 0.3  # mean reversion: positive hedging demand
    assert start["continuous"] == pytest.approx(start["optimal"], abs=0.05)
    assert start["continuous_myopic"] == pytest.approx(start["myopic"], abs=0.05)

    references = pd.read_csv(paths["references"])
    assert "agent.algo" not in references
    assert len(references) == 2 * 2  # horizons x reference strategies
    for _, group in references.groupby("task.horizon"):
        losses = group.set_index("reference")["loss_bps"]
        assert 0 < losses["myopic"] < losses["unconditional"]


def test_mean_corrected_policy_consumes_the_stochastic_mean():
    task = build_task(TaskConfig(kind="consumption", horizon=2.0, n_steps=4))
    policy = GaussianPolicy(2, 2, init_std=0.8)
    obs = torch.tensor([[1.0, 0.0], [0.5, 0.3], [0.25, -0.4]])
    with torch.no_grad():
        mean, corrected = policy.act(obs), mean_corrected_policy(task, policy)(obs)
    torch.testing.assert_close(corrected[:, 0], mean[:, 0])  # the risky weight is unchanged
    z = torch.randn(1, 400_000, generator=torch.Generator().manual_seed(0))
    sampled = task.problem.consumption_rate(mean[:, 1:] + 0.8 * z).mean(dim=1)
    rate = task.problem.consumption_rate(corrected[:, 1])
    torch.testing.assert_close(rate, sampled, rtol=0.01, atol=0.0)
