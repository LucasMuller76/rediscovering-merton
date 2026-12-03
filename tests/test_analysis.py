import json
import shutil

import numpy as np
import pandas as pd
import pytest

from merton.analysis import (
    collect_curves,
    export_sweep,
    load_policy,
    load_run_config,
    summarize_actions,
    sweep_group_keys,
)
from merton.sweeps import expand_sweep, run_id
from merton.tasks import build_task
from merton.training import evaluate, run_experiment
from merton.utils.config import build_config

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
