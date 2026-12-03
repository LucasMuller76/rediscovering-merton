"""Turn raw runs into the small, versioned tables behind every figure.

Raw runs live in ``results/runs/<sweep>/<run_id>/`` (git-ignored, reproducible).
:func:`export_sweep` condenses a finished sweep into CSV files in
``results/summary/``, which are committed; the figure script only reads those,
so figures can be regenerated without retraining anything.

Tables written for a sweep named ``<name>``:

* ``<name>_runs.csv``: one row per run (flattened config + final metrics);
* ``<name>_summary.csv``: welfare loss and policy error per configuration (IQM, 95% CI);
* ``<name>_actions.csv``: learned vs optimal weight per configuration and asset;
* ``<name>_curves.csv``: learning curves per configuration (IQM, 95% CI over seeds);
* ``<name>_surfaces.csv`` (optional): the learned policy over (time, wealth),
  averaged over seeds.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from merton.agents.policy import GaussianPolicy
from merton.evaluation.stats import iqm, stratified_bootstrap_ci
from merton.sweeps import collect_results, summarize
from merton.tasks import build_task
from merton.utils.config import ExperimentConfig

SURFACE_LOG_WEALTH = np.linspace(-0.5, 0.5, 11)
CURVE_METRICS = ("welfare_loss_bps", "policy_rmse", "action_0")


def sweep_group_keys(raw: dict) -> list[str]:
    """The configuration keys that distinguish groups of seeds in a sweep."""
    grid = (raw.get("sweep") or {}).get("grid") or {}
    return list(grid) or ["agent.algo"]


def load_run_config(run_dir: str | Path) -> ExperimentConfig:
    with open(Path(run_dir) / "config.yaml") as fh:
        return ExperimentConfig.from_dict(yaml.safe_load(fh))


def load_policy(run_dir: str | Path) -> GaussianPolicy:
    """Rebuild the trained policy of a run from its config and saved weights."""
    cfg = load_run_config(run_dir)
    env = build_task(cfg.task).make_env(1, seed=0)
    policy = GaussianPolicy(
        env.obs_dim,
        env.act_dim,
        hidden=cfg.agent.hidden,
        activation=cfg.agent.activation,
        init_std=cfg.agent.init_std,
        min_std=cfg.agent.min_std,
        learn_std=cfg.agent.learn_std,
        normalize_obs=cfg.agent.normalize_obs,
    )
    state = torch.load(Path(run_dir) / "policy.pt", weights_only=True)
    policy.load_state_dict(state["policy"])
    policy.eval()
    return policy


def _ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return float(values[0]), float("nan"), float("nan")
    return stratified_bootstrap_ci(values, n_boot=2000)


def _flat_config(run_dir: Path) -> dict:
    with open(run_dir / "config.yaml") as fh:
        return pd.json_normalize(yaml.safe_load(fh), sep=".").iloc[0].to_dict()


def summarize_actions(results: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Learned weight of every asset vs its optimal value, per configuration (IQM, 95% CI)."""
    n_assets = sum(1 for column in results.columns if column.startswith("optimal_"))
    rows = []
    for key, group in results.groupby(list(by), dropna=False, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        for k in range(n_assets):
            column = f"action_{k}"
            if column not in group or group[column].isna().all():
                continue
            values = group[column].dropna().to_numpy()
            point, lower, upper = _ci(values)
            optimal = float(group[f"optimal_{k}"].iloc[0])
            rows.append(
                {
                    **dict(zip(by, key, strict=True)),
                    "asset": k,
                    "optimal": optimal,
                    "learned_iqm": point,
                    "learned_ci_low": lower,
                    "learned_ci_high": upper,
                    "abs_error_iqm": float(iqm(np.abs(values - optimal))),
                    "n_runs": len(values),
                }
            )
    return pd.DataFrame(rows)


def collect_curves(
    sweep_dir: str | Path, by: Sequence[str], metrics: Sequence[str] = CURVE_METRICS
) -> pd.DataFrame:
    """Learning curves aggregated over seeds: IQM and 95% CI at every evaluation point."""
    frames = []
    for history_path in sorted(Path(sweep_dir).glob("*/history.csv")):
        if not (history_path.parent / "final.json").exists():
            continue  # unfinished run
        config = _flat_config(history_path.parent)
        history = pd.read_csv(history_path)
        for column in by:
            history[column] = config.get(column)
        frames.append(history)
    if not frames:
        return pd.DataFrame()
    histories = pd.concat(frames, ignore_index=True)

    rows = []
    for key, group in histories.groupby([*by, "iteration"], dropna=False, sort=False):
        row = dict(zip([*by, "iteration"], key, strict=True))
        row["episodes"] = int(group["episodes"].iloc[0])
        row["n_runs"] = len(group)
        for metric in metrics:
            point, lower, upper = _ci(group[metric].to_numpy())
            row.update({f"{metric}_iqm": point, f"{metric}_low": lower, f"{metric}_high": upper})
        rows.append(row)
    return pd.DataFrame(rows)


@torch.no_grad()
def collect_surfaces(
    sweep_dir: str | Path,
    by: Sequence[str],
    log_wealths: Sequence[float] = SURFACE_LOG_WEALTH,
) -> pd.DataFrame:
    """Learned policy on a (tau, log W) grid, averaged over seeds, per configuration."""
    rows = []
    for final_path in sorted(Path(sweep_dir).glob("*/final.json")):
        run_dir = final_path.parent
        config = _flat_config(run_dir)
        cfg = load_run_config(run_dir)
        task = build_task(cfg.task)
        policy = load_policy(run_dir)
        taus = torch.as_tensor(task.decision_taus, dtype=torch.float32)
        log_w = torch.as_tensor(np.asarray(log_wealths), dtype=torch.float32)
        tt, ww = torch.meshgrid(taus, log_w, indexing="ij")
        obs = torch.stack([tt.reshape(-1), ww.reshape(-1)], dim=-1)
        actions = policy.act(obs).numpy()
        for k in range(actions.shape[1]):
            for i, (tau, lw) in enumerate(obs.numpy()):
                rows.append(
                    {
                        **{column: config.get(column) for column in by},
                        "seed": cfg.seed,
                        "tau": float(tau),
                        "log_wealth": float(lw),
                        "asset": k,
                        "action": float(actions[i, k]),
                        "optimal": float(task.optimal_action[k]),
                    }
                )
    if not rows:
        return pd.DataFrame()
    surfaces = pd.DataFrame(rows)
    keys = [*by, "tau", "log_wealth", "asset"]
    aggregated = surfaces.groupby(keys, dropna=False, sort=False).agg(
        action_mean=("action", "mean"),
        action_std=("action", "std"),
        optimal=("optimal", "first"),
        n_runs=("action", "size"),
    )
    return aggregated.reset_index()


def export_sweep(
    raw: dict, sweep_dir: str | Path, export_dir: str | Path, *, surfaces: bool = False
) -> dict[str, Path]:
    """Write all summary tables of a sweep; returns {table name: path}."""
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    name = raw.get("name", "experiment")
    by = sweep_group_keys(raw)

    results = collect_results(sweep_dir)
    tables = {
        "runs": results,
        "summary": summarize(results, by),
        "actions": summarize_actions(results, by),
        "curves": collect_curves(sweep_dir, by),
    }
    if surfaces:
        tables["surfaces"] = collect_surfaces(sweep_dir, by)

    paths = {}
    for table, frame in tables.items():
        path = export_dir / f"{name}_{table}.csv"
        frame.to_csv(path, index=False, float_format="%.6g")
        paths[table] = path
    return paths
