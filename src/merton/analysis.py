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
  averaged over seeds;
* ``<name>_profiles.csv`` (optional): learned vs optimal policy at each decision
  date, in economic units (risky weights, consumption rate per year);
* ``<name>_corrected.csv`` (optional, consumption tasks): welfare loss of the
  mean-corrected policy of every agent trained with sampled actions.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from merton.agents.policy import GaussianPolicy
from merton.benchmarks.closed_form import merton_fraction
from merton.evaluation.metrics import visited_states, welfare_loss
from merton.evaluation.stats import iqm, stratified_bootstrap_ci
from merton.markets.base import PolicyFn
from merton.markets.consumption import ConsumptionProblem
from merton.sweeps import collect_results, summarize
from merton.tasks import Task, build_task
from merton.utils.config import ExperimentConfig

SURFACE_LOG_WEALTH = np.linspace(-0.5, 0.5, 11)
CURVE_METRICS = ("welfare_loss_bps", "policy_rmse", "action_0")
PROFILE_PATHS = 2**12
PROFILE_SEED = 12345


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


def add_portfolio_optima(results: pd.DataFrame, sweep_dir: str | Path) -> pd.DataFrame:
    """Record pi* as the optimal risky weights of consumption runs.

    The optimal consumption rate changes with time, so a consumption run stores no
    optimal action; its optimal risky weights are still the constant pi*, which lets
    :func:`summarize_actions` compare them as on terminal-wealth tasks.
    """
    if results.empty or "task.kind" not in results:
        return results
    results = results.copy()
    for row in np.flatnonzero(results["task.kind"].to_numpy() == "consumption"):
        cfg = load_run_config(Path(sweep_dir) / results["run_id"].iloc[row])
        problem = build_task(cfg.task).problem
        for k, weight in enumerate(merton_fraction(problem.market, problem.gamma)):
            results.loc[results.index[row], f"optimal_{k}"] = float(weight)
    return results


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
        optimal = task.optimal_fn(obs).numpy()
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
                        "optimal": float(optimal[i, k]),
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


def action_quantities(
    task: Task, actions: torch.Tensor, log_consumption_std: float | None = None
) -> dict[str, torch.Tensor]:
    """The components of an action in economic units, by name.

    ``pi_k`` is the weight of risky asset k; on consumption tasks, ``consumption``
    is the consumption rate in fractions of wealth per year. Given the policy's
    standard deviation of the (log) consumption action, the consumption rate is the
    *mean* of the resulting lognormal rate, exp(u + std^2 / 2) / T, instead of the
    rate at the mean action, exp(u) / T (its median).
    """
    problem = task.problem
    if isinstance(problem, ConsumptionProblem):
        n = problem.market.n_assets
        named = {f"pi_{k}": actions[..., k] for k in range(n)}
        u = actions[..., n]
        if log_consumption_std is not None:
            u = u + 0.5 * log_consumption_std**2
        named["consumption"] = problem.consumption_rate(u)
        return named
    return {f"pi_{k}": actions[..., k] for k in range(actions.shape[-1])}


@torch.no_grad()
def collect_profiles(
    sweep_dir: str | Path,
    by: Sequence[str],
    n_paths: int = PROFILE_PATHS,
    seed: int = PROFILE_SEED,
) -> pd.DataFrame:
    """Learned vs optimal policy at each decision date, aggregated over seeds.

    At every date the actions are averaged over the states that the optimal policy
    visits (the same shocks for every run), then summarized by IQM and 95% CI over
    seeds. Columns:

    * ``learned``: the deterministic policy (mean action), as evaluated everywhere;
    * ``stochastic_mean``: for agents trained with sampled actions, the average
      consumption rate of the stochastic policy, exp(u + std^2 / 2) / T, which is
      what the policy gradient actually optimizes (equal to ``learned`` otherwise);
    * ``optimal`` and, on consumption tasks, ``continuous``: the exact discrete-time
      optimum and Merton's (1971) continuous-time consumption rate.
    """
    from merton.agents import AGENTS
    from merton.benchmarks.consumption import continuous_consumption_rate

    rows = []
    for final_path in sorted(Path(sweep_dir).glob("*/final.json")):
        run_dir = final_path.parent
        config = _flat_config(run_dir)
        cfg = load_run_config(run_dir)
        task = build_task(cfg.task)
        env = task.make_env(n_paths, seed=seed)
        states = visited_states(env, task.optimal_fn)  # step-major: (n_steps * n_paths, obs)
        policy = load_policy(run_dir)
        actions = policy.act(states)
        learned = action_quantities(task, actions)
        stochastic = learned
        if AGENTS[cfg.agent.algo].stochastic and isinstance(task.problem, ConsumptionProblem):
            std = float(policy.std()[-1])
            stochastic = action_quantities(task, actions, log_consumption_std=std)
        optimal = action_quantities(task, task.optimal_fn(states))
        times = (1.0 - task.decision_taus) * env.horizon

        for name, values in learned.items():
            mean, best, noisy = (
                v.reshape(env.n_steps, -1).mean(1).numpy()
                for v in (values, optimal[name], stochastic[name])
            )
            if name == "consumption":
                continuous = continuous_consumption_rate(task.problem, times)
            else:
                continuous = best
            for k in range(env.n_steps):
                rows.append(
                    {
                        **{column: config.get(column) for column in by},
                        "seed": cfg.seed,
                        "step": k,
                        "time": float(times[k]),
                        "quantity": name,
                        "learned": float(mean[k]),
                        "stochastic_mean": float(noisy[k]),
                        "optimal": float(best[k]),
                        "continuous": float(continuous[k]),
                    }
                )
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    keys = [*by, "quantity", "step"]
    out = []
    for key, group in frame.groupby(keys, dropna=False, sort=False):
        first = group.iloc[0]
        row = {
            **dict(zip(keys, key, strict=True)),
            "time": first["time"],
            "optimal": first["optimal"],
            "continuous": first["continuous"],
        }
        for column in ("learned", "stochastic_mean"):
            point, lower, upper = _ci(group[column].to_numpy())
            row.update({f"{column}_iqm": point, f"{column}_low": lower, f"{column}_high": upper})
        row["n_runs"] = len(group)
        out.append(row)
    return pd.DataFrame(out)


def mean_corrected_policy(task: Task, policy: GaussianPolicy) -> PolicyFn:
    """The deterministic policy that consumes what the stochastic policy consumes on average.

    The consumption action u enters as exp(u). With Gaussian exploration noise of
    standard deviation s, the stochastic policy therefore consumes exp(u + s z) / T,
    whose mean is exp(u + s^2 / 2) / T, while its mean action consumes the median,
    exp(u) / T. Shifting u by s^2 / 2 deploys the mean instead. The risky weights
    enter the wealth dynamics linearly and are left unchanged.
    """
    n = task.problem.market.n_assets
    shift = 0.5 * float(policy.std().detach()[n]) ** 2

    def corrected(obs: torch.Tensor) -> torch.Tensor:
        actions = policy.act(obs).clone()
        actions[:, n] += shift
        return actions

    return corrected


@torch.no_grad()
def collect_corrected_losses(sweep_dir: str | Path, by: Sequence[str]) -> pd.DataFrame:
    """Welfare loss of the mean-corrected policy of every stochastic consumption run.

    Each run is evaluated on the shocks of its final evaluation, so the corrected
    loss pairs with the run's ``welfare_loss_bps``. Per configuration: IQM and 95%
    CI of the corrected loss, and the IQM of the consumption action's std.
    """
    from merton.agents import AGENTS

    rows = []
    for final_path in sorted(Path(sweep_dir).glob("*/final.json")):
        run_dir = final_path.parent
        cfg = load_run_config(run_dir)
        task = build_task(cfg.task)
        if not (AGENTS[cfg.agent.algo].stochastic and isinstance(task.problem, ConsumptionProblem)):
            continue
        policy = load_policy(run_dir)
        env = task.make_env(cfg.train.final_eval_paths, seed=cfg.train.eval_seed)
        result = welfare_loss(env, mean_corrected_policy(task, policy), task.optimal_fn)
        config = _flat_config(run_dir)
        rows.append(
            {
                **{column: config.get(column) for column in by},
                "loss_bps": result.loss_bps,
                "consumption_std": float(policy.std()[task.problem.market.n_assets]),
            }
        )
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    out = []
    for key, group in frame.groupby(list(by), dropna=False, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        point, lower, upper = _ci(group["loss_bps"].to_numpy())
        out.append(
            {
                **dict(zip(by, key, strict=True)),
                "n_runs": len(group),
                "loss_iqm_bps": point,
                "loss_ci_low": lower,
                "loss_ci_high": upper,
                "consumption_std_iqm": float(iqm(group["consumption_std"].to_numpy())),
            }
        )
    return pd.DataFrame(out)


def export_sweep(
    raw: dict,
    sweep_dir: str | Path,
    export_dir: str | Path,
    *,
    surfaces: bool = False,
    profiles: bool = False,
    corrected: bool = False,
) -> dict[str, Path]:
    """Write all summary tables of a sweep; returns {table name: path}.

    Tables that would be empty (e.g. corrected losses on a terminal-wealth task) are
    skipped.
    """
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    name = raw.get("name", "experiment")
    by = sweep_group_keys(raw)

    results = add_portfolio_optima(collect_results(sweep_dir), sweep_dir)
    tables = {
        "runs": results,
        "summary": summarize(results, by),
        "actions": summarize_actions(results, by),
        "curves": collect_curves(sweep_dir, by),
    }
    if surfaces:
        tables["surfaces"] = collect_surfaces(sweep_dir, by)
    if profiles:
        tables["profiles"] = collect_profiles(sweep_dir, by)
    if corrected:
        tables["corrected"] = collect_corrected_losses(sweep_dir, by)

    paths = {}
    for table, frame in tables.items():
        if frame.empty:
            continue
        path = export_dir / f"{name}_{table}.csv"
        frame.to_csv(path, index=False, float_format="%.6g")
        paths[table] = path
    return paths
