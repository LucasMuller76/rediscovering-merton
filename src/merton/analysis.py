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
  mean-corrected policy of every agent trained with sampled actions;
* ``<name>_hedging.csv`` (optional, predictable-returns tasks): learned vs optimal,
  myopic and continuous-time weight over a grid of dates and Sharpe ratios;
* ``<name>_references.csv`` (optional): welfare loss of each task's reference
  strategies (e.g. the myopic investor), on the agents' final-evaluation shocks;
* ``<name>_exploration.csv`` (optional, consumption tasks): each configuration's
  welfare loss split into the part caused by exploration noise and the rest.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from merton.agents.policy import GaussianPolicy
from merton.benchmarks.closed_form import merton_fraction
from merton.evaluation.metrics import tau_wealth_grid, visited_states, welfare_loss
from merton.evaluation.stats import iqm, stratified_bootstrap_ci
from merton.markets.base import PolicyFn
from merton.markets.consumption import ConsumptionProblem
from merton.markets.kim_omberg import KimOmbergProblem
from merton.sweeps import collect_results, grid_keys, summarize
from merton.tasks import Task, build_task
from merton.utils.config import ExperimentConfig

SURFACE_LOG_WEALTH = np.linspace(-0.5, 0.5, 11)
CURVE_METRICS = ("welfare_loss_bps", "policy_rmse", "action_0")
PROFILE_PATHS = 2**12
PROFILE_SEED = 12345
HEDGING_SD = np.linspace(-2.0, 2.0, 9)  # Sharpe ratios probed, in stationary standard deviations
HEDGING_DATES = 21  # at most this many decision dates per run


def sweep_group_keys(raw: dict) -> list[str]:
    """The configuration keys that distinguish groups of seeds in a sweep.

    The grid keys, and the algorithm even when the sweep fixes it, so that every
    table says which algorithm it shows.
    """
    grid = (raw.get("sweep") or {}).get("grid") or {}
    keys = grid_keys(grid)
    return keys if "agent.algo" in keys else [*keys, "agent.algo"]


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
        obs, _ = tau_wealth_grid(task.decision_taus, log_wealths, extra=task.probe_state)
        actions = policy.act(obs).numpy()
        optimal = task.optimal_fn(obs).numpy()
        for k in range(actions.shape[1]):
            for i, (tau, lw) in enumerate(obs[:, :2].numpy()):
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


def exploration_best_response(task: Task, policy: GaussianPolicy) -> np.ndarray | None:
    """Mean actions (N, 2) of the best response to the policy's exploration noise.

    That is what an exact optimizer of the noisy objective would converge to
    (:func:`merton.benchmarks.exploration.noise_best_response`), given the policy's
    standard deviations. Only for single-asset consumption tasks; None otherwise.
    """
    from merton.benchmarks.exploration import noise_best_response

    problem = task.problem
    if not isinstance(problem, ConsumptionProblem) or problem.market.n_assets != 1:
        return None
    std = policy.std().detach().double().numpy()
    bounds = task.make_env(2, seed=0).consumption_bounds
    return noise_best_response(problem, float(std[-1]), float(std[0]), bounds)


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
    * ``best_response``: the best response to the run's exploration noise
      (:func:`exploration_best_response`), equal to the optimum for agents that do
      not explore and on tasks where noise does not move the best response;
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
        optimal = action_quantities(task, task.optimal_fn(states))
        stochastic, responses = learned, optimal
        if AGENTS[cfg.agent.algo].stochastic and isinstance(task.problem, ConsumptionProblem):
            std = float(policy.std()[-1])
            stochastic = action_quantities(task, actions, log_consumption_std=std)
            best = exploration_best_response(task, policy)
            if best is not None:  # one action per date: repeat it over the visited states
                table = torch.as_tensor(best, dtype=actions.dtype)
                responses = action_quantities(task, table.repeat_interleave(n_paths, dim=0))
        times = (1.0 - task.decision_taus) * env.horizon

        for name, values in learned.items():
            mean, best, noisy, response = (
                v.reshape(env.n_steps, -1).mean(1).numpy()
                for v in (values, optimal[name], stochastic[name], responses[name])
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
                        "best_response": float(response[k]),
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
        for column in ("learned", "stochastic_mean", "best_response"):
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


def collect_exploration_losses(sweep_dir: str | Path, by: Sequence[str]) -> pd.DataFrame:
    """Split the welfare loss of every stochastic consumption run: exploration vs the rest.

    The best response to a run's exploration noise (:func:`exploration_best_response`,
    with the run's learned standard deviations) is what an exact optimizer of the
    noisy objective would converge to. Its deterministic welfare loss, computed
    exactly, is the part of the run's loss that exploration causes; the residual (the
    run's Monte Carlo loss minus that part) is left to optimization and function
    approximation. Per configuration: IQM and 95% CI of the total, exploration and
    residual losses, and the IQM of the learned standard deviations.
    """
    from merton.agents import AGENTS
    from merton.benchmarks.exploration import gaussian_policy_value, welfare_loss_bps

    rows = []
    for final_path in sorted(Path(sweep_dir).glob("*/final.json")):
        run_dir = final_path.parent
        cfg = load_run_config(run_dir)
        task = build_task(cfg.task)
        if not AGENTS[cfg.agent.algo].stochastic:
            continue
        policy = load_policy(run_dir)
        best = exploration_best_response(task, policy)
        if best is None:
            continue
        bounds = task.make_env(2, seed=0).consumption_bounds
        value = gaussian_policy_value(task.problem, best[:, -1], best[:, 0], bounds=bounds)
        exploration = welfare_loss_bps(task.problem, value)
        loss = json.loads(final_path.read_text())["welfare_loss_bps"]
        std = policy.std().detach()
        config = _flat_config(run_dir)
        rows.append(
            {
                **{column: config.get(column) for column in by},
                "loss": loss,
                "exploration": exploration,
                "residual": loss - exploration,
                "risky_std": float(std[0]),
                "consumption_std": float(std[-1]),
            }
        )
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    out = []
    for key, group in frame.groupby(list(by), dropna=False, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = {**dict(zip(by, key, strict=True)), "n_runs": len(group)}
        for column in ("loss", "exploration", "residual"):
            point, lower, upper = _ci(group[column].to_numpy())
            row.update(
                {f"{column}_iqm_bps": point, f"{column}_ci_low": lower, f"{column}_ci_high": upper}
            )
        for column in ("risky_std", "consumption_std"):
            row[f"{column}_iqm"] = float(iqm(group[column].to_numpy()))
        out.append(row)
    return pd.DataFrame(out)


def hedging_dates(n_steps: int, max_dates: int = HEDGING_DATES) -> np.ndarray:
    """Evenly spaced decision dates (step indices), always with the first and the last."""
    stride = max(1, math.ceil((n_steps - 1) / max(1, max_dates - 1)))
    steps = list(range(0, n_steps, stride))
    if steps[-1] != n_steps - 1:
        steps.append(n_steps - 1)
    return np.asarray(steps)


@torch.no_grad()
def collect_hedging(
    sweep_dir: str | Path, by: Sequence[str], sd_grid: Sequence[float] = HEDGING_SD
) -> pd.DataFrame:
    """Learned vs optimal weight over (date, Sharpe ratio) on predictable-returns tasks.

    Every policy is evaluated at log W = 0 on :func:`hedging_dates` and at the Sharpe
    ratios X_bar + z s, s the stationary standard deviation of X. The learned weight is
    clipped to the leverage limit, as the environment does. Per configuration: IQM and
    95% CI over seeds of the learned weight and of the learned hedging demand (learned
    minus myopic weight), next to the exact discrete-time optimum (``optimal``), the
    one-period optimum (``myopic``), and Kim and Omberg's continuous-time optimum and
    myopic demand X / (gamma sigma) (``continuous``, ``continuous_myopic``).
    """
    from merton.benchmarks import kim_omberg as ko

    rows = []
    for final_path in sorted(Path(sweep_dir).glob("*/final.json")):
        run_dir = final_path.parent
        cfg = load_run_config(run_dir)
        problem = build_task(cfg.task).problem
        if not isinstance(problem, KimOmbergProblem):
            continue
        config = _flat_config(run_dir)
        market, n = problem.market, problem.n_steps
        steps, z = np.meshgrid(hedging_dates(n), np.asarray(sd_grid, np.float64), indexing="ij")
        steps, z = steps.ravel(), z.ravel()
        x = market.sharpe_mean + market.stationary_sd * z
        taus = 1.0 - steps / n
        obs = torch.as_tensor(np.column_stack([taus, np.zeros_like(x), x]), dtype=torch.float32)
        limit = cfg.task.max_leverage
        learned = load_policy(run_dir).act(obs)[:, 0].double().clamp(-limit, limit).numpy()

        sol = ko.discrete_solution(problem)
        intercept, slope = ko.myopic_coefficients(problem)
        columns = {
            "optimal": sol.intercept[steps] + sol.slope[steps] * x,
            "myopic": intercept + slope * x,
            "continuous": ko.continuous_policy(problem, problem.horizon * taus, x),
            "continuous_myopic": ko.continuous_myopic_demand(problem, x),
        }
        for i in range(len(x)):
            rows.append(
                {
                    **{column: config.get(column) for column in by},
                    "seed": cfg.seed,
                    "step": int(steps[i]),
                    "time": float(steps[i] * problem.dt),
                    "z": float(z[i]),
                    "x": float(x[i]),
                    "learned": float(learned[i]),
                    **{name: float(values[i]) for name, values in columns.items()},
                }
            )
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    keys = [*by, "step", "z"]
    out = []
    for key, group in frame.groupby(keys, dropna=False, sort=False):
        first = group.iloc[0]
        row = dict(zip(keys, key, strict=True))
        row.update({column: first[column] for column in ("time", "x", "optimal", "myopic")})
        row.update({column: first[column] for column in ("continuous", "continuous_myopic")})
        point, lower, upper = _ci(group["learned"].to_numpy())
        row.update({"learned_iqm": point, "learned_low": lower, "learned_high": upper})
        myopic = first["myopic"]
        row.update(
            {
                "hedging_iqm": point - myopic,
                "hedging_low": lower - myopic,
                "hedging_high": upper - myopic,
                "n_runs": len(group),
            }
        )
        out.append(row)
    return pd.DataFrame(out)


@torch.no_grad()
def collect_reference_losses(sweep_dir: str | Path, by: Sequence[str]) -> pd.DataFrame:
    """Welfare loss of every task's reference strategies, once per task configuration.

    The references are evaluated with the shocks of the agents' final evaluation
    (same number of paths and seed), so their losses pair with the agents' losses.
    """
    task_keys = [column for column in by if not column.startswith("agent.")]
    seen, rows = set(), []
    for final_path in sorted(Path(sweep_dir).glob("*/final.json")):
        run_dir = final_path.parent
        config = _flat_config(run_dir)
        key = tuple(config.get(column) for column in task_keys)
        if key in seen:
            continue
        seen.add(key)
        cfg = load_run_config(run_dir)
        task = build_task(cfg.task)
        for name, policy_fn in task.references.items():
            env = task.make_env(cfg.train.final_eval_paths, seed=cfg.train.eval_seed)
            result = welfare_loss(env, policy_fn, task.optimal_fn)
            rows.append(
                {
                    **dict(zip(task_keys, key, strict=True)),
                    "reference": name,
                    "loss_bps": result.loss_bps,
                    "stderr_bps": result.stderr_bps,
                }
            )
    return pd.DataFrame(rows)


def export_sweep(
    raw: dict,
    sweep_dir: str | Path,
    export_dir: str | Path,
    *,
    surfaces: bool = False,
    profiles: bool = False,
    corrected: bool = False,
    hedging: bool = False,
    exploration: bool = False,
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
    if hedging:
        tables["hedging"] = collect_hedging(sweep_dir, by)
        tables["references"] = collect_reference_losses(sweep_dir, by)
    if exploration:
        tables["exploration"] = collect_exploration_losses(sweep_dir, by)

    paths = {}
    for table, frame in tables.items():
        if frame.empty:
            continue
        path = export_dir / f"{name}_{table}.csv"
        frame.to_csv(path, index=False, float_format="%.6g")
        paths[table] = path
    return paths
