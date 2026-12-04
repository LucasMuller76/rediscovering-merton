"""Training loop, periodic evaluation and on-disk experiment records."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from merton.agents import Agent, make_agent
from merton.evaluation.metrics import (
    policy_rmse,
    visited_states,
    wealth_sensitivity,
    welfare_loss,
)
from merton.markets.base import PolicyFn
from merton.tasks import Task, build_task
from merton.utils.config import ExperimentConfig
from merton.utils.seeding import seed_everything

PROBE_LOG_WEALTH = np.linspace(-0.5, 0.5, 11)
RMSE_PATHS = 4096


@dataclass
class TrainResult:
    history: list[dict]
    final: dict
    agent: Agent
    task: Task


def evaluate(task: Task, policy_fn: PolicyFn, n_paths: int, seed: int) -> dict[str, float]:
    """Welfare loss and policy diagnostics of a deterministic policy.

    A fixed ``seed`` gives the same market shocks at every call, so evaluations
    of different checkpoints and of different algorithms are paired comparisons.
    """
    welfare = welfare_loss(task.make_env(n_paths, seed), policy_fn, task.optimal_fn)
    states = visited_states(task.make_env(min(n_paths, RMSE_PATHS), seed), task.optimal_fn)
    with torch.no_grad():
        mean_action = policy_fn(states).mean(0).tolist()
    out = {
        "welfare_loss_bps": welfare.loss_bps,
        "welfare_stderr_bps": welfare.stderr_bps,
        "log_ce": welfare.log_ce_policy,
        "policy_rmse": policy_rmse(policy_fn, task.optimal_fn, states),
        "wealth_sensitivity": wealth_sensitivity(
            policy_fn, task.decision_taus, PROBE_LOG_WEALTH, extra=task.probe_state
        ),
    }
    out.update({f"action_{k}": a for k, a in enumerate(mean_action)})
    return out


def train(cfg: ExperimentConfig, log_fn: Callable[[dict], None] | None = None) -> TrainResult:
    seed_everything(cfg.seed)
    task = build_task(cfg.task)
    env = task.make_env(cfg.agent.batch_size, cfg.seed, training=True)
    agent = make_agent(cfg.agent, env, seed=cfg.seed)
    n_iter, batch = cfg.train.iterations, cfg.agent.batch_size

    history: list[dict] = []
    stats: dict[str, float] = {}
    train_time = 0.0
    for it in range(n_iter + 1):
        if it % cfg.train.eval_every == 0 or it == n_iter:
            row = {"iteration": it, "episodes": it * batch, "train_time_s": train_time}
            row.update(evaluate(task, agent.act, cfg.train.eval_paths, cfg.train.eval_seed))
            row.update(stats)
            history.append(row)
            if log_fn is not None:
                log_fn(row)
        if it == n_iter:
            break
        if cfg.agent.anneal_lr:
            agent.set_lr_fraction(1.0 - it / n_iter)
        start = time.perf_counter()
        stats = agent.train_iteration()
        train_time += time.perf_counter() - start

    final = evaluate(task, agent.act, cfg.train.final_eval_paths, cfg.train.eval_seed)
    final.update(
        iterations=n_iter,
        episodes=n_iter * batch,
        train_time_s=train_time,
        optimal_action=None if task.optimal_action is None else task.optimal_action.tolist(),
    )
    return TrainResult(history=history, final=final, agent=agent, task=task)


def run_experiment(
    cfg: ExperimentConfig, out_dir: str | Path, log_fn: Callable[[dict], None] | None = None
) -> dict:
    """Train and write config.yaml, history.csv, final.json and policy.pt to ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False)

    result = train(cfg, log_fn)
    pd.DataFrame(result.history).to_csv(out_dir / "history.csv", index=False)
    torch.save(result.agent.state_dict(), out_dir / "policy.pt")
    # final.json is written last: its presence marks a completed run.
    with open(out_dir / "final.json", "w") as fh:
        json.dump(result.final, fh, indent=2)
    return result.final
