"""Grid sweeps over configurations and seeds, run in parallel and resumable.

A sweep is declared inside an experiment file::

    sweep:
      seeds: [0, 1, 2]
      grid:
        agent.lr: [1.0e-4, 3.0e-4]
        task.gamma: [1.0, 2.0]

Keys joined by commas vary together instead of forming a product, e.g. to pair
each horizon with its number of decision dates::

      grid:
        task.horizon,task.n_steps: [[1.0, 4], [10.0, 40]]

Every grid point x seed becomes one run stored in ``<out_root>/<name>/<run_id>/``.
Finished runs (those with a ``final.json``) are skipped, so an interrupted sweep
can simply be restarted.
"""

from __future__ import annotations

import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from merton.evaluation.stats import iqm, stratified_bootstrap_ci


def grid_axes(grid: dict[str, list]) -> list[tuple[list[str], list[tuple]]]:
    """The axes of a sweep grid: (keys, values) pairs, several keys for a zipped entry."""
    axes = []
    for entry, values in grid.items():
        keys = [key.strip() for key in entry.split(",")]
        if len(keys) == 1:
            rows = [(value,) for value in values]
        else:
            rows = [tuple(value) for value in values]
            if any(len(row) != len(keys) for row in rows):
                raise ValueError(f"every value of {entry!r} must list {len(keys)} entries")
        axes.append((keys, rows))
    return axes


def grid_keys(grid: dict[str, list]) -> list[str]:
    """Every configuration key that a sweep grid varies, zipped entries split."""
    return [key for keys, _ in grid_axes(grid) for key in keys]


def expand_sweep(raw: dict) -> list[list[str]]:
    """List of override lists, one per (grid point, seed)."""
    spec = raw.get("sweep") or {}
    axes = grid_axes(spec.get("grid") or {})
    seeds = spec.get("seeds", [raw.get("seed", 0)])
    runs = []
    for point in itertools.product(*(rows for _, rows in axes)):
        overrides = [
            f"{key}={_fmt(value)}"
            for (keys, _), row in zip(axes, point, strict=True)
            for key, value in zip(keys, row, strict=True)
        ]
        for seed in seeds:
            runs.append([*overrides, f"seed={seed}"])
    return runs


def run_id(overrides: list[str]) -> str:
    """Directory name of a run, e.g. ``lr=0.0003__gamma=2__seed=0``."""
    parts = []
    for item in overrides:
        key, _, value = item.partition("=")
        parts.append(f"{key.split('.')[-1]}={value}")
    return "__".join(parts) or "default"


def _fmt(value) -> str:
    return yaml.safe_dump(value, default_flow_style=True).strip().removesuffix("...").strip()


def _worker(job: tuple[dict, list[str], str, str]) -> tuple[str, dict]:
    import torch

    from merton.training import run_experiment
    from merton.utils.config import build_config

    torch.set_num_threads(1)
    raw, overrides, out_dir, presets_dir = job
    cfg = build_config(raw, overrides, presets_dir)
    return out_dir, run_experiment(cfg, out_dir)


def run_sweep(
    raw: dict,
    out_root: str | Path,
    presets_dir: str | Path,
    workers: int | None = None,
    progress=print,
) -> Path:
    """Run every pending (grid point, seed) of the sweep; return the sweep directory."""
    sweep_dir = Path(out_root) / raw.get("name", "experiment")
    jobs = []
    for overrides in expand_sweep(raw):
        out_dir = sweep_dir / run_id(overrides)
        if not (out_dir / "final.json").exists():
            jobs.append((raw, overrides, str(out_dir), str(presets_dir)))
    total = len(expand_sweep(raw))
    progress(f"{sweep_dir.name}: {total - len(jobs)}/{total} runs already done, {len(jobs)} to go")

    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_worker, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), start=1):
            out_dir, final = future.result()
            progress(
                f"[{done}/{len(jobs)}] {Path(out_dir).name}: "
                f"loss {final['welfare_loss_bps']:.2f} bps, rmse {final['policy_rmse']:.3f}"
            )
    return sweep_dir


def collect_results(sweep_dir: str | Path) -> pd.DataFrame:
    """One row per finished run: flattened config (dotted columns) + final metrics."""
    rows = []
    for final_path in sorted(Path(sweep_dir).glob("*/final.json")):
        with open(final_path.parent / "config.yaml") as fh:
            config = pd.json_normalize(yaml.safe_load(fh), sep=".").iloc[0].to_dict()
        with open(final_path) as fh:
            final = json.load(fh)
        optimal = final.pop("optimal_action", None) or []
        final.update({f"optimal_{k}": value for k, value in enumerate(optimal)})
        rows.append({"run_id": final_path.parent.name, **config, **final})
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """IQM and 95% bootstrap CI of the welfare loss and policy RMSE for each group."""
    rows = []
    for key, group in results.groupby(by, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        loss, lo, hi = _iqm_ci(group["welfare_loss_bps"].to_numpy())
        rmse, rmse_lo, rmse_hi = _iqm_ci(group["policy_rmse"].to_numpy())
        rows.append(
            {
                **dict(zip(by, key, strict=True)),
                "n_runs": len(group),
                "loss_iqm_bps": loss,
                "loss_ci_low": lo,
                "loss_ci_high": hi,
                "rmse_iqm": rmse,
                "rmse_ci_low": rmse_lo,
                "rmse_ci_high": rmse_hi,
                "rmse_max": float(np.max(group["policy_rmse"])),
                "wealth_sensitivity_iqm": float(iqm(group["wealth_sensitivity"].to_numpy())),
                "train_time_mean_s": float(group["train_time_s"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("loss_iqm_bps").reset_index(drop=True)


def _iqm_ci(values: np.ndarray) -> tuple[float, float, float]:
    """IQM with a 95% stratified-bootstrap CI (no interval for a single run)."""
    if len(values) < 2:
        return float(values[0]), float("nan"), float("nan")
    return stratified_bootstrap_ci(values, n_boot=2000)
