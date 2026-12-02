"""Run a grid sweep (grid points x seeds) in parallel, then summarize it.

Examples:
    uv run python scripts/sweep.py configs/tuning/ppo.yaml --workers 9
    uv run python scripts/sweep.py configs/tuning/ppo.yaml --summary-only
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from merton.sweeps import collect_results, run_sweep, summarize
from merton.utils.config import load_raw

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, help="experiment YAML file with a 'sweep' section")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "runs")
    parser.add_argument("--summary-only", action="store_true", help="skip training")
    args = parser.parse_args()

    raw = load_raw(args.config)
    sweep_dir = args.out / raw.get("name", "experiment")
    if not args.summary_only:
        run_sweep(raw, args.out, ROOT / "configs" / "agents", workers=args.workers)

    results = collect_results(sweep_dir)
    grid_keys = list((raw.get("sweep") or {}).get("grid", {}))
    summary = summarize(results, grid_keys or ["agent.algo"])

    # Small, versioned records of every sweep (raw runs stay out of git).
    export_dir = ROOT / "results" / "summary"
    export_dir.mkdir(parents=True, exist_ok=True)
    name = raw.get("name", "experiment")
    results.to_csv(export_dir / f"{name}_runs.csv", index=False)
    summary.to_csv(export_dir / f"{name}_summary.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"\nsaved {export_dir / f'{name}_runs.csv'} and {export_dir / f'{name}_summary.csv'}")


if __name__ == "__main__":
    main()
