"""Run a grid sweep (grid points x seeds) in parallel, then summarize it.

Examples:
    uv run python scripts/sweep.py configs/tuning/ppo.yaml --workers 9
    uv run python scripts/sweep.py configs/experiments/e1_gamma.yaml --surfaces
    uv run python scripts/sweep.py configs/experiments/e3_consumption.yaml --profiles --corrected
    uv run python scripts/sweep.py configs/experiments/e4_predictability.yaml --hedging
    uv run python scripts/sweep.py configs/experiments/a1_exploration.yaml --profiles --exploration
    uv run python scripts/sweep.py configs/dev.yaml --summary-only
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from merton.analysis import export_sweep
from merton.sweeps import run_sweep
from merton.utils.config import load_raw

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, help="experiment YAML file with a 'sweep' section")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "runs")
    parser.add_argument("--summary-only", action="store_true", help="skip training")
    parser.add_argument("--surfaces", action="store_true", help="also export policy surfaces")
    parser.add_argument(
        "--profiles", action="store_true", help="also export the policy at each decision date"
    )
    parser.add_argument(
        "--corrected",
        action="store_true",
        help="also evaluate the mean-corrected policies (consumption tasks)",
    )
    parser.add_argument(
        "--hedging",
        action="store_true",
        help="also export hedging demands and reference losses (predictable-returns tasks)",
    )
    parser.add_argument(
        "--exploration",
        action="store_true",
        help="also split welfare losses into exploration and the rest (consumption tasks)",
    )
    args = parser.parse_args()

    raw = load_raw(args.config)
    sweep_dir = args.out / raw.get("name", "experiment")
    if not args.summary_only:
        run_sweep(raw, args.out, ROOT / "configs" / "agents", workers=args.workers)

    # Small, versioned records of every sweep (raw runs stay out of git).
    paths = export_sweep(
        raw,
        sweep_dir,
        ROOT / "results" / "summary",
        surfaces=args.surfaces,
        profiles=args.profiles,
        corrected=args.corrected,
        hedging=args.hedging,
        exploration=args.exploration,
    )
    summary = pd.read_csv(paths["summary"])
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("\nsaved " + ", ".join(str(p.relative_to(ROOT)) for p in paths.values()))


if __name__ == "__main__":
    main()
