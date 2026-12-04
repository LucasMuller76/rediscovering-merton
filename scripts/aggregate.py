"""Re-export the summary tables of finished sweeps (no training).

Examples:
    uv run python scripts/aggregate.py configs/experiments/e1_gamma.yaml --surfaces
    uv run python scripts/aggregate.py configs/experiments/e3_*.yaml --profiles --corrected
    uv run python scripts/aggregate.py configs/experiments/*.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from merton.analysis import export_sweep
from merton.utils.config import load_raw

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("configs", type=Path, nargs="+", help="experiment YAML files")
    parser.add_argument("--runs", type=Path, default=ROOT / "results" / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "summary")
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

    for config in args.configs:
        raw = load_raw(config)
        sweep_dir = args.runs / raw.get("name", "experiment")
        if not sweep_dir.exists():
            print(f"skip {config}: no runs in {sweep_dir}")
            continue
        paths = export_sweep(
            raw,
            sweep_dir,
            args.out,
            surfaces=args.surfaces,
            profiles=args.profiles,
            corrected=args.corrected,
            hedging=args.hedging,
            exploration=args.exploration,
        )
        print(f"{raw.get('name')}: " + ", ".join(p.name for p in paths.values()))


if __name__ == "__main__":
    main()
