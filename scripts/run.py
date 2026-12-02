"""Train one agent on one task and save the run.

Examples:
    uv run python scripts/run.py configs/dev.yaml
    uv run python scripts/run.py configs/dev.yaml --set agent.algo=a2c seed=3
"""

from __future__ import annotations

import argparse
from pathlib import Path

from merton.sweeps import run_id
from merton.training import run_experiment
from merton.utils.config import build_config, load_raw

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, help="experiment YAML file")
    parser.add_argument("--set", nargs="*", default=[], dest="overrides", metavar="KEY=VALUE")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "runs")
    args = parser.parse_args()

    cfg = build_config(load_raw(args.config), args.overrides, ROOT / "configs" / "agents")
    overrides = [o for o in args.overrides if not o.startswith("seed=")] + [f"seed={cfg.seed}"]
    out_dir = args.out / cfg.name / run_id(overrides)
    print(f"{cfg.name} | {cfg.agent.algo} | seed {cfg.seed} -> {out_dir}")

    def log(row: dict) -> None:
        actions = " ".join(f"{v:+.3f}" for k, v in row.items() if k.startswith("action_"))
        print(
            f"it {row['iteration']:5d} | episodes {row['episodes']:>9,d} | "
            f"loss {row['welfare_loss_bps']:8.2f} ± {row['welfare_stderr_bps']:.2f} bps | "
            f"rmse {row['policy_rmse']:.3f} | action [{actions}]"
        )

    final = run_experiment(cfg, out_dir, log_fn=log)
    print(
        f"final: loss {final['welfare_loss_bps']:.2f} ± {final['welfare_stderr_bps']:.2f} bps, "
        f"rmse {final['policy_rmse']:.4f}, optimal action {final['optimal_action']}"
    )


if __name__ == "__main__":
    main()
