# Rediscovering Merton

**Can model-free reinforcement learning recover optimal portfolio and consumption rules?**

Classical portfolio theory gives exact answers to a family of investment problems: how much to hold in risky assets, how much to consume, and how these decisions change with risk aversion, horizon and market conditions. This project trains policy-gradient agents (REINFORCE, A2C and PPO, implemented from scratch in PyTorch) that **never see the market model**, and measures how closely they recover those known optimal strategies.

> 🚧 Work in progress. Results and the accompanying paper will be added as the milestones below are completed.

## Benchmarks

| Problem | Reference | Optimal policy |
|---|---|---|
| Single risky asset | Merton (1969) | $\pi^* = \frac{\mu - r}{\gamma \sigma^2}$ |
| Correlated assets | Merton (1969) | $\pi^* = \frac{1}{\gamma} \Sigma^{-1} (\mu - r\mathbf{1})$ |
| Consumption and investment | Merton (1971) | Constant $\pi^*$, time-varying consumption rate |
| Predictable returns | Kim & Omberg (1996) | Myopic demand + intertemporal hedging demand |

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
make install   # create .venv and install dependencies
make test      # run the test suite
make lint      # ruff checks
```

## Usage

```bash
# Train one agent (reinforce | a2c | ppo | pathwise) on the development task
uv run python scripts/run.py configs/dev.yaml --set agent.algo=ppo seed=0

# Run a sweep (grid x seeds) in parallel; finished runs are skipped on restart
uv run python scripts/sweep.py configs/dev.yaml

make tune      # hyperparameter search on the development task
make dev       # frozen hyperparameters, 10 seeds per algorithm
```

Hyperparameters are tuned once on the development task (single asset, γ = 2) using seeds that are never reported, then frozen in [`configs/agents/`](configs/agents) for every experiment.

## License

[MIT](LICENSE)
