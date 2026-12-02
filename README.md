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

## License

[MIT](LICENSE)
