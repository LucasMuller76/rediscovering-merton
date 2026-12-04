# Rediscovering Merton

**Can model-free reinforcement learning recover optimal portfolio and consumption rules?**

Classical portfolio theory gives exact answers to a family of investment problems: how much to hold in risky assets, how much to consume, and how these decisions change with risk aversion, horizon and market conditions. This project trains policy-gradient agents (REINFORCE, A2C and PPO, implemented from scratch in PyTorch) that **never see the market model**, and measures how closely they recover those known optimal strategies.

> 🚧 Work in progress: the accompanying paper is still to come.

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

make tune         # hyperparameter search on the development task
make dev          # frozen hyperparameters, 10 seeds per algorithm
make e1 e2 e3 e4  # experiments E1 to E4 (raw runs in results/runs/, tables in results/summary/)
make figures      # regenerate every figure from the committed tables, no training needed
make reproduce    # dev task + E1 to E4 from scratch, then the figures (about 10 h on 10 CPU cores)
```

Hyperparameters are tuned once on the development task (single asset, γ = 2) using seeds that are never reported, then frozen in [`configs/agents/`](configs/agents) for every experiment.

## Results (v0.3.0)

Each configuration is trained with 10 seeds, and results are interquartile means (IQM) with 95% stratified-bootstrap confidence intervals. The welfare loss is the certainty-equivalent return the investor gives up by following the learned policy instead of the optimal one.

**Terminal wealth (E1, E2).** Merton's problem with one and several risky assets: CRRA utility of terminal wealth, a one-year horizon and monthly rebalancing.

![Learned vs. optimal risky share across risk aversion](assets/e1_gamma_sweep.png)

- **One risky asset (E1).** Across risk aversion γ from 1 to 8 and a grid of expected returns and volatilities, all three model-free algorithms recover Merton's fraction to within 2%. Every welfare loss is below 1 basis point per year.
- **Correlated assets (E2).** The agents learn to short an asset with a positive risk premium when hedging calls for it. With the same budget of 2 million simulated episodes, the loss of the model-free agents grows from about 0.5 bps per year with 2 assets to about 10 bps with 10 assets, and their learning curves have not yet flattened. The model-based pathwise reference stays below 0.2 bps.
- With the tuned λ = 1, A2C's advantage estimate is REINFORCE's return minus a learned baseline, so their results nearly coincide.

![Learned portfolio weights vs. the Merton portfolio](assets/e2_weights.png)

**Consumption (E3).** Merton (1971) over ten years with quarterly decisions: the investor also consumes, with CRRA utility of consumption discounted at rate ρ, plus a bequest. The optimal consumption rate rises from about 10% to 80% of wealth per year.

![Learned vs. optimal consumption over the horizon](assets/e3_consumption_profiles.png)

- **γ ≤ 2.** The agents learn the Merton risky share (within 1.5%) and the rising shape of the consumption path, but they consume too little. Policy gradient trains the stochastic policy it explores with, and the mean action, which is what gets evaluated, consumes about 70% of the optimum (60% for PPO), for a loss of 60–220 bps per year. Shifting the log-consumption action up by half its exploration variance, so that the mean action consumes what the stochastic policy consumes on average, cuts these losses about tenfold, to 2–30 bps.
- **γ = 5.** Here the expected utility of a randomized consumption stream is dominated by its rare low draws, so exploration is far more costly, and the agents fail. They consume 35–45% of the optimum, lose 640–780 bps per year, and their losses grow during training. REINFORCE and A2C also end with less than half of the optimal risky share.
- The model-based pathwise reference stays below 0.5 bps per year in every configuration.

**Predictable returns (E4).** Kim and Omberg (1996): the stock's Sharpe ratio mean-reverts, and its shocks are correlated with stock returns. The market is calibrated as in Wachter (2002), with a correlation of −0.93, also run at −0.5 and 0. Risk aversion γ = 2, quarterly decisions, horizons of 1 to 20 years. Besides the myopic demand, which times the market, the optimal investor holds an intertemporal hedging demand that grows with the horizon and the correlation. At correlation −0.93, a 20-year investor at the average Sharpe ratio holds 198% of wealth in the stock, 81 points more than a myopic investor.

![Learned vs. optimal hedging demand across horizons](assets/e4_hedging_horizon.png)

- **The agents learn the hedging demand.** At correlation −0.93, at the start of the horizon and the average Sharpe ratio, PPO's hedging demand is within 0.06 of the optimum. A2C and REINFORCE, which again nearly coincide, overshoot it by 0.10–0.16. A myopic investor loses 63–128 bps per year over 5 to 20 years. PPO loses 12–13 bps, A2C and REINFORCE 34–42 bps, and the pathwise reference less than 1.2 bps.
- **Where they fall short.** At the start of the horizon and two standard deviations above the average Sharpe ratio, where the optimal weight is about 6, the learned policies flatten out. PPO holds 0.7–1.0 less than the optimum, and A2C and REINFORCE hold 1.1–1.5 less, about the myopic weight. The agents also keep hedging until the end. In the last quarter of a 20-year horizon the optimal hedging demand is zero, but at the average Sharpe ratio PPO's is still 0.46 and that of A2C and REINFORCE 0.64.
- **Weak hedging motives.** With no correlation the myopic policy is all but optimal, yet the model-free agents still lose 5–12 bps per year. At correlation −0.5, hedging is worth only 10–15 bps over 5 to 20 years. PPO (8–9 bps) does slightly better than the myopic investor, and A2C and REINFORCE (18–19 bps) do worse.

## License

[MIT](LICENSE)
