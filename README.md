# Rediscovering Merton

**How close does model-free policy gradient come to optimal portfolio and consumption rules?**

[Paper (PDF)](paper/main.pdf) · [Results](#results) · [Reproduce](#reproduce) · [Citation](#citation)

Classical portfolio theory gives exact answers to a family of investment problems: how much to hold in risky assets, how much to consume, and how both change with risk aversion, horizon and market conditions. This project trains policy-gradient agents (REINFORCE, A2C and PPO, written from scratch in PyTorch) that **never see the market model** on exact simulators of four such problems, and measures how far their policies are from the known optimum, as a certainty-equivalent welfare loss.

- **What they learn.** The agents recover Merton's fraction to within 2% (losses below 1 basis point per year), learn to short an asset with a positive risk premium when it hedges another, and learn most of the intertemporal hedging demand when returns are predictable.
- **Where they fail.** In the consumption problem they lose 60–780 bps per year. Policy gradient optimizes the noisy policy it explores with, so it converges to the *best response to its own exploration noise*. In the terminal-wealth problems that best response is the optimum; with consumption it consumes too little. Computed exactly, it explains most of the loss, and a smaller exploration noise brings the losses down to 3–15 bps.
- **Why it is not the network.** A model-based reference that trains the same network by differentiating through the simulator loses at most 1.2 bps per year on every task. The gap is the price of not knowing the model.

## Benchmarks

| Problem | Reference | Optimal policy |
|---|---|---|
| Single risky asset | Merton (1969) | $\pi^* = \frac{\mu - r}{\gamma \sigma^2}$ |
| Correlated assets | Merton (1969) | $\pi^* = \frac{1}{\gamma} \Sigma^{-1} (\mu - r\mathbf{1})$ |
| Consumption and investment | Merton (1969, 1971) | Constant $\pi^*$, consumption rate rising over time |
| Predictable returns | Kim & Omberg (1996) | Myopic demand + intertemporal hedging demand |

The simulators have no discretization error, and each problem's optimal policy is derived exactly for the discrete-time environment the agents act in, in closed form or by an exact backward recursion.

```mermaid
flowchart LR
    MK["Markets<br/>merton.markets"] --> ENV["Exact simulators<br/>P1–P4"]
    ENV <-->|"actions, rewards"| AG["Agents<br/>REINFORCE · A2C · PPO<br/>pathwise reference"]
    AG -->|"trained policy"| EV["Evaluation<br/>welfare loss, 10 seeds"]
    BM["Benchmarks<br/>exact optimal policies"] -->|"optimal policy"| EV
    EV --> RS["results/summary"]
    RS --> FG["Figures"]
    FG --> PP["Paper"]
```

## Results

Welfare loss in basis points per year (interquartile mean over 10 seeds; the paper adds 95% stratified-bootstrap confidence intervals). Consumption tasks use a time-preference rate of 2%, predictable-returns tasks a correlation of −0.93. Hyperparameters are tuned once on the single-asset task with γ = 2 and then frozen for every experiment.

![Welfare loss of every algorithm across the benchmark tasks](assets/e5_overview.png)

| Task | REINFORCE | A2C | PPO | Pathwise (model-based) |
|---|---:|---:|---:|---:|
| One risky asset, γ = 2 | 0.18 | 0.18 | 0.13 | 0.03 |
| Correlated pair, optimal short sale | 1.8 | 1.8 | 0.9 | 0.16 |
| One-factor market, 10 assets | 11.0 | 11.0 | 8.5 | 0.19 |
| Consumption, γ = 2 | 109 | 109 | 214 | 0.04 |
| Consumption, γ = 5 | 648 | 648 | 780 | 0.29 |
| Predictable returns, 5 years | 34.3 | 34.3 | 11.6 | 0.29 |
| Predictable returns, 20 years | 41.8 | 41.8 | 13.3 | 1.14 |

With predictable returns, a myopic investor, who times the market but does not hedge, loses 63 bps per year over 5 years and 128 over 20. A2C coincides with REINFORCE because tuning selected GAE λ = 1.

![The learned consumption follows the best response to the exploration noise](assets/e3_exploration_bias.png)

In the consumption problem (γ = 2 above), the learned consumption (colored, solid) tracks the exact best response to each agent's exploration noise (dotted) rather than the optimum (black). The paper derives this best response, shows that it holds the optimal portfolio in every problem, and splits each loss into a part due to exploration and a residual. It also reports the ablations of the exploration noise, the GAE λ and the training budget.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/); compiling the paper also needs [tectonic](https://tectonic-typesetting.github.io/).

```bash
make install      # create .venv and install dependencies
make test         # run the test suite
make lint         # ruff checks

# Train one agent (reinforce | a2c | ppo | pathwise) on the development task
uv run python scripts/run.py configs/dev.yaml --set agent.algo=ppo seed=0

make figures      # regenerate every figure from the committed tables, no training needed
make paper        # compile the paper to paper/main.pdf
make reproduce    # every experiment from scratch, then the figures (about 14 h on 10 CPU cores)
```

`make reproduce` runs the development task, experiments E1–E4 and the ablations with the frozen hyperparameters in [`configs/agents/`](configs/agents); `make tune` reruns the hyperparameter search. Sweeps run in parallel and skip finished runs on restart. Raw runs go to `results/runs/` and aggregated tables to `results/summary/`.

## Citation

```bibtex
@misc{muller2026merton,
  author       = {M{\"u}ller de Azevedo, Lucas},
  title        = {Rediscovering Merton: How Close Does Model-Free Policy Gradient Come to Optimal Portfolio and Consumption Rules?},
  year         = {2026},
  howpublished = {\url{https://github.com/LucasMuller76/rediscovering-merton}}
}
```

## License

[MIT](LICENSE)
