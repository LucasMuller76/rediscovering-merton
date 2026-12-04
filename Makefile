.PHONY: install test lint format check tune dev e1 e2 e3 e4 ablations aggregate figures paper reproduce

EXP := configs/experiments

install:  ## Create the virtual environment and install all dependencies
	uv sync

test:  ## Run the test suite
	uv run pytest

lint:  ## Check style and formatting
	uv run ruff check .
	uv run ruff format --check .

format:  ## Auto-fix lint issues and format the code
	uv run ruff check --fix .
	uv run ruff format .

check: lint test  ## Everything CI runs

tune:  ## Hyperparameter search on the development task (results/summary/tune_*.csv)
	for algo in pathwise reinforce a2c ppo; do \
		uv run python scripts/sweep.py configs/tuning/$$algo.yaml; \
	done

dev:  ## Frozen hyperparameters on the development task, 10 seeds per algorithm
	uv run python scripts/sweep.py configs/dev.yaml

e1:  ## E1: single asset, gamma sweep and (mu, sigma) grid
	uv run python scripts/sweep.py $(EXP)/e1_gamma.yaml --surfaces
	uv run python scripts/sweep.py $(EXP)/e1_market.yaml

e2:  ## E2: correlated pair that must be shorted, one-factor markets with 2, 5 and 10 assets
	uv run python scripts/sweep.py $(EXP)/e2_short_sale.yaml
	uv run python scripts/sweep.py $(EXP)/e2_factor.yaml

e3:  ## E3: consumption and investment (Merton 1971) over gamma and the discount rate rho
	uv run python scripts/sweep.py $(EXP)/e3_consumption.yaml --profiles --corrected --exploration

e4:  ## E4: predictable returns (Kim and Omberg 1996) over the horizon and the correlation
	uv run python scripts/sweep.py $(EXP)/e4_predictability.yaml --hedging

ablations:  ## A1-A3: exploration noise (E3), GAE lambda (E3, E4) and a 4x training budget (E2, E4)
	uv run python scripts/sweep.py $(EXP)/a1_exploration.yaml --profiles --exploration
	uv run python scripts/sweep.py $(EXP)/a2_lambda_consumption.yaml --profiles --exploration
	uv run python scripts/sweep.py $(EXP)/a2_lambda_predictability.yaml --hedging
	uv run python scripts/sweep.py $(EXP)/a3_budget_factor.yaml
	uv run python scripts/sweep.py $(EXP)/a3_budget_predictability.yaml --hedging

aggregate:  ## Rebuild results/summary from the raw runs in results/runs (no training)
	uv run python scripts/aggregate.py configs/dev.yaml $(EXP)/e1_gamma.yaml --surfaces
	uv run python scripts/aggregate.py $(EXP)/e1_market.yaml $(EXP)/e2_short_sale.yaml $(EXP)/e2_factor.yaml
	uv run python scripts/aggregate.py $(EXP)/e3_consumption.yaml --profiles --corrected --exploration
	uv run python scripts/aggregate.py $(EXP)/e4_predictability.yaml --hedging
	uv run python scripts/aggregate.py $(EXP)/a1_exploration.yaml $(EXP)/a2_lambda_consumption.yaml --profiles --exploration
	uv run python scripts/aggregate.py $(EXP)/a2_lambda_predictability.yaml $(EXP)/a3_budget_predictability.yaml --hedging
	uv run python scripts/aggregate.py $(EXP)/a3_budget_factor.yaml

figures:  ## Regenerate every figure from results/summary (no training)
	uv run python scripts/make_figures.py

paper:  ## Compile the paper to paper/main.pdf (needs tectonic)
	cd paper && tectonic main.tex

reproduce: dev e1 e2 e3 e4 ablations figures  ## Every reported experiment from scratch, then the figures
