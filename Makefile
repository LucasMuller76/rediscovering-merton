.PHONY: install test lint format check tune dev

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
