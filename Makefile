.PHONY: install test lint format check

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
