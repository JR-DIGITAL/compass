.PHONY: install install-cuda check test clean

install:
	uv sync --extra cpu --extra tune

install-cuda:
	uv sync --extra cu128 --extra tune

check:
	uv run pre-commit run --all-files

test:
	uv run pytest tests -q

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache .ruff_cache .coverage htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} +
