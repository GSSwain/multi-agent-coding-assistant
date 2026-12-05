.DEFAULT_GOAL := help

UV ?= uv
UV_SYNC_FLAG := $(if $(wildcard .venv/bin/python),--no-sync,--locked)
UV_RUN ?= $(UV) run $(UV_SYNC_FLAG)

export PYTHONPATH := $(CURDIR)/src$(if $(PYTHONPATH),:$(PYTHONPATH),)
export PYTHONUTF8 := 1
export PYTHONIOENCODING := utf-8

UI_PORT ?= 8000
E2E_ARGS := $(if $(MODEL),--model $(MODEL),) $(if $(PULL),--pull,) $(if $(OLLAMA_URL),--ollama-url $(OLLAMA_URL),)

.PHONY: help sync lint format format-check typecheck audit test eval check e2e build ui clean

help: ## Show available build and developer targets
	@awk 'BEGIN {FS = ":.*## "; printf "\nUsage:\n  make <target>\n\nTargets:\n"} /^[a-zA-Z0-9_-]+:.*## / { printf "  %-14s %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

sync: ## Provision or update .venv from uv.lock
	$(UV) sync --locked

lint: ## Run Ruff linter
	$(UV_RUN) ruff check .

format: ## Auto-format code and fix import order with Ruff
	$(UV_RUN) ruff check --fix .
	$(UV_RUN) ruff format .

format-check: ## Verify Ruff formatting without modifying files
	$(UV_RUN) ruff format --check .

typecheck: ## Run Mypy static type analysis on src/
	$(UV_RUN) mypy src

audit: ## Run Bandit security vulnerability audit on src/
	$(UV_RUN) bandit -c pyproject.toml -r src/

test: ## Run all unit tests
	$(UV_RUN) python -m unittest discover -s tests -v

eval: ## Run ADK 2 output quality evaluation suite
	$(UV_RUN) python -m maca.eval_runner

check: lint format-check typecheck audit test eval ## Run all static checks, unit tests, and ADK 2 evals

e2e: ## Run Ollama readiness gate and live E2E tests (optional: MODEL=... PULL=1 OLLAMA_URL=...)
	$(UV_RUN) python local/scripts/validate_ollama_e2e.py $(E2E_ARGS) --gate-only
	$(UV_RUN) python local/scripts/validate_ollama_e2e.py $(E2E_ARGS)

build: check e2e ## Run full CI-parity pipeline (check + live Ollama E2E)

ui: ## Launch local ADK 2 Web UI for trace/session debugging (optional: UI_PORT=8000)
	$(UV_RUN) maca --ui --ui-port $(UI_PORT)

clean: ## Remove local Python, mypy, and ruff caches
	rm -rf .mypy_cache .ruff_cache build dist *.egg-info src/*.egg-info
	find src tests -type d -name "__pycache__" -prune -exec rm -rf {} +
