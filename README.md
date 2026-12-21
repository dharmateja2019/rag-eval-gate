# rag-eval-gate

Evaluation gate for RAG pipelines: golden datasets, deterministic checks, and CI quality thresholds.

## Setup (uv + Python 3.14)

```bash
# install uv once: https://docs.astral.sh/uv/getting-started/installation/
uv python install 3.14
uv sync                 # creates .venv and installs deps from pyproject.toml
cp .env.example .env    # then add your API keys (never commit .env)
```

## Run tests

```bash
uv run pytest -m smoke   # fast, offline
uv run pytest            # everything
uv run ruff check .      # lint
```

## Add dependencies

```bash
uv add <package>              # runtime dependency
uv add --dev <package>        # dev dependency
```

## Layout

```
src/rag_eval_gate/   library code
tests/               pytest suites
data/                sample + golden datasets
notes/               daily learning notes
```

## Progress

- Week 1: Python/Pytest foundations, log parsing, LLM client basics (in progress)
