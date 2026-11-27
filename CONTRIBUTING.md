# Contributing

## Setup

Install [uv](https://docs.astral.sh/uv/). Python 3.10 or newer works. CI uses 3.12.

```bash
git clone https://github.com/Jvxoq/langchain-flagsmith.git langchain-flagsmith && cd langchain-flagsmith
uv sync --all-extras
```

## Lint

```bash
uv run ruff check
uv run ruff format --check
```

Run `uv run ruff format` to fix formatting. The line length is 100.

## Unit tests

```bash
uv run pytest tests/unit -q
```

They need no network and no model key. Use `EchoChatModel` from `langchain_flagsmith.testing` for a fake model.

## End-to-end tests

They run against the real starter stack. Start it first, then run them:

```bash
./start.sh
uv run pytest tests/e2e -q
```

## Rules

- Keep the public API in `README.md` and `AGENTS.md` in sync with the code.
- Never put keys in flags, logs, errors or tests.
- Add an entry to `CHANGELOG.md` for each user-visible change.
- Every new warning or error code needs an entry in `docs/errors.md`.
