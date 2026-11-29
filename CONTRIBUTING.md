# Contributing

## Setup

Install [uv](https://docs.astral.sh/uv/). Python 3.10+ works (CI uses 3.12).

```bash
git clone https://github.com/Jvxoq/langchain-flagsmith.git langchain-flagsmith && cd langchain-flagsmith
uv sync --all-extras
```

## Checks

```bash
uv run ruff check
uv run ruff format --check   # `uv run ruff format` fixes it. Line length 100.
uv run pytest tests/unit -q  # no network or key. Fake model: EchoChatModel in langchain_flagsmith.testing
./start.sh && uv run pytest tests/e2e -q  # e2e needs the starter stack
```

## Rules

- Keep `README.md` and `AGENTS.md` in sync with the public API.
- Never put keys in flags, logs, errors or tests.
- Add a `CHANGELOG.md` entry per user-visible change.
- Add a `docs/errors.md` entry per new error code.

## Releasing

`.github/workflows/release.yml` runs by hand only.

1. Once on pypi.org and test.pypi.org: add a pending trusted publisher (this repo, `release.yml`, environment `pypi` or `testpypi`).
2. Once in repo settings: make yourself required reviewer on both environments.
3. Start the workflow from Actions. Try `testpypi` first.
4. Check the `dist` artifact, then approve the publish.
