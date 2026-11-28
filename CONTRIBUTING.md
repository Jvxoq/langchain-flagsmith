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

## Releasing

Releases go through `.github/workflows/release.yml`. It runs only when you start it by hand.

1. Once, on pypi.org and test.pypi.org, add a pending trusted publisher: this repo, workflow `release.yml`, environment `pypi` (or `testpypi`).
2. Once, in the repo settings, add yourself as a required reviewer on the `pypi` and `testpypi` environments.
3. Start the workflow from the Actions tab and pick a target. Try `testpypi` first.
4. Download the `dist` artifact from the run and check it. Approve the publish step only when it looks right.
