# AGENTS.md

Guide for a coding agent working in this repo. Every step runs with no prompts.

## Run the starter and flip a flag

Needs Docker, `curl` and `uv`. No model key is needed.

```bash
./start.sh
curl -s localhost:8080/ask --data-urlencode "q=What can you do?"
uv run --with requests python starter/flip.py llm_model smart
sleep 6
curl -s localhost:8080/ask --data-urlencode "q=What can you do?"
```

`./start.sh` exits 0 and prints the READY block when ready. It exits 1 if the seed fails, and prints the seed log.
The second `curl` shows `"model":"smart"` in `config`. Flip back with `llm_model fast`.
`flip.py` exit codes: 0 done, 1 Flagsmith refused, 2 missing service or key (the `fix:` line says what to do).
Stop with `docker compose down`. Add `-v` to also reset the database. Then delete `.flagsmith/keys.env`.

## Where things are

- `src/langchain_flagsmith/`: the package. `core.py` is `AgentFlags`. `surface.py` has `middleware`, `node`, `tool_guard`.
- `src/langchain_flagsmith/testing.py`: test helpers, including `EchoChatModel`.
- `starter/seed.py`: creates the project, flags, segment, webhooks and keys. Safe to rerun.
- `starter/flip.py`: flips a flag from the terminal. `starter/flagsmith_api.py` is its HTTP client.
- `examples/create_agent_app/` and `examples/langgraph_app/`: the two agents (ports 8080 and 8081).
- `examples/simulate.py`: Track 1 simulation.
- `flagsmith_flags.txt`: every flag name. Commit it.
- `docs/errors.md`: error codes and fixes.
- `.flagsmith/keys.env`: generated secrets. Git ignores it. Never commit it.

## Rules

- Never put keys in flags. Flag values hold names and plain settings only.
- Never print secrets. That covers `.flagsmith/keys.env`, `.env`, the `ser.` server key, the webhook secret and the admin token.
- Do not set `FLAGSMITH_SERVER_KEY` by hand if it is wrong. LFS004 means a human must fix it.
- Do not delete flags that have the `agent` tag.
- Every new warning or error needs a code, a `fix:` last line and an entry in `docs/errors.md`.

## Tests

```bash
uv sync --all-extras
uv run pytest tests/unit -q
uv run ruff check
uv run ruff format --check
```

Unit tests need no network and no Docker.
End-to-end tests need the starter running (`./start.sh`) first:

```bash
uv run pytest tests/e2e -q
```
