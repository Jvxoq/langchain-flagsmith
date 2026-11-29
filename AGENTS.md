# AGENTS.md

Guide for coding agents. Every step runs with no prompts.

## Run the starter

Needs Docker, `curl` and `uv`. No model key.

```bash
./start.sh
curl -s localhost:8080/ask --data-urlencode "q=What can you do?"
uv run --with requests python starter/flip.py llm_model smart
sleep 6
curl -s localhost:8080/ask --data-urlencode "q=What can you do?"
```

- `./start.sh` exits 0 and prints READY. On seed failure it exits 1 and prints the seed log.
- The second `curl` shows `"model":"smart"` in `config`. Flip back with `llm_model fast`.
- `flip.py` exits 0 done, 1 Flagsmith refused, 2 missing service or key (see `fix:`).
- Stop: `docker compose down`. Add `-v` to reset the database, then delete `.flagsmith/keys.env`.

## Where things are

- `src/langchain_flagsmith/`: the package. `core.py` has `AgentFlags`. `surface.py` has `middleware`, `node`, `tool_guard`. `testing.py` has `EchoChatModel`.
- `starter/seed.py`: creates project, flags, segment, webhooks, keys. Safe to rerun.
- `starter/flip.py`: flips a flag. `starter/flagsmith_api.py` is its HTTP client.
- `examples/create_agent_app/`, `examples/langgraph_app/`: the agents (ports 8080, 8081).
- `examples/simulate.py`: Track 1 simulation.
- `flagsmith_flags.txt`: every flag name. Commit it.
- `docs/errors.md`: error codes and fixes.
- `.flagsmith/keys.env`: secrets. Git ignores it. Never commit it.

## Rules

- Never put keys in flags.
- Never print secrets: `.flagsmith/keys.env`, `.env`, the `ser.` key, webhook secret, admin token.
- Never set a wrong `FLAGSMITH_SERVER_KEY` yourself. LFS004 needs a human.
- Never delete flags with the `agent` tag.
- Every new warning or error needs a code, a `fix:` last line and a `docs/errors.md` entry.

## Tests

```bash
uv sync --all-extras
uv run pytest tests/unit -q   # no network or Docker
uv run ruff check
uv run ruff format --check
uv run pytest tests/e2e -q    # needs ./start.sh running
```
