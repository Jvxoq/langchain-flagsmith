# langchain-flagsmith: architecture

Date: 2026-11-28. Diagrams are SVG in `docs/diagrams/`.
Colors: purple is code in this repo, grey is an off-the-shelf service we only configure, green is data on disk, orange is paid model calls.

## 1. The whole system

![Whole system](diagrams/01-whole-system.svg)

`./start.sh` runs `docker compose up`: Flagsmith, the seed job, then two example agents.
Both run the same package. `agent` uses `create_agent` with middleware. `graph-agent` uses a hand-built LangGraph graph.

Each agent keeps its own flag copy in memory. It polls every 5 seconds, and a webhook wakes it early. The e2e tests check that a dashboard flip arrives in under 3 seconds.
If Flagsmith is down, the agent keeps the last flags. On restart it loads them from `.flagsmith/cache/`.

## 2. Flagsmith, Postgres and migrate-db

Off-the-shelf parts with pinned versions. None of our code runs in them.

- **postgres** (`postgres:15.5-alpine`): stores flags, segments, events and usage.
- **migrate-db** (`flagsmith/flagsmith:2.295.2`): creates the tables, then exits.
- **flagsmith** (same image): serves the dashboard and API on `:8000` and sends webhooks.

## 3. The seed job

![Seed job](diagrams/06-seed-job.svg)

`starter/seed.py` builds the project through Flagsmith's admin API. It runs once per `start.sh` and is safe to rerun. It creates:

- Seven flags with the permanent `agent` tag: `agent_enabled`, `llm_model`, `llm_params`, `system_prompt`, `tool_search_docs`, `tool_get_time`, `gateway_ready`.
- Segment `beta`: users with `role=beta` get `llm_model = smart`.
- `gateway_ready` as a **prerequisite** of `llm_model`. A prerequisite is a flag that must be on first. Until then everyone gets the default model.
- Two webhooks (one per agent) with one shared secret.
- Four metrics and a draft experiment `concise-prompt` on `system_prompt`.

It writes the server key and webhook secret to `.flagsmith/keys.env` (mode 600, never committed), then writes `READY.txt`. `start.sh` waits for that file, then restarts the agents to load the keys.

## 4. Service: agent :8080

![agent service](diagrams/04-agent-service.svg)

Code: `examples/create_agent_app/server.py`. It is `create_agent` plus `flags.middleware()`, which has three hooks:

- `before_agent` reads flags once per run. If `agent_enabled` is off, the run ends with a safe answer and no model call.
- `wrap_model_call` swaps in model, params, prompt and tools from flags. It rechecks `agent_enabled`, so a mid-run flip stops the next call.
- `wrap_tool_call` blocks a tool whose `tool_<name>` flag is off.

`/health` returns `flags.status()`, where `source` is `network`, `lkg` or `fallback`. `/flagsmith/webhook` checks the signature, then wakes the refresh thread.

## 5. Service: graph-agent :8081

![graph-agent service](diagrams/05-graph-agent-service.svg)

Code: `examples/langgraph_app/server.py`. Same job and routes as `agent`, as a LangGraph `StateGraph`:

- `flags.node` is the first node. It stores flags in state under `agent_flags`.
- `route_if_disabled` sends the run to `END` when `agent_enabled` is off.
- `flags.model(state)` builds the model from flags in state. It rechecks `agent_enabled` before each model call.
- `tool_guard` wraps the tools node and blocks tools that are off.

## 6. Inside the package: how flags reach memory

![Flag client](diagrams/02-flag-client.svg)

Code: `src/langchain_flagsmith/core.py`. One `AgentFlags` client per process.

- A **refresh thread** fetches the environment document (all flags, segments and overrides as one JSON), then sleeps for `refresh_interval` or until a webhook wakes it. The default is 60 seconds. The example agents use 5.
- Each fetch builds a **snapshot**: the document plus a local evaluator. Segment rules run locally, so requests need no network call.
- `run_config()` reads the snapshot from memory and never waits. Before the first fetch it returns **fallback values**: the catalog default model and every tool on.
- Each good snapshot goes to the **restart file** (`lkg.py`, atomic write, mode 600). The next start loads it first. A size cap limits memory, a checksum catches hand edits, and a file from another user is ignored.
- A **usage counter** posts flag counts every 10 seconds. **Experiments** sends exposure, tokens, latency, error and feedback events.

Bad flag values never crash the agent. They log an `LFS` code and fall back. See `docs/errors.md`.

## 7. Inside the package: one agent run

![One run](diagrams/03-one-run.svg)

Code: `src/langchain_flagsmith/adapters/`, `runconfig.py`, `catalog.py`, `guard.py`.

1. A run starts with a user id and traits, such as `role=beta`. The user id picks segments and splits. It stays in graph state with the RunConfig, because experiments and resumed runs need it.
2. Flags are read once and frozen into a `RunConfig`. Every step sees the same values, except the kill switch.
3. `agent_enabled` is checked at run start and before every model call. Off means a fixed safe answer.
4. Each model call picks the model from the catalog (`fast` or `smart`), then applies params, prompt, tools and trace tags.
5. On a provider 401, 403 or 404, the guard retries once on the default model. A typo in `llm_model` or a bad key does not take the agent down.
6. Each tool call checks its `tool_<name>` flag. A blocked tool returns an error to the model, which answers without it.

## 8. Outside the local stack

- **agent-slow :8082**: runs only with the `e2e` compose profile. It polls every 300 seconds, so e2e tests prove webhooks deliver a flip.
- **Render** (`deploy/render.yaml`): Flagsmith on the free plan with Neon Postgres.
- **CI** (`.github/workflows/ci.yml`): lint and unit tests, then `start.sh`, then e2e tests.
- **Release** (`release.yml`): manual publish to PyPI or TestPyPI.
