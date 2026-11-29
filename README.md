# langchain-flagsmith

Control a LangChain agent's model, prompt, tools and kill switch from Flagsmith flags. A flip reaches the running agent in seconds. No redeploy.
Works with `create_agent` and hand-built LangGraph graphs.

**RunConfig** is the plain-values record one run uses: model, params, prompt, tools, kill switch, variants, source.

## Quick start

Needs Docker, `curl` and [uv](https://docs.astral.sh/uv/). No account or model key.

```bash
git clone https://github.com/Jvxoq/langchain-flagsmith.git langchain-flagsmith && cd langchain-flagsmith
./start.sh
curl -s localhost:8080/ask --data-urlencode "q=What can you do?"
```

`./start.sh` starts Flagsmith, seeds it, starts two agents and prints a `READY` block (43 s on a fresh clone with images pulled).
The reply shows the answer and the run's `config`. With no model key, an echo model answers `model=fast`.

Flip flags, then rerun the `curl`:

```bash
uv run --with requests python starter/flip.py llm_model smart
uv run --with requests python starter/flip.py tool_get_time off
uv run --with requests python starter/flip.py agent_enabled off
uv run --with requests python starter/flip.py llm_model smart --segment beta
```

These set `config.model` to `smart`, turn a tool off, trigger the kill switch, and set the `beta` segment override.
You can also edit flags in `Development` at http://localhost:8000 with the `READY` login.
The agent polls every 5 seconds, and the webhook refreshes it at once.
For real models, set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` in `.env` (copy `.env.example`).
Flag names are in `flagsmith_flags.txt`. Stop with `docker compose down`.

## Use it in your agent

```bash
pip install "langchain-flagsmith[agent]"
```

Extras: `agent` for `create_agent`, `langgraph` for hand-built graphs, `langchain` for `flags.wrap` and `flags.model` only. Plain `pip install langchain-flagsmith` gives the core client.

### One line: wrap the model

`flags.wrap(model)` returns a chat model that reads the flags on every call. Wrap the model where you build it. Leave the rest of the app as it is.

```python
model = flags.wrap(ChatOpenAI(model="gpt-4o-mini"))
agent = create_agent(model, tools=[search_web, fetch_web_pages], system_prompt="...")
agent.invoke({"messages": [("user", "hi")]}, config={"configurable": {"user_id": "u1"}})
```

Per call, it applies these flags:

- `llm_model` picks a model from the catalog. A name the catalog does not list keeps the default (LFS011). With no catalog the flag is ignored (LFS016), so a flag can never point the agent at a model the code did not list.
- `llm_params` sets the settings the catalog entry's `params` schema allows, e.g. `temperature`. It beats the app's own `.bind()`. A URL, a key or a wrong type is dropped (LFS011).
- `system_prompt` replaces the call's system message, from a hard-coded string, a prompt template or middleware.
- `tool_<name>` off hides the tool from the model and drops any call to it from the reply, so the tool never runs.
- `agent_enabled` off returns the safe answer with no model call.

With no flags set, the request on the wire is the same as without the wrapper. It works with `invoke`, `stream`, their async forms, `batch`, `with_structured_output`, the Responses API and `init_chat_model(..., configurable_fields=...)`.
The user comes from the logged-in server user, then the runtime `context`, then `configurable.user_id`. The LangGraph node and the agent's `name` go in as traits `langgraph_node` and `agent_name`, so a segment can target one agent.

If the app reads its own `configurable` values, `flags.wrap_graph(graph, configurable=lambda run: {"model": run.model})` sets them per run from flags. A `None` value keeps the app's own value. On LangGraph Server the logged-in user wins over a caller's `user_id` here too.

Known limits are in [docs/limitations.md](https://github.com/Jvxoq/langchain-flagsmith/blob/main/docs/limitations.md).

### Middleware and graph hooks

```python
import os

from langchain.agents import create_agent
from langchain_flagsmith import AgentFlags, Catalog, Fixed
from langchain_flagsmith.testing import EchoChatModel

flags = AgentFlags(
    os.environ["FLAGSMITH_SERVER_KEY"],  # starts with "ser."
    api_url="http://localhost:8000/api/v1/",
    catalog=Catalog(
        default="fast",  # swap in real chat models
        entries=[
            Fixed("fast", lambda: EchoChatModel(model_name="fast")),
            Fixed("smart", lambda: EchoChatModel(model_name="smart")),
        ],
    ),
)
agent = create_agent(EchoChatModel(model_name="fast"), tools=[], middleware=[flags.middleware()])

flags.wait_ready(10)
out = agent.invoke(
    {"messages": [("user", "hi")]},
    config={"configurable": {"user_id": "u1", "traits": {"role": "beta"}}},
)
print(out["messages"][-1].content)
```

Run it against the starter after `set -a; . .flagsmith/keys.env; set +a`. A full app is in `examples/create_agent_app/server.py`.
User id and traits pick segments and splits. On an authenticated LangGraph server, the logged-in user wins over a caller's `user_id`.
Build `configurable` on your server from your own login. Never pass a caller's `configurable` through, or the caller picks their own `user_id` and `traits`.
The RunConfig lands in the `agent_flags` state key, signed with a key derived from the server key. An edited copy logs LFS015 and is ignored.

For a hand-built LangGraph graph, add `agent_flags: NotRequired[dict]` to your state and use:

- `flags.node` as the first node. It loads the RunConfig.
- `flags.route_if_disabled` as the next edge. It ends the run when the kill switch is off.
- `flags.model(state, default)` and `flags.allowed_tools(state, tools)` in your model node.
- `ToolNode(tools, wrap_tool_call=flags.tool_guard, awrap_tool_call=flags.atool_guard)` to block disabled tools.

See `examples/langgraph_app/server.py`.

## How Flagsmith is used

| Flag | Controls |
|---|---|
| `agent_enabled` | Kill switch. Checked at run start. |
| `llm_model` | Catalog entry (`fast` or `smart`). |
| `llm_params` | JSON model params, e.g. temperature. |
| `system_prompt` | System prompt. Variant `concise` is the experiment. |
| `tool_<name>` | One flag per tool, e.g. `tool_get_time`. Off removes the tool. |
| `gateway_ready` | Prerequisite of `llm_model`. |

- **Kill switch.** Turning `agent_enabled` off also stops runs in flight. The next model call returns the safe answer and the next tool call is blocked. `route_if_disabled` still ends the graph early.
- **Segments.** Segment `beta` (`role = beta`) sets `llm_model` to `smart`. Pass `role` as a trait.
- **Percentage splits.** Give a flag a multivariate variant, e.g. `uv run --with requests python starter/flip.py system_prompt concise=50`. A user id always gets the same value. `config.variants` names it.
- **Experiments.** `AgentFlags(experiments=True)` sends exposures, `llm_tokens` and `llm_latency_ms` with the user id and traits, so use an opaque id, not an email. `flags.track_feedback(user, 1)` sends thumbs up (`0` is down). Results show on Flagsmith's Experiments page.
- **Webhook.** Flagsmith calls `POST /flagsmith/webhook`. Pass the body and `X-Flagsmith-Signature` header to `flags.handle_webhook`.
- **Self-hosted.** `docker-compose.yml` runs the official Flagsmith image and Postgres.

## Rules and warnings

- **Keys never go in flags.** Values are names and plain settings. The catalog maps a name like `smart` to a model built in code.
- **Commit `flagsmith_flags.txt`.** The seed script writes it.
- **Do not delete flags with the `agent` tag.** Open-source Flagsmith allows API deletes. Deleting `agent_enabled` or a tool flag logs LFS010. Deleting a value flag such as `llm_model` is silent and the run uses its default.
- **Dashboard overrides beat prerequisites.** `llm_model` depends on `gateway_ready`. The seed adds it after the `beta` override, so it wins. A later dashboard override wins over it.
- The server key starts with `ser.`. A client-side key fails with LFS004. Messages show `ser.****`.

## Status and errors

`GET /health` on each example agent returns `flags.status()`: `ready`, `source` (`network`, `lkg` or `fallback`), `last_refresh_age_s`, `missing_flags`, `sdk_version`. It never includes a key.
Every warning and error has a code and a `fix:` last line. See [docs/errors.md](https://github.com/Jvxoq/langchain-flagsmith/blob/main/docs/errors.md).

## Track 1 experiment

Hypothesis: the `concise` prompt uses fewer tokens than `default` with no quality drop. Metrics: `llm_tokens` (lower is better), `llm_feedback` (higher is better).

RESULT: tokens halve, with a small quality cost. One run, 200 simulated users, deepseek-v4.1-flash on the opencode endpoint, graded 1 to 5 by the same model against a reference answer:

```
variant     users   tokens  mean grade
concise        96    20292        4.71
control       104    42986        4.86
```

That is about 211 tokens per user against 413, and a 0.15 lower grade. One model-graded run is a signal, not proof.

`examples/simulate.py` simulates users against the running stack. It sets up the `concise-prompt` experiment and 50/50 split itself (safe to rerun). Try it with no key:

```bash
uv sync --all-extras
set -a; . .flagsmith/keys.env; set +a
uv run python examples/simulate.py --fake --users 60
```

`--fake` uses the echo model and random grades. For a real run, set `SIM_API_KEY` (plus `SIM_BASE_URL`, `SIM_MODEL`) in `.env` and drop `--fake`. The run stops at `SIM_MAX_TOKENS` (default 300000).

## Development

[CONTRIBUTING.md](https://github.com/Jvxoq/langchain-flagsmith/blob/main/CONTRIBUTING.md). Coding agents: [AGENTS.md](https://github.com/Jvxoq/langchain-flagsmith/blob/main/AGENTS.md). Changes: [CHANGELOG.md](https://github.com/Jvxoq/langchain-flagsmith/blob/main/CHANGELOG.md).
