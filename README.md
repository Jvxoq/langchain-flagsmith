# langchain-flagsmith

Control a LangChain agent's model, prompt, tools and kill switch from Flagsmith flags.

You change a flag in Flagsmith. The running agent uses the new value within seconds. No redeploy.
The package works with `create_agent` and with hand-built LangGraph graphs.
The starter in this repo runs a self-hosted Flagsmith and two sample agents with one script.

**RunConfig** is the plain-values record of what one run uses: model, params, prompt, tools, kill switch, variants and source.

## Quick start

You need Docker, `curl` and [uv](https://docs.astral.sh/uv/). No account and no model key are needed.

```bash
git clone https://github.com/Jvxoq/langchain-flagsmith.git langchain-flagsmith && cd langchain-flagsmith
./start.sh
curl -s localhost:8080/ask --data-urlencode "q=What can you do?"
```

`./start.sh` starts Flagsmith, seeds it, starts two agents, and prints a `READY` block.
The `curl` line comes from that block. The reply shows the answer and the `config` the run used.
Without a model key, the agent uses an echo model. The answer then names the model entry, like `model=fast`.

Fresh-clone time: 43 s from `./start.sh` to the first answer (Docker images already pulled; the first pull adds a few minutes).

Now flip a flag. Either run this:

```bash
uv run --with requests python starter/flip.py llm_model smart
```

Or open http://localhost:8000, log in with the login from the `READY` block, and change `llm_model` to `smart` in the `Development` environment.

Run the `curl` again. `config.model` now says `smart`. The agent polls every 5 seconds and the webhook refreshes it at once.
If you set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` in `.env` (copy `.env.example`), the two entries are real models.

Other flips:

```bash
uv run --with requests python starter/flip.py tool_get_time off
uv run --with requests python starter/flip.py agent_enabled off
uv run --with requests python starter/flip.py llm_model smart --segment beta
```

The first turns a tool off. The second is the kill switch. The third sets the `beta` segment override.
Flag names are in `flagsmith_flags.txt`. Stop the stack with `docker compose down`.

## Use it in your agent

```bash
pip install "langchain-flagsmith[agent]"
```

Extras: `agent` for `create_agent`, `langgraph` for hand-built graphs, `langchain` for `flags.model` only.
`pip install langchain-flagsmith` alone gives the core client.

One line wires it in:

```python
import os

from langchain.agents import create_agent
from langchain_flagsmith import AgentFlags, Catalog, Fixed
from langchain_flagsmith.testing import EchoChatModel


def build_fast():  # swap in your real chat models
    return EchoChatModel(model_name="fast")


def build_smart():
    return EchoChatModel(model_name="smart")


my_tools = []

flags = AgentFlags(
    os.environ["FLAGSMITH_SERVER_KEY"],  # starts with "ser."
    api_url="http://localhost:8000/api/v1/",
    catalog=Catalog(
        default="fast", entries=[Fixed("fast", build_fast), Fixed("smart", build_smart)]
    ),
)
agent = create_agent(build_fast(), tools=my_tools, middleware=[flags.middleware()])

flags.wait_ready(10)
out = agent.invoke(
    {"messages": [("user", "hi")]},
    config={"configurable": {"user_id": "u1", "traits": {"role": "beta"}}},
)
print(out["messages"][-1].content)
```

This runs as-is against the starter (`set -a; . .flagsmith/keys.env; set +a` first).
The echo model just reports the config it got. Swap `build_fast` and `build_smart` for your real chat models.
The user id and traits decide segments and splits. The run's RunConfig lands in the `agent_flags` state key.
A full app is in `examples/create_agent_app/server.py` (about 40 lines).

For a hand-built LangGraph graph, use these hooks:

- `flags.node` as the first node. It loads the RunConfig.
- `flags.route_if_disabled` as the edge after it. It ends the run when the kill switch is off.
- `flags.model(state, default)` and `flags.allowed_tools(state, tools)` in your model node.
- `ToolNode(tools, wrap_tool_call=flags.tool_guard, awrap_tool_call=flags.atool_guard)` to block disabled tools.

Add `agent_flags: NotRequired[dict]` to your state. See `examples/langgraph_app/server.py`.

## How Flagsmith is used

| Flag | What it controls |
|---|---|
| `agent_enabled` | Kill switch. Off ends the run before any model call. |
| `llm_model` | Which catalog entry the run uses (`fast` or `smart`). |
| `llm_params` | JSON model params, e.g. temperature. |
| `system_prompt` | The system prompt. Variant `concise` is the experiment. |
| `tool_<name>` | One flag per tool, e.g. `tool_get_time`. Off removes the tool. |
| `gateway_ready` | A prerequisite of `llm_model`. |

- **Segments.** Segment `beta` (`role = beta`) overrides `llm_model` to `smart`. Pass `role` as a trait.
- **Percentage splits.** Give a flag a multivariate variant, for example `uv run --with requests python starter/flip.py system_prompt concise=50`. The same user id always gets the same value. `config.variants` names the variant.
- **Experiments.** With `AgentFlags(experiments=True)` the package sends exposures, `llm_tokens` and `llm_latency_ms`. `flags.track_feedback(user, 1)` sends thumbs up (`0` is down). Read results on Flagsmith's Experiments page.
- **Webhook.** Flagsmith calls `POST /flagsmith/webhook`. Pass the body and the `X-Flagsmith-Signature` header to `flags.handle_webhook`. The agent then refreshes at once.
- **Self-hosted.** The starter runs the official Flagsmith image and Postgres from `docker-compose.yml`. No account, no card.

## Rules and warnings

- **Keys never go in flags.** Flag values are names and plain settings. Model keys stay in code or env vars. The catalog maps a name like `smart` to a model you build in code.
- **Commit `flagsmith_flags.txt`.** It lists every flag name the agents use, one per line. The seed script writes it.
- **Do not delete flags that have the `agent` tag.** On open-source Flagsmith the tag does not block deletes through the API. A deleted flag logs LFS010 and the agent uses its default.
- **Add a segment override in the dashboard with care.** `llm_model` depends on `gateway_ready`. The seed makes that prerequisite after the `beta` override, so it wins. A segment override you add later in the dashboard wins over the prerequisite.
- The server key starts with `ser.`. A client-side key fails with LFS004. Messages show it as `ser.****`.

## Status and errors

`GET /health` on each example agent returns `flags.status()`: `ready`, `source` (`network`, `lkg` or `fallback`), `last_refresh_age_s`, `missing_flags` and `sdk_version`. It never includes a key.
Every warning and error has a code and ends with a `fix:` line. See [docs/errors.md](docs/errors.md).

## Track 1 experiment

Hypothesis: the `concise` prompt uses fewer tokens than `default`, with no drop in answer quality.
Metrics: `llm_tokens` (lower is better) and `llm_feedback` (higher is better).

RESULT: the hypothesis holds on tokens, with a small quality cost. One real run, 200 simulated users, deepseek-v4.1-flash on the opencode endpoint, graded 1 to 5 by the same model against a reference answer:

```
variant     users   tokens  mean grade
concise        96    20292        4.71
control       104    42986        4.86
```

Concise used about 211 tokens per user against 413 for control, roughly half. The mean grade dropped by 0.15 points. One run with a model grader is a signal, not proof.

`examples/simulate.py` runs simulated users against the running stack. Try it with no key:

```bash
uv sync --all-extras
set -a; . .flagsmith/keys.env; set +a
uv run python examples/simulate.py --fake --users 60
```

The script starts the `concise-prompt` experiment and sets the 50/50 split itself (safe to rerun).
`--fake` uses the echo model and random grades. For a real run, set `SIM_API_KEY` (and `SIM_BASE_URL`, `SIM_MODEL`) in `.env` and drop `--fake`.
The run stops at `SIM_MAX_TOKENS` (default 300000).

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md). Coding agents: see [AGENTS.md](AGENTS.md). Changes: [CHANGELOG.md](CHANGELOG.md).
