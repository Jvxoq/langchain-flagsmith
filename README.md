# langchain-flagsmith

[![PyPI - Version](https://img.shields.io/pypi/v/langchain-flagsmith?label=%20)](https://pypi.org/project/langchain-flagsmith/#history)
[![PyPI - License](https://img.shields.io/pypi/l/langchain-flagsmith)](https://opensource.org/licenses/MIT)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/langchain-flagsmith)](https://pypi.org/project/langchain-flagsmith/)

Control a LangChain or LangGraph agent from [Flagsmith](https://www.flagsmith.com/) feature flags.
Flip a flag in the dashboard and the running agent follows it. No redeploy.

One flag each for:

- **Model**: switch between models you list in code.
- **Prompt**: replace the system prompt.
- **Tools**: turn one tool on or off.
- **Kill switch**: stop the agent with a safe answer.

Segments and percentage splits work too. Give beta users a bigger model, or A/B test a prompt.

## Install

```bash
pip install langchain-flagsmith
```

This is enough for `flags.wrap`. Add an extra for more:

- `langchain-flagsmith[agent]` for `create_agent` middleware.
- `langchain-flagsmith[langgraph]` for hand-built LangGraph graphs.

## Use it

Create one `AgentFlags` client, then wrap your chat model. The rest of your app stays the same.

```python
import os

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_flagsmith import AgentFlags, Catalog, Fixed

flags = AgentFlags(
    os.environ["FLAGSMITH_SERVER_KEY"],  # server-side key, starts with "ser."
    catalog=Catalog(
        default="fast",
        entries=[
            Fixed("fast", lambda: ChatOpenAI(model="gpt-4o-mini")),
            Fixed("smart", lambda: ChatOpenAI(model="gpt-4o")),
        ],
    ),
    refresh_interval=5,  # seconds between flag fetches. Default 60.
)

model = flags.wrap(ChatOpenAI(model="gpt-4o-mini"))
agent = create_agent(model, tools=[search_web, fetch_web_pages], system_prompt="...")

agent.invoke(
    {"messages": [("user", "hi")]},
    config={"configurable": {"user_id": "u1"}},
)
```

The **catalog** is the list of models a flag may pick. A flag holds only a name like `smart`. The model and its key stay in your code.

On every model call, the wrapper reads these flags:

| Flag | What it does |
|---|---|
| `agent_enabled` | Off: the agent returns a safe answer and makes no model call. |
| `llm_model` | Picks a model from the catalog by name. An unknown name keeps the default. |
| `llm_params` | JSON settings like `{"temperature": 0.2}`. Only settings the catalog allows get through. |
| `system_prompt` | Replaces the system prompt. |
| `tool_<name>` | Off: hides that tool, e.g. `tool_get_time`. The tool never runs. |

With no flags set, the model gets the exact same request as without the wrapper.
It works with `invoke`, `stream`, async, `batch` and `with_structured_output`.

## Try it locally in 2 minutes

You need Docker, `curl` and [uv](https://docs.astral.sh/uv/). No Flagsmith account or model key.

```bash
git clone https://github.com/Jvxoq/langchain-flagsmith.git && cd langchain-flagsmith
./start.sh
set -a; . .flagsmith/keys.env; set +a
uv run --all-extras python examples/quickstart.py
```

`./start.sh` runs Flagsmith on your machine and fills it with demo flags.
The quickstart agent answers every 2 seconds:

```
[echo model, no key set] model=fast prompt="" tools=
```

Leave it running. In a second terminal, switch the model:

```bash
uv run --with requests python starter/flip.py llm_model smart
```

Within 2 seconds the replies say `model=smart`. Now turn the agent off:

```bash
uv run --with requests python starter/flip.py agent_enabled off
```

The next reply is the safe answer. Flip back with `llm_model fast` and `agent_enabled on`.

You can also flip flags in the dashboard at http://localhost:8000. The login is in the `READY` block that `./start.sh` prints.
It also runs two full demo agents on ports 8080 and 8081. Stop everything with `docker compose down`.

## Target users

Pass a `user_id` and traits, and Flagsmith picks the values for that user.

```python
config = {"configurable": {"user_id": "u1", "traits": {"role": "beta"}}}
```

- **Segments**: the demo segment `beta` (`role = beta`) gets `llm_model = smart`.
- **Percentage splits**: `flip.py system_prompt concise=50` sends half the users the `concise` prompt. The same user always gets the same value.
- **One agent only**: the traits `agent_name` and `langgraph_node` are set for you, so a segment can target one agent.

Build `configurable` on your server from your own login. Never pass a caller's `configurable` through. If you do, a caller can pick their own `user_id` and get beta access.
On LangGraph Server, the logged-in user always wins over a caller's `user_id`.

## Other ways to plug in

**`create_agent` middleware.** Use this when you want `flagsmith.*` keys in your traces.

```python
agent = create_agent(model, tools=tools, middleware=[flags.middleware()])
```

**Hand-built LangGraph graph.** Add `agent_flags: NotRequired[dict]` to your state, then:

- Add `flags.node` as the first node. It loads the flags for this run.
- Add `flags.route_if_disabled` as the next edge. It ends the run when the kill switch is off.
- In your model node, use `flags.model(state, default)` and `flags.allowed_tools(state, tools)`.
- Block off tools with `ToolNode(tools, wrap_tool_call=flags.tool_guard, awrap_tool_call=flags.atool_guard)`.

**App settings from flags.** If your graph reads its own `configurable` values, `flags.wrap_graph` sets them per run:

```python
graph = flags.wrap_graph(graph, configurable=lambda run: {"model": run.model})
```

Full apps: [`examples/create_agent_app`](https://github.com/Jvxoq/langchain-flagsmith/tree/main/examples/create_agent_app) and [`examples/langgraph_app`](https://github.com/Jvxoq/langchain-flagsmith/tree/main/examples/langgraph_app).

## Faster updates, experiments and health

- **Webhook**: Flagsmith calls your `POST /flagsmith/webhook`. Pass the body and the `X-Flagsmith-Signature` header to `flags.handle_webhook`. The agent then refreshes at once.
- **Experiments**: `AgentFlags(experiments=True)` sends which variant each user saw, plus tokens and latency. `flags.track_feedback(user, 1)` sends a thumbs up (`0` is down). Send an opaque user id, not an email.
- **Health**: `flags.status()` says if flags are loaded and where they came from: the network, the restart file, or the defaults. It never includes a key.
- **Flagsmith down**: the agent keeps its last flags. After a restart it loads them from a local file.

## Rules

- **Never put keys in flags.** A flag holds a name or a plain setting. The catalog maps the name to a model in code.
- **Use the server key.** It starts with `ser.`. A client-side key fails on the first fetch.
- **Commit `flagsmith_flags.txt`.** The seed script writes it. It lists every flag name.
- **Do not delete the flags tagged `agent`.** Deleting `agent_enabled` or a tool flag logs a warning. Deleting a value flag like `llm_model` is silent, and the agent uses its default.

Every warning and error has a code like `LFS010` and a `fix:` line. See [docs/errors.md](https://github.com/Jvxoq/langchain-flagsmith/blob/main/docs/errors.md).

## More

- [Known limits](https://github.com/Jvxoq/langchain-flagsmith/blob/main/docs/limitations.md)
- [Architecture](https://github.com/Jvxoq/langchain-flagsmith/blob/main/docs/architecture.md)
- [Contributing](https://github.com/Jvxoq/langchain-flagsmith/blob/main/CONTRIBUTING.md) and [AGENTS.md](https://github.com/Jvxoq/langchain-flagsmith/blob/main/AGENTS.md) for coding agents
- [Changelog](https://github.com/Jvxoq/langchain-flagsmith/blob/main/CHANGELOG.md)
