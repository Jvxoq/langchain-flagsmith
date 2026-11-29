# langchain-flagsmith

[![PyPI - Version](https://img.shields.io/pypi/v/langchain-flagsmith?label=%20)](https://pypi.org/project/langchain-flagsmith/#history)
[![PyPI - License](https://img.shields.io/pypi/l/langchain-flagsmith)](https://opensource.org/licenses/MIT)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/langchain-flagsmith)](https://pypi.org/project/langchain-flagsmith/)

The Flagsmith integration for LangChain and LangGraph.

## Quick Install

```bash
pip install langchain-flagsmith
```

Add `[langgraph]` for hand-built LangGraph graphs, or `[agent]` to also install LangChain for `create_agent`.

## What is this?

`langchain-flagsmith` lets you control a LangChain agent from [Flagsmith](https://www.flagsmith.com/) feature flags. Flip a flag and the running agent picks it up on its next refresh. No redeploy.

One flag each for:

- **Model**: `llm_model` switches between models you list in a catalog.
- **Prompt**: `system_prompt` replaces the system message.
- **Tools**: `tool_<name>` turns one tool on or off.
- **Kill switch**: `agent_enabled` stops the agent with a safe answer.

Segments and percentage splits work too, so you can give one model to beta users or A/B test a prompt.

## Usage

```bash
pip install "langchain-flagsmith[agent]" langchain-openai
```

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
    refresh_interval=5,  # seconds between flag fetches. Default 60. A webhook is instant.
)

agent = create_agent(ChatOpenAI(model="gpt-4o-mini"), tools=[], middleware=[flags.middleware()])

out = agent.invoke(
    {"messages": [("user", "hi")]},
    config={"configurable": {"user_id": "u1"}},
)
```

Already have an agent? Wrap the model in one line: `model = flags.wrap(ChatOpenAI(...))`.

## Documentation

- [Full guide and a local quick start](https://github.com/Jvxoq/langchain-flagsmith#readme)
- [Error codes and fixes](https://github.com/Jvxoq/langchain-flagsmith/blob/main/docs/errors.md)
- [Known limits](https://github.com/Jvxoq/langchain-flagsmith/blob/main/docs/limitations.md)
- [Changelog](https://github.com/Jvxoq/langchain-flagsmith/blob/main/CHANGELOG.md)

## License

MIT
