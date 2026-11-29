"""A running agent that follows Flagsmith flags. Flip a flag and watch the next reply change.

    ./start.sh
    set -a; . .flagsmith/keys.env; set +a
    uv run python examples/quickstart.py

Swap EchoChatModel for real chat models, e.g. ChatOpenAI(model="gpt-4o-mini").
"""

import os
import time

from langchain.agents import create_agent

from langchain_flagsmith import AgentFlags, Catalog, Fixed
from langchain_flagsmith.testing import EchoChatModel

flags = AgentFlags(
    os.environ["FLAGSMITH_SERVER_KEY"],
    api_url="http://localhost:8000/api/v1/",
    catalog=Catalog(
        default="fast",
        entries=[
            Fixed("fast", lambda: EchoChatModel(model_name="fast")),
            Fixed("smart", lambda: EchoChatModel(model_name="smart")),
        ],
    ),
    refresh_interval=2,
)

# The one line: wrap the model. The rest is a normal LangChain agent.
model = flags.wrap(EchoChatModel(model_name="fast"))
agent = create_agent(model, tools=[])

flags.wait_ready(10)
while True:
    out = agent.invoke(
        {"messages": [("user", "hi")]},
        config={"configurable": {"user_id": "u1"}},
    )
    print(out["messages"][-1].content, flush=True)
    time.sleep(2)
