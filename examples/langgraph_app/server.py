"""Flag-driven hand-built LangGraph app, using node, route_if_disabled and tool_guard."""

from __future__ import annotations

import os
from typing import Annotated, Any, NotRequired

from fastapi import FastAPI, Form, Request, Response
from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict

from examples.common.catalog import build_catalog
from examples.common.tools import TOOLS
from langchain_flagsmith import AgentFlags


class State(TypedDict):
    messages: Annotated[list, add_messages]
    agent_flags: NotRequired[dict[str, Any]]


catalog = build_catalog()
flags = AgentFlags(
    os.environ["FLAGSMITH_SERVER_KEY"],
    api_url=os.environ.get("FLAGSMITH_API_URL", "http://localhost:8000/api/v1/"),
    catalog=catalog,
    refresh_interval=5,
    webhook_secret=os.environ.get("FLAGSMITH_WEBHOOK_SECRET"),
    lkg_path=os.environ.get("FLAGSMITH_LKG_PATH", "auto"),
)
default_model = catalog.build(catalog.default)


def call_model(state: State) -> dict[str, Any]:
    model = flags.model(state, default_model).bind_tools(flags.allowed_tools(state, TOOLS.values()))
    system = SystemMessage(flags.prompt(state, "You are a helpful assistant.") or "")
    return {"messages": [model.invoke([system, *state["messages"]])]}


tool_node = ToolNode(
    list(TOOLS.values()), wrap_tool_call=flags.tool_guard, awrap_tool_call=flags.atool_guard
)
graph = StateGraph(State)
graph.add_node("flags", flags.node)
graph.add_node("model", call_model)
graph.add_node("tools", tool_node)
graph.add_edge(START, "flags")
graph.add_conditional_edges("flags", flags.route_if_disabled, {"continue": "model", END: END})
graph.add_conditional_edges("model", tools_condition)
graph.add_edge("tools", "model")
agent = graph.compile()
app = FastAPI()


@app.post("/ask")
def ask(q: str = Form(...), user: str = Form("u0001"), role: str = Form("free")):
    # Demo only: a real app takes user_id and role from its auth, never the request body.
    config = {"configurable": {"user_id": user, "traits": {"role": role}}}
    out = agent.invoke({"messages": [("user", q)]}, config=config)
    run = out["agent_flags"]
    keys = ("model", "params", "prompt", "tools", "enabled", "variants", "source")
    shown = {k: run[k] for k in keys} | {"prompt": (run["prompt"] or "")[:60]}
    return {"answer": out["messages"][-1].content, "config": shown, "agent": "langgraph"}


@app.post("/flagsmith/webhook")
async def webhook(request: Request):
    ok = flags.handle_webhook(await request.body(), request.headers.get("X-Flagsmith-Signature"))
    return Response(status_code=200 if ok else 401)


@app.get("/health")
def health():
    return flags.status()
