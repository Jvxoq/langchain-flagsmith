"""Flag-driven `create_agent` app. One line wires Flagsmith in: middleware=[flags.middleware()]."""

from __future__ import annotations

import os

from fastapi import FastAPI, Form, Request, Response
from langchain.agents import create_agent

from examples.common.catalog import build_catalog
from examples.common.tools import TOOLS
from langchain_flagsmith import AgentFlags

catalog = build_catalog()
flags = AgentFlags(
    os.environ["FLAGSMITH_SERVER_KEY"],
    api_url=os.environ.get("FLAGSMITH_API_URL", "http://localhost:8000/api/v1/"),
    catalog=catalog,
    refresh_interval=5,
    webhook_secret=os.environ.get("FLAGSMITH_WEBHOOK_SECRET"),
    lkg_path=os.environ.get("FLAGSMITH_LKG_PATH", "auto"),
)
agent = create_agent(
    catalog.build(catalog.default),
    tools=list(TOOLS.values()),
    middleware=[flags.middleware()],
)
app = FastAPI()


@app.post("/ask")
def ask(q: str = Form(...), user: str = Form("u0001"), role: str = Form("free")):
    # Demo only: a real app takes user_id and role from its auth, never the request body.
    config = {"configurable": {"user_id": user, "traits": {"role": role}}}
    out = agent.invoke({"messages": [("user", q)]}, config=config)
    run = out["agent_flags"]
    keys = ("model", "params", "prompt", "tools", "enabled", "variants", "source")
    shown = {k: run[k] for k in keys} | {"prompt": (run["prompt"] or "")[:60]}
    return {"answer": out["messages"][-1].content, "config": shown, "agent": "create_agent"}


@app.post("/flagsmith/webhook")
async def webhook(request: Request):
    ok = flags.handle_webhook(await request.body(), request.headers.get("X-Flagsmith-Signature"))
    return Response(status_code=200 if ok else 401)


@app.get("/health")
def health():
    return flags.status()
