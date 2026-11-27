"""e2e test agent: the create_agent server with a 300 s poll, so only the webhook can be fast.

Mounted into the `agent-slow` compose service (profile `e2e`). Not part of the starter.
"""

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
    api_url=os.environ["FLAGSMITH_API_URL"],
    catalog=catalog,
    refresh_interval=float(os.environ.get("FLAGS_REFRESH_INTERVAL", "300")),
    webhook_secret=os.environ.get("FLAGSMITH_WEBHOOK_SECRET"),
    lkg_path=None,
)
agent = create_agent(
    catalog.build(catalog.default), tools=list(TOOLS.values()), middleware=[flags.middleware()]
)
app = FastAPI()


@app.post("/ask")
def ask(q: str = Form(...), user: str = Form("u0001"), role: str = Form("free")):
    config = {"configurable": {"user_id": user, "traits": {"role": role}}}
    out = agent.invoke({"messages": [("user", q)]}, config=config)
    run = out["agent_flags"]
    keys = ("model", "params", "prompt", "tools", "enabled", "variants", "source")
    shown = {k: run[k] for k in keys} | {"prompt": (run["prompt"] or "")[:60]}
    return {"answer": out["messages"][-1].content, "config": shown, "agent": "slow"}


@app.post("/flagsmith/webhook")
async def webhook(request: Request):
    ok = flags.handle_webhook(await request.body(), request.headers.get("X-Flagsmith-Signature"))
    return Response(status_code=200 if ok else 401)


@app.get("/health")
def health():
    return flags.status()
