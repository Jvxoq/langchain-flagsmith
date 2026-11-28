"""e2e helpers: flip with starter/flip.py logic, then poll /ask for up to 3 seconds."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import requests

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "starter"))

import flip as flipmod  # noqa: E402

PORTS = {8080: "agent", 8081: "graph-agent"}
POLL_S = 3.0
DEFAULT_PROMPT = (
    "You are a helpful assistant for a team that uses Flagsmith. "
    "Answer in a few clear sentences. Use a tool when it helps."
)


def ask(port: int, q: str = "hi", user: str = "u0001", role: str = "free") -> dict[str, Any]:
    r = requests.post(
        f"http://localhost:{port}/ask", data={"q": q, "user": user, "role": role}, timeout=30
    )
    r.raise_for_status()
    return r.json()


def health(port: int) -> dict[str, Any]:
    return requests.get(f"http://localhost:{port}/health", timeout=10).json()


def wait_for(
    port: int,
    check: Callable[[dict[str, Any]], bool],
    *,
    timeout: float = POLL_S,
    **kw: str,
) -> dict[str, Any]:
    """Poll /ask until check(response) is true. Fails with the last response after `timeout`."""
    end = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while True:
        last = ask(port, **kw)
        if check(last):
            return last
        if time.monotonic() > end:
            raise AssertionError(f"port {port}: not true after {timeout}s, last: {last}")
        time.sleep(0.1)


def has_tool(resp: dict[str, Any], name: str) -> bool:
    return bool(resp["config"]["tools"].get(name))


def compose(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["docker", "compose", *args], cwd=ROOT, capture_output=True, text=True, check=check
    )


def log_count(service: str, *needles: str, since: str | None = None) -> int:
    """Count log lines that hold every needle. `since` (RFC 3339) reads only newer lines."""
    window = ["--since", since] if since else []
    out = compose("logs", service, "--no-log-prefix", *window, check=False)
    return sum(all(n in line for n in needles) for line in (out.stdout + out.stderr).splitlines())


def log_now() -> str:
    """A `since` value for log_count: the current time in RFC 3339."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def ensure_variant(client: flipmod.Client, flag: str, key: str, value: str) -> int:
    """Add a multivariate option (at 0%) to a flag. Returns its id. Delete it with drop_variant."""
    feat = client.feature(flag)
    path = f"/api/v1/projects/{client.project_id}/features/{feat['id']}/mv-options/"
    for opt in feat["multivariate_options"]:
        if opt["key"] == key:
            return opt["id"]
    made = client.api._req(
        "POST",
        path,
        json={
            "type": "unicode",
            "string_value": value,
            "default_percentage_allocation": 0,
            "key": key,
            "feature": feat["id"],
        },
    )
    return made["id"]


def drop_variant(client: flipmod.Client, flag: str, option_id: int) -> None:
    feat = client.feature(flag)
    client.api._req(
        "DELETE",
        f"/api/v1/projects/{client.project_id}/features/{feat['id']}/mv-options/{option_id}/",
    )


def restore_seeded(client: flipmod.Client) -> None:
    """Put every agent flag back to the seeded state. Leaves the beta override alone."""
    flipmod.set_enabled("agent_enabled", True, client)
    flipmod.set_enabled("gateway_ready", True, client)
    flipmod.set_value("llm_model", "fast", client)
    flipmod.set_value("llm_params", "{}", client)
    flipmod.set_value("tool_search_docs", "on", client)
    flipmod.set_value("tool_get_time", "on", client)
    flipmod.set_value("system_prompt", DEFAULT_PROMPT, client)
    flipmod.set_split("system_prompt", {"concise": 0}, client)
    flipmod.set_experiment_split("concise-prompt", {"concise": 0}, client, value=DEFAULT_PROMPT)


def is_seeded(resp: dict[str, Any]) -> bool:
    c = resp["config"]
    return (
        c["enabled"]
        and c["model"] == "fast"
        and c["params"] == {}
        and c["prompt"] == DEFAULT_PROMPT[:60]
        and has_tool(resp, "get_time")
        and has_tool(resp, "search_docs")
        and not any(v["variant"] != "control" for v in c["variants"].values())
    )
