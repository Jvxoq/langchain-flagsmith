"""Hand-built LangGraph apps: a first node, an edge function and the tool guard."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langgraph.graph import END

from langchain_flagsmith.adapters._run import blocked_message, start_run
from langchain_flagsmith.core import AgentFlags

CONTINUE = "continue"


def read_flags(flags: AgentFlags, state: Any, config: Any, runtime: Any) -> dict[str, Any]:
    return start_run(flags, runtime, config)[1]


def route_if_disabled(flags: AgentFlags, state: Any) -> str:
    return CONTINUE if flags.config_for(state).enabled else END


def guard_tool(flags: AgentFlags, request: Any, handler: Callable[[Any], Any]) -> Any:
    blocked = blocked_message(flags, request)
    return handler(request) if blocked is None else blocked


async def aguard_tool(
    flags: AgentFlags, request: Any, handler: Callable[[Any], Awaitable[Any]]
) -> Any:
    blocked = blocked_message(flags, request)
    return await handler(request) if blocked is None else blocked
