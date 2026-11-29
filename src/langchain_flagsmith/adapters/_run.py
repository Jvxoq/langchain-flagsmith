"""What every adapter does at the start of a run: read the flags once and build the state update."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from langchain_core.messages import AIMessage, ToolMessage

from langchain_flagsmith.core import AgentFlags
from langchain_flagsmith.runconfig import (
    BLOCKED_TOOL_MESSAGE,
    SAFE_MESSAGE,
    STATE_KEY,
    RunConfig,
)


def current_config() -> dict[str, Any] | None:
    """The running graph's config. None outside a graph, or on Python 3.10 inside async code."""
    try:
        from langgraph.config import get_config

        return dict(get_config())
    except Exception:
        return None


def start_run(
    flags: AgentFlags, runtime: Any = None, config: Any = None
) -> tuple[RunConfig, dict[str, Any]]:
    """Read flags for this run. The update holds plain values, plus the safe message if disabled."""
    context = {
        "context": getattr(runtime, "context", None),
        "configurable": (config or {}).get("configurable"),
        "server_info": getattr(runtime, "server_info", None),
    }
    identifier, traits = flags.identify_run(context)
    run = flags.run_config(identifier, traits)
    update: dict[str, Any] = {STATE_KEY: flags.seal(run.to_dict())}
    if not run.enabled:
        update["messages"] = [AIMessage(SAFE_MESSAGE)]
    return run, update


def blocked_message(flags: AgentFlags, request: Any) -> ToolMessage | None:
    """The reply for a call to a tool that is off, or None when the tool may run.
    A stopped run (kill switch) blocks every tool."""
    call = request.tool_call
    if not flags.tool_blocked(request.state, call["name"]):
        return None
    return ToolMessage(
        content=BLOCKED_TOOL_MESSAGE, tool_call_id=call["id"], name=call["name"], status="error"
    )


T = TypeVar("T")


def _tokens(result: Any) -> int | None:
    """Input plus output tokens from the `usage_metadata` of the AIMessage(s) in a result."""
    messages = getattr(result, "result", None)
    total: int | None = None
    for message in messages if isinstance(messages, list) else [result]:
        usage = getattr(message, "usage_metadata", None)
        if usage:
            used = usage.get("total_tokens") or (
                usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
            )
            total = (total or 0) + used
    return total


def report_model_call(
    flags: AgentFlags,
    config: RunConfig,
    *,
    started: float,
    fell_back: bool,
    result: Any = None,
    error: bool = False,
) -> None:
    """Tell the experiments module a model call ended. Never raises."""
    experiments = flags._experiments
    if experiments is None or config.run_id is None:
        return
    with contextlib.suppress(Exception):
        experiments.after_model_call(
            config.run_id,
            config.identifier,
            config.traits,
            config,
            guard_fell_back=fell_back,
            tokens=None if error else _tokens(result),
            latency_ms=None if error else (time.perf_counter() - started) * 1000,
            error=error,
        )


def observed_call(flags: AgentFlags, config: RunConfig, call: Callable[[str | None], T]) -> T:
    """`flags.guarded(config, call)`, then report the call (also when it raises).
    A stopped run (kill switch) makes no model call and returns the safe answer."""
    if flags.stopped(config):
        return AIMessage(SAFE_MESSAGE)  # type: ignore[return-value]
    refs: list[str | None] = []

    def attempt(ref: str | None) -> T:
        refs.append(ref)
        return call(ref)

    started = time.perf_counter()
    try:
        result = flags.guarded(config, attempt)
    except Exception:
        report_model_call(flags, config, started=started, fell_back=len(refs) > 1, error=True)
        raise
    report_model_call(flags, config, started=started, fell_back=len(refs) > 1, result=result)
    return result


async def aobserved_call(
    flags: AgentFlags, config: RunConfig, call: Callable[[str | None], Awaitable[T]]
) -> T:
    if flags.stopped(config):
        return AIMessage(SAFE_MESSAGE)  # type: ignore[return-value]
    refs: list[str | None] = []

    async def attempt(ref: str | None) -> T:
        refs.append(ref)
        return await call(ref)

    started = time.perf_counter()
    try:
        result = await flags.aguarded(config, attempt)
    except Exception:
        report_model_call(flags, config, started=started, fell_back=len(refs) > 1, error=True)
        raise
    report_model_call(flags, config, started=started, fell_back=len(refs) > 1, result=result)
    return result
