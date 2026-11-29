"""`flags.middleware()` for LangChain's `create_agent`."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Annotated, Any

from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest, hook_config
from langchain.agents.middleware.types import ModelCallResult, ModelResponse
from langchain_core.messages import SystemMessage
from typing_extensions import NotRequired  # typing has it only on Python 3.11+

from langchain_flagsmith.adapters._run import (
    aobserved_call,
    blocked_message,
    current_config,
    observed_call,
    start_run,
)
from langchain_flagsmith.adapters.langchain import model_for, with_metadata
from langchain_flagsmith.core import AgentFlags
from langchain_flagsmith.runconfig import RunConfig
from langchain_flagsmith.surface import tool_name


class FlagsState(AgentState):
    agent_flags: NotRequired[Annotated[dict[str, Any] | None, "plain values of the RunConfig"]]


class FlagsMiddleware(AgentMiddleware[FlagsState, Any, Any]):
    state_schema = FlagsState

    def __init__(self, flags: AgentFlags, *, manage_prompt: bool = True):
        self._flags = flags
        self._manage_prompt = manage_prompt
        self._tools_reported = False

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state: FlagsState, runtime: Any) -> dict[str, Any]:
        run, update = start_run(self._flags, runtime, current_config())
        return update if run.enabled else {**update, "jump_to": "end"}

    @hook_config(can_jump_to=["end"])
    async def abefore_agent(self, state: FlagsState, runtime: Any) -> dict[str, Any]:
        return self.before_agent(state, runtime)

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelCallResult:
        config = self._config_for(request)
        return observed_call(
            self._flags, config, lambda ref: handler(self._request_for(request, config, ref))
        )

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> ModelCallResult:
        config = self._config_for(request)

        async def call(ref: str | None) -> ModelResponse:
            # A thread, because building a model can block (a client loads its SSL certs).
            return await handler(await asyncio.to_thread(self._request_for, request, config, ref))

        return await aobserved_call(self._flags, config, call)

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        blocked = blocked_message(self._flags, request)
        return handler(request) if blocked is None else blocked

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        blocked = blocked_message(self._flags, request)
        return await handler(request) if blocked is None else blocked

    def _config_for(self, request: ModelRequest) -> RunConfig:
        if not self._tools_reported:
            self._tools_reported = True
            self._flags.expect_tools(n for t in request.tools if (n := tool_name(t)))
        return self._flags.config_for(request.state)

    def _request_for(
        self, request: ModelRequest, config: RunConfig, ref: str | None
    ) -> ModelRequest:
        """The request for one attempt. Settings and prompt go with the flagged model only."""
        flagged = ref == config.model
        overrides: dict[str, Any] = {
            "model": with_metadata(self._model_for(request, config, ref), config, ref),
            "tools": self._flags.allowed_tools(config, request.tools),
        }
        if flagged and config.params:
            overrides["model_settings"] = {**request.model_settings, **config.params}
        if flagged and self._manage_prompt and config.prompt is not None:
            overrides["system_message"] = SystemMessage(config.prompt)
        return request.override(**overrides)

    def _model_for(self, request: ModelRequest, config: RunConfig, ref: str | None) -> Any:
        """The agent's own model is the fallback of a flagged one (the catalog default)."""
        catalog = self._flags.catalog
        if catalog is not None and ref == catalog.default and ref != config.model:
            return request.model
        return model_for(self._flags, ref, request.model)
