"""`flags.model(...)`: a chat model chosen by the flags, with trace metadata and the guard."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableConfig

from langchain_flagsmith.adapters._run import aobserved_call, observed_call
from langchain_flagsmith.catalog import BadRef, BuildFailed
from langchain_flagsmith.core import AgentFlags
from langchain_flagsmith.errors import ConfigError
from langchain_flagsmith.metadata import trace_metadata
from langchain_flagsmith.runconfig import RunConfig


def model_for(flags: AgentFlags, ref: str | None, default: Any) -> Any:
    """The catalog model for `ref`. `default` when there is no ref, no catalog or no build."""
    if ref is not None and flags.catalog is not None:
        try:
            return flags.catalog.build(ref)
        except (BadRef, BuildFailed):
            pass
    if default is None:
        raise ConfigError(
            "no model for this run",
            fix="pass default=<model> to flags.model(), or give AgentFlags a catalog",
        )
    return default


def with_metadata(model: Any, config: RunConfig, ref: str | None) -> Any:
    """A copy of the model whose calls carry the trace metadata."""
    if not hasattr(model, "model_copy"):
        return model
    metadata = {**(getattr(model, "metadata", None) or {}), **trace_metadata(config, ref)}
    return model.model_copy(update={"metadata": metadata})


class FlaggedModel(Runnable[LanguageModelInput, AIMessage]):
    """Calls the flagged model. A 404, 401 or 403 retries once on the fallback (the guard)."""

    def __init__(
        self,
        flags: AgentFlags,
        config: RunConfig,
        default: Any,
        steps: Sequence[tuple[str, tuple[Any, ...], dict[str, Any]]] = (),
    ):
        self._flags = flags
        self._config = config
        self._default = default
        self._steps = tuple(steps)

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> FlaggedModel:
        return self._then("bind_tools", (tools,), kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> FlaggedModel:
        return self._then("with_structured_output", (schema,), kwargs)

    def invoke(
        self, input: LanguageModelInput, config: RunnableConfig | None = None, **kwargs: Any
    ) -> AIMessage:
        return observed_call(
            self._flags,
            self._config,
            lambda ref: self._runnable(ref).invoke(input, config, **kwargs),
        )

    async def ainvoke(
        self, input: LanguageModelInput, config: RunnableConfig | None = None, **kwargs: Any
    ) -> AIMessage:
        async def call(ref: str | None) -> AIMessage:
            # A thread, because building a model can block (a client loads its SSL certs).
            runnable = await asyncio.to_thread(self._runnable, ref)
            return await runnable.ainvoke(input, config, **kwargs)

        return await aobserved_call(self._flags, self._config, call)

    def _then(self, method: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> FlaggedModel:
        step = (method, args, kwargs)
        return FlaggedModel(self._flags, self._config, self._default, (*self._steps, step))

    def _runnable(self, ref: str | None) -> Runnable:
        """The model for `ref`, tagged and bound. Settings go to the flagged model only."""
        runnable = with_metadata(model_for(self._flags, ref, self._default), self._config, ref)
        for method, args, kwargs in self._steps:
            runnable = getattr(runnable, method)(*args, **kwargs)
        params = self._config.params if ref == self._config.model else {}
        return runnable.bind(**params) if params else runnable


def flagged_model(flags: AgentFlags, state_or_cfg: Any, default: Any) -> FlaggedModel:
    return FlaggedModel(flags, flags.config_for(state_or_cfg), default)
