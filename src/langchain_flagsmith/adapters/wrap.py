"""`flags.wrap(model)` and `flags.wrap_graph(graph)`: flags on public LangChain APIs only.

`wrap` returns a chat model class built the way LangChain documents custom models. Per call it
reads the flags for the run's user, then swaps the model, prompt, tools and settings before the
trace starts, and drops calls to off tools before the reply reaches the trace or the app.

`wrap_graph` binds a config factory to a graph, so per-run `configurable` values that the app
reads itself (e.g. a model name) come from the flags.
"""

from __future__ import annotations

import contextlib
import contextvars
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    SystemMessage,
    convert_to_messages,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import (
    Runnable,
    RunnableBinding,
    RunnableConfig,
    RunnableSerializable,
    ensure_config,
)
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ConfigDict, Field, PrivateAttr

from langchain_flagsmith.adapters._run import report_model_call
from langchain_flagsmith.catalog import BadRef, BuildFailed
from langchain_flagsmith.core import AgentFlags
from langchain_flagsmith.errors import ConfigError
from langchain_flagsmith.runconfig import FLAG_MODEL, SAFE_MESSAGE, RunConfig

CACHE_MAX = 64
# Call kwargs that carry tools. A model from another catalog entry gets its own fresh copy.
_TOOL_KWARGS = ("tools", "tool_choice", "parallel_tool_calls")
# `tool_choice` values that force no one tool by name.
_FREE_CHOICES = frozenset({"auto", "none", "required", "any"})
# Content block types that repeat a tool call (Responses API, v1 content blocks).
_CALL_BLOCKS = ("function_call", "tool_call", "tool_call_chunk")
# Where LangGraph keeps the run's Runtime (context, server_info) inside `configurable`.
_RUNTIME_KEY = "__pregel_runtime"
# Where LangGraph Server puts the logged-in user before the Runtime is built.
_AUTH_USER_KEY = "langgraph_auth_user"


@dataclass(frozen=True)
class _Call:
    """The flags for one model call."""

    run: RunConfig
    stopped: bool

    def off(self, name: str | None) -> bool:
        return name is not None and not self.run.tool_enabled(name)

    @property
    def has_off_tools(self) -> bool:
        return not all(self.run.tools.values())


_CURRENT: contextvars.ContextVar[_Call | None] = contextvars.ContextVar(
    "langchain_flagsmith_call", default=None
)


def read_run(flags: AgentFlags, config: RunnableConfig) -> RunConfig:
    """The flags for the user of this call. The user comes from the logged-in server user,
    then the runtime `context`, then `configurable` (same order as the other adapters).
    The LangGraph node and agent name go in as traits, so a segment can target one of them."""
    configurable = config.get("configurable") or {}
    runtime = configurable.get(_RUNTIME_KEY)
    if runtime is None:
        with contextlib.suppress(Exception):  # outside a graph, or langgraph not installed
            from langgraph.runtime import get_runtime

            runtime = get_runtime()
    server_info = getattr(runtime, "server_info", None)
    if server_info is None and configurable.get(_AUTH_USER_KEY) is not None:
        # Before the graph starts (wrap_graph) there is no Runtime yet, but the server has
        # already put the logged-in user here. Without this, a caller's user_id would win.
        server_info = {"user": configurable[_AUTH_USER_KEY]}
    identifier, traits = flags.identify_run(
        {
            "server_info": server_info,
            "context": getattr(runtime, "context", None),
            "configurable": configurable,
        }
    )
    metadata = config.get("metadata") or {}
    for trait, key in (("langgraph_node", "langgraph_node"), ("agent_name", "lc_agent_name")):
        if isinstance(metadata.get(key), str):
            # LangGraph sets these. They beat a caller's trait of the same name, so a caller
            # cannot pass as another agent to get its flags.
            traits[trait] = metadata[key]
    return flags.run_config(identifier, traits)


def _call_for(flags: AgentFlags, config: RunnableConfig | None) -> _Call:
    run = read_run(flags, ensure_config(config))
    return _Call(run, flags.stopped(run))


def _tool_name(tool: Any) -> str | None:
    """A tool's name in a call kwarg: nested `function.name` (Chat Completions) or flat `name`."""
    if not isinstance(tool, Mapping):
        return None
    return (tool.get("function") or {}).get("name") or tool.get("name")


def _raw_tool_name(tool: Any) -> str | None:
    try:
        return convert_to_openai_tool(tool)["function"]["name"]
    except Exception:  # a provider's built-in tool dict: no name, so it stays on
        return _tool_name(tool)


def _forced_tool(choice: Any) -> str | None:
    """The tool a `tool_choice` forces by name: "search_web", or a dict in the OpenAI,
    Responses or Anthropic shape. None for auto, none, required, any and True."""
    if isinstance(choice, str):
        return None if choice in _FREE_CHOICES else choice
    return _tool_name(choice)


def _drop_off_tools(kwargs: dict[str, Any], call: _Call) -> dict[str, Any]:
    """Call kwargs without off tools, in a shape the provider accepts.

    OpenAI rejects an empty `tools` list, and a `tool_choice` that forces a tool the list no
    longer has. So with no tool left, every tool kwarg goes and the model answers in text.
    A `tool_choice` that forces an off tool goes too, so the model picks from the on tools.
    """
    tools = kwargs.get("tools")
    if not call.has_off_tools or not tools:
        return kwargs
    kept = [t for t in tools if not call.off(_tool_name(t))]
    if not kept:
        return {k: v for k, v in kwargs.items() if k not in _TOOL_KWARGS}
    out = {**kwargs, "tools": kept}
    if call.off(_forced_tool(out.get("tool_choice"))):
        del out["tool_choice"]
    return out


def _on_tools(
    raw_tools: Sequence[Any], tool_kwargs: Mapping[str, Any], call: _Call
) -> tuple[list[Any], dict[str, Any]]:
    """The on tools and `bind_tools` kwargs, with the same rules as `_drop_off_tools`.
    The caller binds nothing when the list is empty."""
    kept = [t for t in raw_tools if not call.off(_raw_tool_name(t))]
    kwargs = dict(tool_kwargs)
    if not kept or call.off(_forced_tool(kwargs.get("tool_choice"))):
        kwargs.pop("tool_choice", None)
    return kept, kwargs


def _swap_prompt(messages: list[BaseMessage], prompt: str | None) -> list[BaseMessage]:
    """Replace the system prompt. A call with no system prompt is left alone."""
    if prompt is None or not messages or not isinstance(messages[0], SystemMessage):
        return messages
    return [SystemMessage(prompt), *messages[1:]]


def _as_messages(value: Any) -> list[BaseMessage] | None:
    if isinstance(value, PromptValue):
        return value.to_messages()
    if isinstance(value, (list, tuple)):
        return convert_to_messages(value)
    return None


def _strip_content(content: Any, call: _Call, blocked: set[Any]) -> Any:
    """Drop content blocks that repeat an off tool's call. `blocked` keeps stream indexes."""
    if not isinstance(content, list):
        return content
    kept = []
    for block in content:
        if isinstance(block, dict) and block.get("type") in _CALL_BLOCKS:
            key = block.get("index", id(block))
            if call.off(block.get("name")):
                blocked.add(key)
            if key in blocked:
                continue
        kept.append(block)
    return kept


def strip_message(message: Any, call: _Call) -> Any:
    """The reply without calls to off tools, so no tool runner ever gets one."""
    if not isinstance(message, AIMessage) or not call.has_off_tools or not message.tool_calls:
        return message
    return message.model_copy(
        update={
            "content": _strip_content(message.content, call, set()),
            "tool_calls": [c for c in message.tool_calls if not call.off(c["name"])],
            "additional_kwargs": {
                k: v for k, v in message.additional_kwargs.items() if k != "tool_calls"
            },
        }
    )


def strip_chunk(chunk: Any, call: _Call, blocked: set[Any]) -> Any:
    """A stream chunk without off tool calls. Later chunks of a blocked call carry no name,
    so `blocked` remembers its index for the rest of the stream."""
    if not isinstance(chunk, AIMessageChunk) or not call.has_off_tools:
        return chunk
    if not chunk.tool_call_chunks and not isinstance(chunk.content, list):
        return chunk
    kept = []
    for part in chunk.tool_call_chunks:
        if call.off(part.get("name")):
            blocked.add(part.get("index"))
        if part.get("index") not in blocked:
            kept.append(part)
    return AIMessageChunk(
        content=_strip_content(chunk.content, call, blocked),
        id=chunk.id,
        additional_kwargs={k: v for k, v in chunk.additional_kwargs.items() if k != "tool_calls"},
        tool_call_chunks=kept,
        usage_metadata=chunk.usage_metadata,
        response_metadata=chunk.response_metadata,
    )


def _freeze(params: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((key, repr(value)) for key, value in params.items()))


_KEPT_EXCLUDED = ("http_client", "http_async_client")


def _rebuild(base: BaseChatModel, params: Mapping[str, Any]) -> BaseChatModel:
    """A new model with the flagged settings, through its constructor, so client settings
    (timeout, retries) apply too. Other excluded fields are clients the model builds itself."""
    fields = type(base).model_fields
    kept = {
        name: getattr(base, name)
        for name in base.model_fields_set
        # The dev's own httpx clients (proxy, custom CA) are excluded from dumps but must survive.
        if name in fields and (not fields[name].exclude or name in _KEPT_EXCLUDED)
    }
    return type(base)(**{**kept, **params})


class FlaggedChatModel(BaseChatModel):
    """A chat model whose model, prompt, tools and settings come from Flagsmith per call."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    inner: BaseChatModel
    flags: AgentFlags = Field(exclude=True)
    raw_tools: list[Any] | None = None
    tool_kwargs: dict[str, Any] = Field(default_factory=dict)
    _cache: OrderedDict[Any, tuple[BaseChatModel, BaseChatModel]] = PrivateAttr(
        default_factory=OrderedDict
    )
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    # -- which flags apply ------------------------------------------------------------
    def _current(self) -> _Call:
        call = _CURRENT.get()
        return call if call is not None else _call_for(self.flags, None)

    @contextlib.contextmanager
    def _scope(self, config: RunnableConfig | None) -> Iterator[_Call]:
        call = _call_for(self.flags, config)
        token = _CURRENT.set(call)
        try:
            yield call
        finally:
            with contextlib.suppress(ValueError):  # a generator closed in another context
                _CURRENT.reset(token)

    def _base(self, ref: str | None) -> BaseChatModel:
        """The dev's own model, or the catalog model the flag names."""
        catalog = self.flags.catalog
        if catalog is None:
            if ref is not None:
                self.flags._warn(
                    FLAG_MODEL,
                    "no catalog",
                    code="LFS016",
                    what=f"flag {FLAG_MODEL} is set, but AgentFlags has no catalog",
                    fix="pass catalog=Catalog(...) to AgentFlags to list the models flags can pick",
                    recovery="the wrapped model keeps its own model",
                )
            return self.inner
        if ref is None or ref == catalog.default:
            return self.inner
        try:
            built = catalog.build(ref)
        except (BadRef, BuildFailed):  # already reported when the flag was read
            return self.inner
        if not isinstance(built, BaseChatModel):
            raise ConfigError(
                f'catalog entry "{ref}" did not build a LangChain chat model',
                fix="make the catalog builder return a chat model, e.g. ChatOpenAI(...)",
            )
        return built

    def _model(self, ref: str | None, params: Mapping[str, Any]) -> BaseChatModel:
        base = self._base(ref)
        if not params:
            return base
        key = (id(base), _freeze(params))
        with self._lock:
            hit = self._cache.get(key)
            if hit is None:
                # Keep `base` too: while cached, its id cannot be reused by another model.
                hit = self._cache[key] = (base, _rebuild(base, params))
                while len(self._cache) > CACHE_MAX:
                    self._cache.popitem(last=False)
            return hit[1]

    def _attempt(
        self, messages: list[BaseMessage], kwargs: dict[str, Any], call: _Call, ref: str | None
    ) -> tuple[BaseChatModel, list[BaseMessage], dict[str, Any]]:
        """The model, messages and kwargs for one try on `ref`. Settings go with the flagged
        model only, so a fallback try uses the fallback's own settings."""
        params = call.run.params if ref == call.run.model else {}
        base = self._base(ref)
        target = self._model(ref, params)
        messages = _swap_prompt(messages, call.run.prompt)
        kwargs = {**kwargs, **{k: v for k, v in params.items() if k in kwargs}}
        if base is not self.inner and self.raw_tools is not None:
            # Another catalog model may be another provider: format the tools for it.
            kept, tool_kwargs = _on_tools(self.raw_tools, self.tool_kwargs, call)
            kwargs = {k: v for k, v in kwargs.items() if k not in _TOOL_KWARGS}
            if kept:
                kwargs.update(target.bind_tools(kept, **tool_kwargs).kwargs)  # type: ignore[attr-defined]
        else:
            kwargs = _drop_off_tools(kwargs, call)
        return target, messages, kwargs

    # -- what the trace shows: the flagged model -----------------------------------------
    @property
    def _llm_type(self) -> str:
        call = self._current()
        return self._model(call.run.model, call.run.params)._llm_type

    @property
    def _identifying_params(self) -> dict[str, Any]:
        call = self._current()
        return dict(self._model(call.run.model, call.run.params)._identifying_params)

    def _get_invocation_params(self, stop: list[str] | None = None, **kwargs: Any) -> dict:
        call = self._current()
        target, _, kwargs = self._attempt([], kwargs, call, call.run.model)
        return target._get_invocation_params(stop=stop, **kwargs)

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        call = self._current()
        target, _, kwargs = self._attempt([], kwargs, call, call.run.model)
        return target._get_ls_params(stop=stop, **kwargs)

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable:
        """The dev's model formats the tools. The raw tools are kept for a catalog model."""
        flagged = self.model_copy(update={"raw_tools": list(tools), "tool_kwargs": kwargs})
        bound = self.inner.bind_tools(tools, **kwargs)
        return flagged.bind(**getattr(bound, "kwargs", {}))

    # -- public entry points: rewrite the input before the trace starts ------------------
    def _rewrite(self, value: Any, kwargs: dict[str, Any], call: _Call) -> tuple[Any, dict]:
        messages = _as_messages(value)
        if messages is None:
            return value, kwargs
        return _swap_prompt(messages, call.run.prompt), _drop_off_tools(kwargs, call)

    def invoke(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        with self._scope(config) as call:
            input, kwargs = self._rewrite(input, kwargs, call)
            return super().invoke(input, config, **kwargs)

    async def ainvoke(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        with self._scope(config) as call:
            input, kwargs = self._rewrite(input, kwargs, call)
            return await super().ainvoke(input, config, **kwargs)

    def stream(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Iterator:
        # A generator shares the caller's context, so the flags are set only while the
        # parent iterator runs, never while this generator is suspended at a yield.
        call = _call_for(self.flags, config)
        input, kwargs = self._rewrite(input, kwargs, call)
        it = super().stream(input, config, **kwargs)
        try:
            while True:
                token = _CURRENT.set(call)
                try:
                    chunk = next(it)
                except StopIteration:
                    return
                finally:
                    _CURRENT.reset(token)
                yield chunk
        finally:
            token = _CURRENT.set(call)
            try:
                it.close()  # type: ignore[attr-defined]
            finally:
                _CURRENT.reset(token)

    async def astream(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> AsyncIterator:
        call = _call_for(self.flags, config)
        input, kwargs = self._rewrite(input, kwargs, call)
        it = super().astream(input, config, **kwargs)
        try:
            while True:
                token = _CURRENT.set(call)
                try:
                    chunk = await it.__anext__()
                except StopAsyncIteration:
                    return
                finally:
                    _CURRENT.reset(token)
                yield chunk
        finally:
            token = _CURRENT.set(call)
            try:
                await it.aclose()  # type: ignore[attr-defined]
            finally:
                _CURRENT.reset(token)

    def generate(self, messages: list, stop: Any = None, callbacks: Any = None, **kwargs: Any):
        """Old-style callers (e.g. LLMChain) call `generate` directly."""
        call = self._current()
        rewritten = [self._rewrite(m, dict(kwargs), call) for m in messages]
        kwargs = rewritten[0][1] if rewritten else kwargs
        return super().generate([m for m, _ in rewritten], stop, callbacks, **kwargs)

    async def agenerate(
        self, messages: list, stop: Any = None, callbacks: Any = None, **kwargs: Any
    ):
        call = self._current()
        rewritten = [self._rewrite(m, dict(kwargs), call) for m in messages]
        kwargs = rewritten[0][1] if rewritten else kwargs
        return await super().agenerate([m for m, _ in rewritten], stop, callbacks, **kwargs)

    # -- the custom-model contract --------------------------------------------------------
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        call = self._current()
        if call.stopped:
            return _safe_result()

        refs: list[str | None] = []  # more than one means the guard fell back

        def attempt(ref: str | None) -> ChatResult:
            refs.append(ref)
            target, msgs, kw = self._attempt(messages, kwargs, call, ref)
            return target._generate(msgs, stop=stop, run_manager=run_manager, **kw)

        return self._observed(call, refs, lambda: self.flags.guarded(call.run, attempt))

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        call = self._current()
        if call.stopped:
            return _safe_result()

        refs: list[str | None] = []

        async def attempt(ref: str | None) -> ChatResult:
            refs.append(ref)
            target, msgs, kw = self._attempt(messages, kwargs, call, ref)
            return await target._agenerate(msgs, stop=stop, run_manager=run_manager, **kw)

        started = time.perf_counter()
        try:
            result = await self.flags.aguarded(call.run, attempt)
        except Exception:
            self._report(call, started, refs, error=True)
            raise
        return self._finish(call, result, started, refs)

    def _observed(
        self, call: _Call, refs: list[str | None], run: Callable[[], ChatResult]
    ) -> ChatResult:
        started = time.perf_counter()
        try:
            result = run()
        except Exception:
            self._report(call, started, refs, error=True)
            raise
        return self._finish(call, result, started, refs)

    def _finish(
        self, call: _Call, result: ChatResult, started: float, refs: list[str | None]
    ) -> ChatResult:
        for generation in result.generations:
            generation.message = strip_message(generation.message, call)
        first = result.generations[0].message if result.generations else None
        self._report(call, started, refs, result=first)
        return result

    def _report(
        self,
        call: _Call,
        started: float,
        refs: list[str | None],
        result: Any = None,
        error: bool = False,
    ) -> None:
        """Tell experiments the call ended. A call that fell back is not an exposure."""
        report_model_call(
            self.flags,
            call.run,
            started=started,
            fell_back=len(refs) > 1,
            result=result,
            error=error,
        )

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        call = self._current()
        if call.stopped:
            yield ChatGenerationChunk(message=AIMessageChunk(content=SAFE_MESSAGE))
            return
        target, messages, kwargs = self._attempt(messages, kwargs, call, call.run.model)
        stream = _StreamReport(self.flags, call)
        try:
            for chunk in target._stream(messages, stop=stop, run_manager=run_manager, **kwargs):
                yield stream.add(chunk)
        except Exception:
            stream.done(error=True)
            raise
        stream.done()

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        call = self._current()
        if call.stopped:
            yield ChatGenerationChunk(message=AIMessageChunk(content=SAFE_MESSAGE))
            return
        target, messages, kwargs = self._attempt(messages, kwargs, call, call.run.model)
        stream = _StreamReport(self.flags, call)
        try:
            async for chunk in target._astream(
                messages, stop=stop, run_manager=run_manager, **kwargs
            ):
                yield stream.add(chunk)
        except Exception:
            stream.done(error=True)
            raise
        stream.done()


class _StreamReport:
    """Strips each chunk and reports the whole streamed call once at the end."""

    def __init__(self, flags: AgentFlags, call: _Call):
        self._flags = flags
        self._call = call
        self._blocked: set[Any] = set()
        self._started = time.perf_counter()
        self._usage: AIMessageChunk | None = None

    def add(self, chunk: ChatGenerationChunk) -> ChatGenerationChunk:
        message = strip_chunk(chunk.message, self._call, self._blocked)
        if getattr(message, "usage_metadata", None):
            self._usage = message
        if message is chunk.message:
            return chunk
        return ChatGenerationChunk(message=message, generation_info=chunk.generation_info)

    def done(self, error: bool = False) -> None:
        report_model_call(
            self._flags,
            self._call.run,
            started=self._started,
            fell_back=False,
            result=self._usage,
            error=error,
        )


def _safe_result() -> ChatResult:
    return ChatResult(generations=[ChatGeneration(message=AIMessage(SAFE_MESSAGE))])


class FlaggedConfigurableModel(RunnableSerializable[Any, Any]):
    """For `init_chat_model(configurable_fields=...)`, which builds the real chat model per call.

    The flags go around it through public calls: a flagged catalog model replaces it, tools are
    bound per call without the off ones, the prompt is swapped on the way in, and off tool calls
    are dropped on the way out. The trace of the inner model can still show a dropped call.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    inner: Runnable
    flags: AgentFlags = Field(exclude=True)
    raw_tools: list[Any] | None = None
    tool_kwargs: dict[str, Any] = Field(default_factory=dict)

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> FlaggedConfigurableModel:
        return self.model_copy(update={"raw_tools": list(tools), "tool_kwargs": kwargs})

    def _prepare(
        self, input: Any, config: RunnableConfig | None
    ) -> tuple[Runnable, Any, RunnableConfig, _Call]:
        config = ensure_config(config)
        call = _call_for(self.flags, config)
        runnable = self.inner
        catalog = self.flags.catalog
        ref = call.run.model
        if catalog is not None and ref is not None and ref != catalog.default:
            with contextlib.suppress(BadRef, BuildFailed):
                built = catalog.build(ref)
                runnable = _rebuild(built, call.run.params) if call.run.params else built
        elif call.run.params:
            runnable = runnable.bind(**call.run.params)
        if self.raw_tools is not None:
            kept, tool_kwargs = _on_tools(self.raw_tools, self.tool_kwargs, call)
            if kept:
                runnable = runnable.bind_tools(kept, **tool_kwargs)  # type: ignore[attr-defined]
        messages = _as_messages(input)
        if messages is not None:
            input = _swap_prompt(messages, call.run.prompt)
        return runnable, input, config, call

    def invoke(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        runnable, input, config, call = self._prepare(input, config)
        if call.stopped:
            return AIMessage(SAFE_MESSAGE)
        return strip_message(runnable.invoke(input, config, **kwargs), call)

    async def ainvoke(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        runnable, input, config, call = self._prepare(input, config)
        if call.stopped:
            return AIMessage(SAFE_MESSAGE)
        return strip_message(await runnable.ainvoke(input, config, **kwargs), call)

    def stream(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Iterator:
        runnable, input, config, call = self._prepare(input, config)
        if call.stopped:
            yield AIMessageChunk(content=SAFE_MESSAGE)
            return
        blocked: set[Any] = set()
        for chunk in runnable.stream(input, config, **kwargs):
            yield strip_chunk(chunk, call, blocked)

    async def astream(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> AsyncIterator:
        runnable, input, config, call = self._prepare(input, config)
        if call.stopped:
            yield AIMessageChunk(content=SAFE_MESSAGE)
            return
        blocked: set[Any] = set()
        async for chunk in runnable.astream(input, config, **kwargs):
            yield strip_chunk(chunk, call, blocked)


def wrap_model(flags: AgentFlags, model: Runnable) -> Runnable:
    if isinstance(model, BaseChatModel):
        return FlaggedChatModel(inner=model, flags=flags)
    if isinstance(model, Runnable) and hasattr(model, "bind_tools"):
        # init_chat_model(configurable_fields=...) returns a model picked per call.
        return FlaggedConfigurableModel(inner=model, flags=flags)
    raise ConfigError(
        f"flags.wrap() got {type(model).__name__}, not a chat model",
        fix="wrap the chat model itself, before bind_tools or a pipe, e.g. "
        'flags.wrap(init_chat_model("openai:gpt-5-mini"))',
    )


def wrap_graph(
    flags: AgentFlags,
    graph: Runnable,
    configurable: Callable[[RunConfig], Mapping[str, Any]],
) -> Runnable:
    """The graph with `configurable` values from the flags. A None value keeps the app's own.
    The user is the logged-in server user, then `configurable`. The runtime `context` is not
    built yet when this runs."""
    if not callable(configurable):
        raise ConfigError(
            "flags.wrap_graph() needs configurable=<function>",
            fix='e.g. flags.wrap_graph(graph, configurable=lambda run: {"model": run.model})',
        )

    def factory(config: RunnableConfig) -> RunnableConfig:
        run = read_run(flags, config)
        values = {key: value for key, value in configurable(run).items() if value is not None}
        return {"configurable": values} if values else {}

    return RunnableBinding(bound=graph, config_factories=[factory])
