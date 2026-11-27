"""AgentFlags methods for adapters. No LangChain import here: adapters load on demand."""

import importlib
from collections.abc import Awaitable, Callable, Iterable
from types import ModuleType
from typing import Any

from langchain_flagsmith.errors import MissingExtraError
from langchain_flagsmith.runconfig import RunConfig, stored_config

try:  # LangGraph reads the annotation of `node` at run time, so it must resolve
    from langchain_core.runnables import RunnableConfig
except ImportError:  # no langchain installed: the adapters raise MissingExtraError later
    RunnableConfig = Any  # type: ignore[assignment,misc]

_EXTRA_PACKAGES = frozenset({"langchain", "langchain_core", "langgraph"})


def tool_name(tool: Any) -> str | None:
    """The name of a tool object, a tool dict or an OpenAI-style function dict."""
    if isinstance(tool, dict):
        return tool.get("name") or (tool.get("function") or {}).get("name")
    return getattr(tool, "name", None)


class AdapterMethods:
    """Mixed into AgentFlags. Needs `run_config` and `guarded` from it."""

    def config_for(self, state_or_cfg: Any) -> RunConfig:
        """The run's RunConfig from a run state or a RunConfig. Reads fresh flags if it has none."""
        return stored_config(state_or_cfg) or self.run_config()  # type: ignore[attr-defined]

    def prompt(self, state_or_cfg: Any, default: str | None = None) -> str | None:
        prompt = self.config_for(state_or_cfg).prompt
        return default if prompt is None else prompt

    def allowed_tools(self, state_or_cfg: Any, tools: Iterable[Any]) -> list[Any]:
        """The tools this run may show the model. A tool with no name stays."""
        config = self.config_for(state_or_cfg)
        return [t for t in tools if (name := tool_name(t)) is None or config.tool_enabled(name)]

    def tool_blocked(self, state_or_cfg: Any, name: str) -> bool:
        return not self.config_for(state_or_cfg).tool_enabled(name)

    def model(self, state_or_cfg: Any, default: Any = None) -> Any:
        """A chat model for this run: the flagged one, or `default`. Needs the `langchain` extra."""
        return self._adapter("langchain", "langchain", "flags.model()").flagged_model(
            self, state_or_cfg, default
        )

    def middleware(self, *, manage_prompt: bool = True) -> Any:
        """Middleware for `create_agent`. Needs the `agent` extra."""
        return self._adapter("middleware", "agent", "flags.middleware()").FlagsMiddleware(
            self, manage_prompt=manage_prompt
        )

    def node(
        self, state: Any, config: RunnableConfig | None = None, runtime: Any = None
    ) -> dict[str, Any]:
        """First node of a LangGraph graph. Reads flags once and saves them in the state."""
        return self._graph().read_flags(self, state, config, runtime)

    def route_if_disabled(self, state: Any) -> str:
        """Edge function. Returns "continue", or END when the kill switch is off."""
        return self._graph().route_if_disabled(self, state)

    def tool_guard(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        """For `ToolNode(wrap_tool_call=...)`. Blocks a call to a tool that is off."""
        return self._graph().guard_tool(self, request, handler)

    async def atool_guard(self, request: Any, handler: Callable[[Any], Awaitable[Any]]) -> Any:
        """For `ToolNode(awrap_tool_call=...)`."""
        return await self._graph().aguard_tool(self, request, handler)

    def _graph(self) -> ModuleType:
        return self._adapter("langgraph", "langgraph", "the LangGraph helpers")

    def _adapter(self, module: str, extra: str, feature: str) -> ModuleType:
        try:
            return importlib.import_module(f"langchain_flagsmith.adapters.{module}")
        except ImportError as exc:
            if (exc.name or "").split(".")[0] in _EXTRA_PACKAGES:
                raise MissingExtraError(extra, feature) from exc
            raise
