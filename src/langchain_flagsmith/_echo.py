"""EchoChatModel. Imports langchain-core, so only `testing` loads it, on demand."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

PROMPT_CHARS = 40


class EchoChatModel(BaseChatModel):
    """A chat model that replies with the config it got. For runs with no model key."""

    model_name: str = "echo"
    tool_names: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "echo"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> EchoChatModel:
        names = [convert_to_openai_tool(tool)["function"]["name"] for tool in tools]
        return self.model_copy(update={"tool_names": names})

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        system = next(
            (
                m.content
                for m in messages
                if isinstance(m, SystemMessage) and isinstance(m.content, str)
            ),
            "",
        )
        prompt = re.sub(r"\s+", " ", system).strip()[:PROMPT_CHARS]
        reply = (
            f'[echo model, no key set] model={self.model_name} prompt="{prompt}" '
            f"tools={','.join(self.tool_names)}"
        )
        used_in = sum(len(str(m.content).split()) for m in messages)
        used_out = len(reply.split())
        usage = {
            "input_tokens": used_in,
            "output_tokens": used_out,
            "total_tokens": used_in + used_out,
        }
        message = AIMessage(content=reply, usage_metadata=usage)
        return ChatResult(generations=[ChatGeneration(message=message)])
