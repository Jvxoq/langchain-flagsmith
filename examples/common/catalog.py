"""Model catalog for the example agents. One provider is picked from env.

OPENAI_API_KEY (gpt-5-mini / gpt-5), else ANTHROPIC_API_KEY (claude-haiku-5-5 / claude-sonnet-5-5),
else the echo model. The flag `llm_model` is `fast` or `smart`.
FAST_MODEL / SMART_MODEL override the model names, e.g. for an OpenAI-compatible
gateway set through OPENAI_BASE_URL.
"""

from __future__ import annotations

import os

from langchain_flagsmith.catalog import Catalog, Fixed
from langchain_flagsmith.params import AnthropicParams, Float, Int, OpenAIParams, Params

MODELS = {
    "openai": ("gpt-5-mini", "gpt-5"),
    "anthropic": ("claude-haiku-5-5", "claude-sonnet-5-5"),
}


def provider() -> str:
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "echo"


def provider_label() -> str:
    p = provider()
    if p == "echo":
        return "echo model (no key set)"
    fast, smart = _names(p)
    return f"{p} {fast} / {smart}"


def _names(p: str) -> tuple[str, str]:
    fast, smart = MODELS.get(p, ("fast", "smart"))
    if p == "echo":
        return fast, smart
    return os.environ.get("FAST_MODEL") or fast, os.environ.get("SMART_MODEL") or smart


def _builder(p: str, name: str):
    if p == "openai":
        from langchain_openai import ChatOpenAI

        base = os.environ.get("OPENAI_BASE_URL") or None
        return lambda: ChatOpenAI(model=name, base_url=base)
    if p == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return lambda: ChatAnthropic(model=name)
    from langchain_flagsmith.testing import EchoChatModel

    return lambda: EchoChatModel(model_name=name)


def _params(p: str) -> Params:
    """The `llm_params` keys each provider's models accept."""
    if p == "openai":
        return OpenAIParams()
    if p == "anthropic":
        return AnthropicParams()
    return Params({"temperature": Float(0, 2), "max_tokens": Int(1, 1_000_000)})


def build_catalog() -> Catalog:
    p = provider()
    fast, smart = _names(p)
    return Catalog(
        default="fast",
        entries=[
            Fixed("fast", _builder(p, fast), params=_params(p)),
            Fixed("smart", _builder(p, smart), params=_params(p)),
        ],
    )
