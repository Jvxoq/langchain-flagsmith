"""Trace metadata for a model call (B10). Plain values only: no key and no URL."""

from __future__ import annotations

import hashlib
from typing import Any

from langchain_flagsmith.runconfig import RunConfig

PREFIX = "flagsmith."


def prompt_hash(prompt: str | None) -> str | None:
    return None if prompt is None else hashlib.sha256(prompt.encode()).hexdigest()[:12]


def trace_metadata(config: RunConfig, model_ref: str | None = None) -> dict[str, Any]:
    """Flat keys for Langfuse and LangSmith filters. `model_ref` is the model that ran."""
    experiments = {
        flag: info["experiment_id"]
        for flag, info in config.variants.items()
        if info.get("experiment_id") is not None
    }
    metadata = {
        "model": model_ref if model_ref is not None else config.model,
        "prompt_hash": prompt_hash(config.prompt),
        "params": dict(config.params),
        "tools_off": sorted(name for name, on in config.tools.items() if not on),
        "fallbacks": list(config.fallbacks),
        "variants": {
            flag: info["variant"]
            for flag, info in config.variants.items()
            if info.get("variant") is not None
        },
        "experiments": experiments,
    }
    return {PREFIX + key: value for key, value in metadata.items()}
