"""RunConfig and the read rules (B5 to B9): flags are read once per run into plain values."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import asdict, dataclass, field, fields
from typing import Any

from flagsmith.models import Flags

from langchain_flagsmith.catalog import BadRef, BuildFailed, Catalog
from langchain_flagsmith.errors import WarnOnce
from langchain_flagsmith.params import Params

FLAG_ENABLED = "agent_enabled"
FLAG_MODEL = "llm_model"
FLAG_PARAMS = "llm_params"
FLAG_PROMPT = "system_prompt"
TOOL_PREFIX = "tool_"
STATE_KEY = "agent_flags"
SAFE_MESSAGE = "This assistant is turned off right now. Please try again later."
BLOCKED_TOOL_MESSAGE = "This tool is turned off."


def tool_flag(tool_name: str) -> str:
    """`web-search` becomes `tool_web_search`."""
    return TOOL_PREFIX + re.sub(r"[^a-z0-9_]", "_", tool_name.lower())


@dataclass(frozen=True)
class RunConfig:
    """What one run uses. Plain values, so a checkpointer can save it.

    `tools` maps each tool flag found (name without the `tool_` prefix) to on or off.
    A tool with no flag is on and not listed.
    `fallbacks` names flags that exist but could not be used.
    """

    model: str | None
    params: dict[str, Any]
    prompt: str | None
    tools: dict[str, bool]
    enabled: bool
    variants: dict[str, dict[str, Any]]
    source: str
    fallbacks: list[str]
    # Who ran it, for experiments (B13). Set by AgentFlags.run_config.
    run_id: str | None = None
    identifier: str | None = None
    traits: dict[str, Any] = field(default_factory=dict)
    # The environment-level kill switch at run start. A later flip to off stops the run.
    env_enabled: bool = True

    def tool_enabled(self, tool_name: str) -> bool:
        return self.tools.get(tool_flag(tool_name)[len(TOOL_PREFIX) :], True)

    def to_dict(self) -> dict[str, Any]:
        """Plain values for a graph state key."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> RunConfig:
        return cls(**{f.name: values[f.name] for f in fields(cls) if f.name in values})


_REQUIRED = frozenset(
    f.name
    for f in fields(RunConfig)
    if f.name not in ("run_id", "identifier", "traits", "env_enabled")
)
# Key of the signature that `AgentFlags.seal` adds to the state copy of a RunConfig.
SEAL_KEY = "seal"


def saved_values(state_or_cfg: Any) -> RunConfig | Mapping[str, Any] | None:
    """The saved RunConfig, or its plain values, in a run state. None when there is none."""
    if isinstance(state_or_cfg, RunConfig):
        return state_or_cfg
    if not isinstance(state_or_cfg, Mapping):
        # A pydantic or dataclass graph state keeps the config as an attribute.
        saved = getattr(state_or_cfg, STATE_KEY, None)
        return saved if isinstance(saved, (RunConfig, Mapping)) else None
    saved = state_or_cfg.get(STATE_KEY)
    if isinstance(saved, (RunConfig, Mapping)):
        return saved
    if saved is None and state_or_cfg.keys() >= _REQUIRED:
        return state_or_cfg
    return None


def config_from_values(values: Mapping[str, Any]) -> RunConfig | None:
    """A RunConfig from plain values. None when a field is missing or has the wrong shape,
    e.g. a checkpoint written by another version."""
    if not values.keys() >= _REQUIRED:
        return None
    try:
        return RunConfig.from_dict(values)
    except (TypeError, ValueError):
        return None


def read_run_config(
    flags: Flags,
    flag_names: Collection[str],
    catalog: Catalog | None,
    warn: WarnOnce,
    source: str,
) -> RunConfig:
    return _Reader(flags, flag_names, catalog, warn).read(source)


class _Reader:
    def __init__(
        self, flags: Flags, flag_names: Collection[str], catalog: Catalog | None, warn: WarnOnce
    ):
        self.flags = flags
        self.flag_names = flag_names
        self.catalog = catalog
        self.warn = warn
        self.fallbacks: list[str] = []
        self.variants: dict[str, dict[str, Any]] = {}

    def read(self, source: str) -> RunConfig:
        model = self._value(FLAG_MODEL, self._check_model)
        if model is None and self.catalog is not None:
            model = self.catalog.default
        params = self._value(FLAG_PARAMS, lambda raw: self._check_params(raw, model))
        prompt = self._value(FLAG_PROMPT, self._check_prompt)
        enabled_flag = self._flag(FLAG_ENABLED)
        return RunConfig(
            model=model,
            params=params or {},
            prompt=prompt,
            tools=self._tools(),
            enabled=True if enabled_flag is None else enabled_flag.enabled,
            variants=self.variants,
            source=source,
            fallbacks=self.fallbacks,
        )

    def _flag(self, name: str):
        return self.flags.get_flag(name) if name in self.flag_names else None

    def _value(self, name: str, check: Callable[[Any], Any]) -> Any:
        """The checked value of a value flag, or None. A toggle that is off is missing (B7)."""
        flag = self._flag(name)
        if flag is None:
            return None
        value = check(flag.value) if flag.enabled else None
        if value is None:
            self.fallbacks.append(name)
            return None
        self._note_variant(flag)
        return value

    def _note_variant(self, flag) -> None:
        if flag.variant is None:
            return
        experiment = flag.experiment
        self.variants[flag.feature_name] = {
            "variant": flag.variant,
            "value": flag.value,
            "experiment_id": experiment.id if experiment and experiment.in_experiment else None,
        }

    def _check_model(self, raw: Any) -> str | None:
        ref = "" if raw is None else str(raw).strip()
        if not ref or self.catalog is None:
            return ref or None
        try:
            self.catalog.build(ref)
        except BadRef as exc:
            self.warn(
                FLAG_MODEL,
                str(exc),
                code="LFS011",
                what=f"flag {FLAG_MODEL} has a bad value: {exc}",
                fix=f"set {FLAG_MODEL} to one of: {self.catalog.allowed_refs()}",
                recovery=f'this flag uses the default model "{self.catalog.default}"',
            )
            return None
        except BuildFailed as exc:
            self._warn_build_failed(ref, exc)
            return None
        return ref

    def _warn_build_failed(self, ref: str, failed: BuildFailed) -> None:
        missing = failed.cause_name
        fix = (
            f"pip install {missing.split('.')[0].replace('_', '-')}"
            if missing
            else f'fix the builder of catalog entry "{ref.partition(":")[0]}"; the cause is above'
        )
        self.warn(
            FLAG_MODEL,
            f"build:{ref}",
            code="LFS012",
            what=f'the builder for "{ref}" raised',
            cause=failed.cause,
            fix=fix,
            recovery="this flag uses the default model",
        )

    def _check_params(self, raw: Any, model: str | None) -> dict[str, Any] | None:
        if raw is None or raw == "":
            return None
        values = self._json_object(raw)
        if values is None:
            return None
        if not values:
            return {}
        schema = self._params_schema(model)
        if schema is None:
            self._bad_params(
                "the model entry takes no llm_params", "give the catalog entry params="
            )
            return None
        accepted, problems = schema.validate(values)
        for problem in problems:
            self._bad_params(problem, "set llm_params to keys the model entry allows")
        return accepted

    def _json_object(self, raw: Any) -> dict[str, Any] | None:
        try:
            values = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            values = None
        if not isinstance(values, dict):
            self._bad_params(
                "the value is not a JSON object",
                'set llm_params to a JSON object, e.g. {"max_tokens": 1024}',
            )
            return None
        return values

    def _bad_params(self, problem: str, fix: str) -> None:
        self.warn(
            FLAG_PARAMS,
            problem,
            code="LFS011",
            what=f"flag {FLAG_PARAMS} has a bad value: {problem}",
            fix=fix,
            recovery="the bad part is dropped and the model keeps its own setting",
        )

    def _params_schema(self, model: str | None) -> Params | None:
        if self.catalog is None or model is None:
            return None
        return self.catalog.resolve(model)[0].params

    @staticmethod
    def _check_prompt(raw: Any) -> str | None:
        text = "" if raw is None else str(raw)
        return text if text.strip() else None

    def _tools(self) -> dict[str, bool]:
        """Keys use the same spelling as `tool_flag`, so `tool_Web-Search` turns off `web_search`.
        When two flags land on one key, off wins."""
        tools: dict[str, bool] = {}
        for name in sorted(n for n in self.flag_names if n.startswith(TOOL_PREFIX)):
            key = tool_flag(name[len(TOOL_PREFIX) :])[len(TOOL_PREFIX) :]
            tools[key] = tools.get(key, True) and self._tool_on(self._flag(name))
        return tools

    def _tool_on(self, flag) -> bool:
        """Toggle first, then value (B5). A bad value leaves the tool on."""
        if not flag.enabled:
            return False
        value = "" if flag.value is None else str(flag.value).strip().lower()
        if value in ("", "on", "off"):
            self._note_variant(flag)
            return value != "off"
        self.warn(
            flag.feature_name,
            f"value:{value}",
            code="LFS011",
            what=f"flag {flag.feature_name} has a bad value: {value!r}",
            fix=f"set {flag.feature_name} to on or off",
            recovery="the tool stays on",
        )
        return True
