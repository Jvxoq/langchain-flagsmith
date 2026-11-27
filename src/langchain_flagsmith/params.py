"""Per-model settings schemas (B2). Each catalog entry says which `llm_params` it accepts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Int:
    lo: int
    hi: int

    def accepts(self, value: Any) -> bool:
        return (
            isinstance(value, int) and not isinstance(value, bool) and self.lo <= value <= self.hi
        )

    def describe(self) -> str:
        return f"a whole number from {self.lo} to {self.hi}"


@dataclass(frozen=True)
class Float:
    lo: float
    hi: float

    def accepts(self, value: Any) -> bool:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and self.lo <= value <= self.hi
        )

    def describe(self) -> str:
        return f"a number from {self.lo} to {self.hi}"


@dataclass(frozen=True)
class Str:
    choices: tuple[str, ...] | None = None

    def accepts(self, value: Any) -> bool:
        return isinstance(value, str) and (self.choices is None or value in self.choices)

    def describe(self) -> str:
        return f"one of: {', '.join(self.choices)}" if self.choices else "text"


@dataclass(frozen=True)
class Bool:
    def accepts(self, value: Any) -> bool:
        return isinstance(value, bool)

    def describe(self) -> str:
        return "true or false"


Schema = Mapping[str, "Int | Float | Str | Bool | Schema"]


class Params:
    """A schema for `llm_params`. `validate` keeps what fits and says what it dropped."""

    def __init__(
        self, schema: Schema, *, extra: Schema | None = None, drop: tuple[str, ...] | list[str] = ()
    ):
        merged = {**schema, **(extra or {})}
        self.schema: Schema = {key: rule for key, rule in merged.items() if key not in drop}

    def validate(self, values: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
        return _validate(self.schema, values, prefix="")


def _validate(
    schema: Schema, values: Mapping[str, Any], prefix: str
) -> tuple[dict[str, Any], list[str]]:
    accepted: dict[str, Any] = {}
    problems: list[str] = []
    for key, value in values.items():
        name = f"{prefix}{key}"
        rule = schema.get(key)
        if rule is None:
            problems.append(f'"{name}" is not allowed for this model')
        elif isinstance(rule, Mapping):
            if not isinstance(value, Mapping):
                problems.append(f'"{name}" must be an object')
                continue
            inner, inner_problems = _validate(rule, value, prefix=f"{name}.")
            problems.extend(inner_problems)
            if inner:
                accepted[key] = inner
        elif rule.accepts(value):
            accepted[key] = value
        else:
            problems.append(f'"{name}" must be {rule.describe()}')
    return accepted, problems


class OpenAIParams(Params):
    def __init__(self, extra: Schema | None = None, drop: tuple[str, ...] | list[str] = ()):
        super().__init__(
            {
                "temperature": Float(0, 2),
                "top_p": Float(0, 1),
                "max_tokens": Int(1, 1_000_000),
                "seed": Int(0, 2**31 - 1),
                "reasoning_effort": Str(("minimal", "low", "medium", "high")),
                "service_tier": Str(("auto", "default", "flex", "priority")),
            },
            extra=extra,
            drop=drop,
        )


class AnthropicParams(Params):
    """No `temperature` by default: some Claude models reject it. Add it with `extra=`."""

    def __init__(self, extra: Schema | None = None, drop: tuple[str, ...] | list[str] = ()):
        super().__init__(
            {
                "max_tokens": Int(1, 128_000),
                "top_k": Int(0, 1000),
                "thinking": {"type": Str(("enabled",)), "budget_tokens": Int(1024, 32_000)},
            },
            extra=extra,
            drop=drop,
        )
