"""The catalog (B1): the models an app allows, written in code. Flags only pick a name."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from langchain_flagsmith.errors import ConfigError, cause_text, mask_keys
from langchain_flagsmith.params import Params

CACHE_MAX = 64
FAILURE_TTL_S = 60.0


class _UseDefault:
    def __repr__(self) -> str:
        return "USE_DEFAULT"


USE_DEFAULT = _UseDefault()


@dataclass
class _Entry:
    name: str
    build: Callable[..., Any]
    params: Params | None = field(default=None, kw_only=True)
    fallback: str | None | _UseDefault = field(default=USE_DEFAULT, kw_only=True)
    cache_ttl: float = field(default=600.0, kw_only=True)
    is_model_error: Callable[[BaseException], bool] | None = field(default=None, kw_only=True)


@dataclass
class Fixed(_Entry):
    """One exact model. `build()` takes no argument."""


@dataclass
class Open(_Entry):
    """A family of models. `build(model_name)` gets the name after the colon in the flag.

    `models` must be a non-empty list: the dashboard can only pick a name on that list.
    """

    models: list[str] | None = field(default=None, kw_only=True)


class BadRef(ValueError):
    """The flag names no usable catalog entry."""


class BuildFailed(Exception):
    """A builder raised. `cause` is a masked one-line string, never the raw exception.

    `cause_name` is the missing module when the builder hit an ImportError.
    """

    def __init__(self, cause: str, cause_name: str | None = None):
        super().__init__(cause)
        self.cause = cause
        self.cause_name = cause_name

    @classmethod
    def from_exception(cls, exc: BaseException) -> BuildFailed:
        name = exc.name if isinstance(exc, ImportError) and exc.name else None
        return cls(mask_keys(cause_text(exc)), name)


class Catalog:
    def __init__(
        self,
        default: str,
        entries: list[Fixed | Open],
        *,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.entries = {entry.name: entry for entry in entries}
        if len(self.entries) != len(entries):
            raise ConfigError(
                "catalog entry names are not unique",
                fix="give every Fixed and Open entry its own name",
            )
        if any(":" in name for name in self.entries):
            raise ConfigError(
                'a catalog entry name contains ":"',
                fix='remove ":" from the entry name; it separates entry and model in flags',
            )
        if default not in self.entries or isinstance(self.entries[default], Open):
            raise ConfigError(
                f'catalog default "{default}" is not a Fixed entry in the catalog',
                fix="set default to the name of a Fixed entry",
            )
        for name, entry in self.entries.items():
            if isinstance(entry, Open) and not entry.models:
                raise ConfigError(
                    f'catalog entry "{name}" is Open with no models list',
                    fix=f'give entry "{name}" a models list: Open("{name}", build, models=[...])',
                )
        self.default = default
        self._clock = clock
        self._lock = threading.Lock()
        self._built: OrderedDict[tuple[str, str | None], tuple[float, Any]] = OrderedDict()
        self._failed: dict[tuple[str, str | None], tuple[float, BuildFailed]] = {}
        # One lock per model, so callers that miss the cache at once build it only once.
        self._building: dict[tuple[str, str | None], threading.Lock] = {}

    def allowed_refs(self) -> str:
        return ", ".join(
            f"{name}:<model>" if isinstance(entry, Open) else name
            for name, entry in self.entries.items()
        )

    def resolve(self, ref: str) -> tuple[Fixed | Open, str | None]:
        name, sep, model = ref.strip().partition(":")
        entry = self.entries.get(name)
        if entry is None:
            raise BadRef(f'"{ref}" is not a catalog entry')
        if isinstance(entry, Fixed):
            if sep:
                raise BadRef(f'entry "{name}" takes no model name')
            return entry, None
        if not model:
            raise BadRef(f'entry "{name}" needs a model name, e.g. {name}:<model>')
        if not entry.models or model not in entry.models:
            raise BadRef(f'"{model}" is not on the model list of entry "{name}"')
        return entry, model

    def build(self, ref: str) -> Any:
        """Return the built model. Cached, so a repeat call makes no builder call."""
        entry, model = self.resolve(ref)
        key = (entry.name, model)
        with self._lock:
            building = self._building.setdefault(key, threading.Lock())
        with building:
            now = self._clock()
            with self._lock:
                failed = self._failed.get(key)
                if failed and failed[0] > now:
                    raise BuildFailed(failed[1].cause, failed[1].cause_name)
                hit = self._built.get(key)
                if hit and hit[0] > now:
                    return hit[1]
            try:
                built = entry.build() if model is None else entry.build(model)
            except Exception as exc:
                error = BuildFailed.from_exception(exc)
                self._remember_failure(key, now, error)
                raise error from exc
            with self._lock:
                self._built[key] = (now + entry.cache_ttl, built)
                self._built.move_to_end(key)
                while len(self._built) > CACHE_MAX:
                    self._built.popitem(last=False)
            return built

    def _remember_failure(
        self, key: tuple[str, str | None], now: float, error: BuildFailed
    ) -> None:
        with self._lock:
            self._failed[key] = (now + FAILURE_TTL_S, error)
            if len(self._failed) > CACHE_MAX:
                self._failed = {k: v for k, v in self._failed.items() if v[0] > now}
                while len(self._failed) > CACHE_MAX:
                    self._failed.pop(next(iter(self._failed)))

    def fallback_ref(self, ref: str) -> str | None:
        """The ref the guard retries on. None means no retry."""
        entry, _ = self.resolve(ref)
        target = self.default if entry.fallback is USE_DEFAULT else entry.fallback
        return None if target == ref else target
