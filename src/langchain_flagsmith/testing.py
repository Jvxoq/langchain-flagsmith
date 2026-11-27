"""Test helpers: `FakeFlagsmith` stands in for the server, `EchoChatModel` for a model."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import requests

from langchain_flagsmith.core import AgentFlags
from langchain_flagsmith.errors import MissingExtraError

__all__ = ["EchoChatModel", "FakeFlagsmith"]  # noqa: F822 (EchoChatModel loads on demand)


@dataclass
class _Feature:
    value: Any
    enabled: bool
    variants: Mapping[str, tuple[Any, float]] = field(default_factory=dict)
    experiment: tuple[int, str] | None = None


class FakeFlagsmith:
    """An in-memory Flagsmith environment. Set flags, then call `agent_flags()` for a client.

    Counters: `fetches` counts document fetches. `usage_posts` holds each usage count payload sent.
    """

    def __init__(self, flags: Mapping[str, Any] | None = None):
        self._features: dict[str, _Feature] = {}
        self._segments: list[dict[str, Any]] = []
        self._identity_overrides: dict[str, dict[str, Any]] = {}
        self._error: Exception | None = None
        self._delay = 0.0
        self._lock = threading.Lock()
        self.fetches = 0
        self.usage_posts: list[dict[str, int]] = []
        for name, value in (flags or {}).items():
            self.set(name, value)

    def set(
        self,
        name: str,
        value: Any = None,
        *,
        enabled: bool = True,
        variants: Mapping[str, tuple[Any, float]] | None = None,
        experiment: tuple[int, str] | None = None,
    ) -> None:
        """Create or change a flag. `variants` maps a key to (value, percentage) for a split."""
        with self._lock:
            self._features[name] = _Feature(value, enabled, variants or {}, experiment)

    def remove(self, name: str) -> None:
        with self._lock:
            del self._features[name]

    def add_segment(self, name: str, trait: str, equals: str, overrides: Mapping[str, Any]) -> None:
        """Users whose `trait` equals `equals` get these flag values (all on)."""
        condition = {"operator": "EQUAL", "property_": trait, "value": equals}
        self._add_segment(
            name, condition, {flag: (value, True) for flag, value in overrides.items()}
        )

    def require(self, flag: str, prerequisite: str) -> None:
        """Make `flag` count as off while `prerequisite` is off, like a Flagsmith prerequisite."""
        condition = {
            "operator": "NOT_EQUAL",
            "property_": f'$.flags["{prerequisite}"].enabled',
            "value": "true",
        }
        self._add_segment(
            f"{flag}-depends-on-{prerequisite}",
            condition,
            {flag: (self._features[flag].value, False)},
        )

    def add_identity_override(
        self, identifier: str, flag: str, value: Any, enabled: bool = True
    ) -> None:
        with self._lock:
            self._identity_overrides.setdefault(identifier, {})[flag] = (value, enabled)

    def fail(self, status: int | None = None) -> None:
        """Make every fetch fail: like an HTTP answer with `status`, else a lost connection."""
        if status is None:
            self._error = requests.ConnectionError("connection refused")
            return
        response = requests.Response()
        response.status_code = status
        self._error = requests.HTTPError(f"{status} error", response=response)

    def recover(self) -> None:
        self._error = None

    def slow(self, seconds: float) -> None:
        """Make every fetch take this long."""
        self._delay = seconds

    def fetch_document(self) -> dict[str, Any]:
        with self._lock:
            self.fetches += 1
        time.sleep(self._delay)
        if self._error is not None:
            raise self._error
        return self._document()

    def send_usage(self, counts: dict[str, int]) -> None:
        self.usage_posts.append(counts)

    def agent_flags(self, **kwargs: Any) -> AgentFlags:
        """An AgentFlags that reads this fake. No restart file unless you pass `lkg_path`."""
        options: dict[str, Any] = {
            "api_url": "http://fake.test/api/v1/",
            "lkg_path": None,
            "refresh_interval": 300,
            **kwargs,
        }
        flags = AgentFlags("ser.fakefakefakefake", **options)
        flags._transport = self
        return flags

    def _add_segment(
        self, name: str, condition: dict[str, Any], overrides: Mapping[str, Any]
    ) -> None:
        with self._lock:
            self._segments.append(
                {"name": name, "condition": condition, "overrides": dict(overrides)}
            )

    def _document(self) -> dict[str, Any]:
        with self._lock:
            ids = {name: number for number, name in enumerate(self._features, start=1)}
            return {
                "api_key": "fake-environment",
                "name": "Fake",
                "feature_states": [
                    _feature_state(
                        ids[name],
                        name,
                        feature.value,
                        feature.enabled,
                        feature.variants,
                        feature.experiment,
                    )
                    for name, feature in self._features.items()
                ],
                "identity_overrides": [
                    {
                        "identifier": identifier,
                        "identity_features": [
                            _feature_state(ids[flag], flag, value, enabled)
                            for flag, (value, enabled) in overrides.items()
                        ],
                    }
                    for identifier, overrides in self._identity_overrides.items()
                ],
                "project": {
                    "segments": [
                        _segment(number, segment, ids)
                        for number, segment in enumerate(self._segments, start=1)
                    ]
                },
            }


def _feature_state(
    feature_id: int,
    name: str,
    value: Any,
    enabled: bool,
    variants: Mapping[str, tuple[Any, float]] | None = None,
    experiment: tuple[int, str] | None = None,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "feature": {"id": feature_id, "name": name, "type": "STANDARD"},
        "enabled": enabled,
        "feature_state_value": value,
        "featurestate_uuid": str(uuid.UUID(int=feature_id)),
        "multivariate_feature_state_values": [
            {
                "id": feature_id * 1000 + number,
                "mv_fs_value_uuid": str(uuid.UUID(int=feature_id * 1000 + number)),
                "multivariate_feature_option": {"value": option_value, "key": key},
                "percentage_allocation": percentage,
            }
            for number, (key, (option_value, percentage)) in enumerate((variants or {}).items(), 1)
        ],
    }
    if experiment:
        state["metadata"] = {
            "experiment": {"id": experiment[0], "name": experiment[1], "in_experiment": True}
        }
    return state


def _segment(number: int, segment: dict[str, Any], ids: Mapping[str, int]) -> dict[str, Any]:
    overrides = []
    for flag, (value, enabled) in segment["overrides"].items():
        state = _feature_state(ids[flag], flag, value, enabled)
        state["feature_segment"] = {"priority": number}
        overrides.append(state)
    leaf = {"type": "ALL", "conditions": [segment["condition"]], "rules": []}
    return {
        "id": number,
        "name": segment["name"],
        "rules": [{"type": "ALL", "conditions": [], "rules": [leaf]}],
        "feature_states": overrides,
    }


def __getattr__(name: str) -> Any:
    if name != "EchoChatModel":
        raise AttributeError(name)
    try:
        from langchain_flagsmith._echo import EchoChatModel
    except ImportError as exc:
        raise MissingExtraError("langchain", "EchoChatModel") from exc
    return EchoChatModel
