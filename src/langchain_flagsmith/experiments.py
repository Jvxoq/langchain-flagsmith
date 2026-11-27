"""Experiments (B13, B14): exposures and run metrics, sent through the Flagsmith SDK events API."""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from typing import Any, Protocol

from langchain_flagsmith.runconfig import RunConfig

logger = logging.getLogger("langchain_flagsmith")

DEDUPE_MAX = 10_000
EVENT_TOKENS = "llm_tokens"
EVENT_LATENCY = "llm_latency_ms"
EVENT_ERROR = "llm_error"
EVENT_FEEDBACK = "llm_feedback"


class _EventClient(Protocol):
    def track_exposure_event(self, *args: Any, **kwargs: Any) -> None: ...
    def track_event(self, *args: Any, **kwargs: Any) -> None: ...
    def flush_events(self) -> None: ...
    def close(self) -> None: ...


def events_url(api_url: str) -> str:
    """The SDK wants `<base>/api/` and adds `v1/events` itself."""
    base = api_url.rstrip("/")
    if base.endswith("/api/v1"):
        base = base[: -len("/v1")]
    elif not base.endswith("/api"):
        base += "/api"
    return base + "/"


def build_client(environment_key: str, api_url: str, **kwargs: Any) -> _EventClient:
    """A Flagsmith SDK client used only to send events. It never reads flags."""
    from flagsmith import EventProcessorConfig, Flagsmith

    return Flagsmith(
        environment_key=environment_key,
        api_url=api_url,
        enable_events=True,
        event_processor_config=EventProcessorConfig(events_api_url=events_url(api_url)),
        **kwargs,
    )


class Experiments:
    """Sends exposures and metrics. Never raises: a failed send is a debug log."""

    def __init__(self, client: _EventClient, *, auto_metrics: bool = True):
        self._client = client
        self._auto_metrics = auto_metrics
        self._lock = threading.Lock()
        self._sent: OrderedDict[tuple[str, str, str], None] = OrderedDict()
        self._runs: OrderedDict[str, None] = OrderedDict()  # runs that sent an exposure

    def enrolled_flags(self, config: RunConfig) -> dict[str, dict[str, Any]]:
        """Flags in this run that sit in a running experiment, with a real variant."""
        if not config.enabled:
            return {}
        return {
            flag: info
            for flag, info in config.variants.items()
            if flag not in config.fallbacks and info.get("experiment_id") is not None
        }

    def after_model_call(
        self,
        run_id: str,
        identifier: str | None,
        traits: dict[str, Any] | None,
        config: RunConfig,
        *,
        guard_fell_back: bool = False,
        tokens: int | None = None,
        latency_ms: float | None = None,
        error: bool = False,
    ) -> bool:
        """Call after every model call. Returns True if this run has sent an exposure.

        The first call that returns with no guard fallback sends the exposures.
        Later calls, and that first call, send metrics only if the run sent an exposure.
        """
        if not identifier:
            return False
        with self._lock:
            exposed = run_id in self._runs
        if not exposed:
            if guard_fell_back or error:
                return False
            enrolled = self.enrolled_flags(config)
            if not enrolled:
                return False
            self._expose(run_id, identifier, traits, enrolled)
        if self._auto_metrics:
            self._metrics(identifier, traits, tokens, latency_ms, error)
        return True

    def track_feedback(self, identifier: str, score: float) -> None:
        self._send(EVENT_FEEDBACK, identifier, score, None)

    def flush(self) -> None:
        try:
            self._client.flush_events()
        except Exception as exc:
            logger.debug("flush_events failed: %r", exc)

    def close(self) -> None:
        try:
            self._client.close()
        except Exception as exc:
            logger.debug("events close failed: %r", exc)

    def _expose(
        self,
        run_id: str,
        identifier: str,
        traits: dict[str, Any] | None,
        enrolled: dict[str, dict[str, Any]],
    ) -> None:
        with self._lock:
            self._runs[run_id] = None
            _cap(self._runs)
            fresh = []
            for flag, info in enrolled.items():
                key = (identifier, flag, str(info["variant"]))
                if key in self._sent:
                    self._sent.move_to_end(key)
                    continue
                self._sent[key] = None
                _cap(self._sent)
                fresh.append((flag, info))
        for flag, info in fresh:
            try:
                self._client.track_exposure_event(
                    flag,
                    identifier,
                    info["variant"],
                    traits,
                    {"experiment_id": info["experiment_id"]},
                )
            except Exception as exc:
                logger.debug("exposure for %s failed: %r", flag, exc)

    def _metrics(
        self,
        identifier: str,
        traits: dict[str, Any] | None,
        tokens: int | None,
        latency_ms: float | None,
        error: bool,
    ) -> None:
        if error:
            self._send(EVENT_ERROR, identifier, 1, traits)
            return
        if tokens is not None:
            self._send(EVENT_TOKENS, identifier, tokens, traits)
        if latency_ms is not None:
            self._send(EVENT_LATENCY, identifier, round(latency_ms, 1), traits)

    def _send(
        self, event: str, identifier: str, value: float, traits: dict[str, Any] | None
    ) -> None:
        try:
            self._client.track_event(event, identifier, value, traits)
        except Exception as exc:
            logger.debug("event %s failed: %r", event, exc)


def _cap(items: OrderedDict) -> None:
    while len(items) > DEDUPE_MAX:
        items.popitem(last=False)
