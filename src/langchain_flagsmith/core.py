"""AgentFlags: the client lifecycle. Flag reads are memory lookups. Network work runs in threads."""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import hmac
import ipaddress
import json
import os
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urljoin, urlparse

import requests
from flagsmith import Flagsmith
from flagsmith.flagsmith import DEFAULT_API_URL
from flagsmith.version import __version__ as SDK_VERSION

from langchain_flagsmith import guard, lkg, webhook
from langchain_flagsmith.catalog import BadRef, Catalog, Fixed, Open
from langchain_flagsmith.errors import (
    ConfigError,
    FlagsNotReady,
    WarnOnce,
    cause_text,
    package_version,
)
from langchain_flagsmith.experiments import Experiments, build_client
from langchain_flagsmith.runconfig import (
    FLAG_ENABLED,
    FLAG_MODEL,
    FLAG_PARAMS,
    FLAG_PROMPT,
    SEAL_KEY,
    TOOL_PREFIX,
    RunConfig,
    config_from_values,
    read_run_config,
    saved_values,
    tool_flag,
)
from langchain_flagsmith.surface import AdapterMethods
from langchain_flagsmith.usage import UsageCounter

__all__ = ["AgentFlags", "Catalog", "Fixed", "Open", "RunConfig"]

T = TypeVar("T")

STALE_AFTER_INTERVALS = 3
# Names no public DNS answers for: plain http to them never leaves the local network.
_LOCAL_SUFFIXES = (".localhost", ".local", ".test", ".internal")
_VALUE_FLAGS = frozenset({FLAG_ENABLED, FLAG_MODEL, FLAG_PARAMS, FLAG_PROMPT})
# The logged-in user from the server comes first: a caller can set `context` and
# `configurable` in the run request, so they must never override an authenticated identity.
_IDENTITY_PATHS = (
    ("server_info", "user", "identity"),
    ("context", "user_id"),
    ("configurable", "user_id"),
    ("config", "configurable", "user_id"),
)


def _now() -> float:
    return time.monotonic()


class HttpTransport:
    """The only code that talks to Flagsmith. Tests swap it for `FakeFlagsmith`."""

    def __init__(self, api_url: str, environment_key: str, timeout: float):
        self._api_url = api_url if api_url.endswith("/") else api_url + "/"
        self._headers = {"X-Environment-Key": environment_key}
        self._timeout = timeout

    def fetch_document(self) -> dict[str, Any]:
        response = requests.get(
            urljoin(self._api_url, "environment-document/"),
            headers=self._headers,
            timeout=self._timeout,
        )
        response.raise_for_status()
        return response.json()

    def send_usage(self, counts: dict[str, int]) -> None:
        response = requests.post(
            urljoin(self._api_url, "analytics/flags/"),
            json=counts,
            headers=self._headers,
            timeout=self._timeout,
        )
        response.raise_for_status()


class _Document:
    def __init__(self, document: dict[str, Any]):
        self._document = document

    def get_environment(self) -> Any:
        return self._document


@dataclass(frozen=True)
class _Snapshot:
    """One Environment Document and the SDK evaluator built from it. Swapped on each refresh."""

    evaluator: Flagsmith
    flag_names: frozenset[str]
    source: str

    @classmethod
    def build(cls, document: dict[str, Any], source: str) -> _Snapshot:
        names = frozenset(state["feature"]["name"] for state in document["feature_states"])
        evaluator = Flagsmith(offline_mode=True, offline_handler=_Document(document))
        return cls(evaluator, names, source)

    @property
    def read_names(self) -> list[str]:
        return [n for n in self.flag_names if n in _VALUE_FLAGS or n.startswith(TOOL_PREFIX)]


def _dig(obj: Any, path: tuple[str, ...]) -> Any:
    for key in path:
        obj = obj.get(key) if isinstance(obj, Mapping) else getattr(obj, key, None)
        if obj is None:
            return None
    return obj


class AgentFlags(AdapterMethods):
    def __init__(
        self,
        environment_key: str,
        *,
        api_url: str = DEFAULT_API_URL,
        catalog: Catalog | None = None,
        identify: Callable[[Any], tuple[str | None, dict[str, Any]]] | None = None,
        experiments: bool = False,
        auto_metrics: bool = True,
        refresh_interval: float = 60,
        webhook_secret: str | None = None,
        lkg_path: str | os.PathLike[str] | None = "auto",
        usage_counts: bool = True,
        request_timeout: float = 3,
    ):
        _validate(
            environment_key,
            api_url,
            catalog,
            identify,
            refresh_interval,
            request_timeout,
            webhook_secret,
        )
        self.catalog = catalog
        self.experiments = experiments
        self.auto_metrics = auto_metrics
        self.refresh_interval = refresh_interval
        self._api_url = api_url
        self._identify = identify
        self._webhook_secret = webhook_secret
        self._usage_counts = usage_counts
        self._lkg_path = (
            lkg.default_path(environment_key)
            if lkg_path == "auto"
            else None
            if lkg_path is None
            else Path(lkg_path)
        )
        self._transport = HttpTransport(api_url, environment_key, request_timeout)
        # Keys for the state seal and the restart file checksum. Derived, so the server key
        # itself is never used as a signing key in two places.
        self._seal_key = _derive_key(environment_key, "run-state")
        self._lkg_secret = _derive_key(environment_key, "restart-file").hex()
        self._warn = WarnOnce()
        self._warn_if_plain_http()
        self._experiments: Experiments | None = (
            Experiments(build_client(environment_key, api_url), auto_metrics=auto_metrics)
            if experiments
            else None
        )
        self._start_lock = threading.Lock()
        self._expected_tools: list[str] = []
        self._snapshot: _Snapshot | None = None
        self._last_refresh: float | None = None
        self._started_at: float | None = None
        self._last_error: str | None = None
        self._reset_runtime()

    def _reset_runtime(self) -> None:
        """Fresh threads and events. Runs at construction and again in a forked child."""
        self._pid = os.getpid()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._ready = threading.Event()
        if self._snapshot is not None and self._snapshot.source == "network":
            self._ready.set()
        self._usage = (
            UsageCounter(lambda counts: self._transport.send_usage(counts))
            if self._usage_counts
            else None
        )

    def run_config(
        self, identifier: str | None = None, traits: Mapping[str, Any] | None = None
    ) -> RunConfig:
        """Read every flag once into a RunConfig. A memory lookup: it never waits on the network.

        The RunConfig keeps `traits` only when experiments are on, since only their events
        use them. That keeps user details out of graph state, checkpoints and traces.
        """
        self._ensure_started()
        self._warn_if_stale()
        if self.experiments and not identifier:
            self._warn(
                "identifier",
                "missing",
                code="LFS013",
                what="a run has no identifier while experiments=True, so it gets no variant",
                fix="make identify return a stable user id, or an anonymous id from a cookie",
            )
        snapshot = self._snapshot
        if snapshot is None:
            default = self.catalog.default if self.catalog else None
            return RunConfig(default, {}, None, {}, True, {}, "fallback", [])
        flags = (
            snapshot.evaluator.get_identity_flags(identifier, dict(traits or {}))
            if identifier
            else snapshot.evaluator.get_environment_flags()
        )
        config = read_run_config(
            flags, snapshot.flag_names, self.catalog, self._warn, snapshot.source
        )
        kept_traits = dict(traits or {}) if self.experiments else {}
        env_enabled = (
            _enabled(snapshot.evaluator.get_environment_flags(), snapshot.flag_names)
            if identifier
            else config.enabled
        )
        config = replace(
            config,
            run_id=uuid.uuid4().hex,
            identifier=identifier,
            traits=kept_traits,
            env_enabled=env_enabled,
        )
        if self._usage:
            self._usage.record(snapshot.read_names)
        return config

    def stopped(self, config: RunConfig) -> bool:
        """True when the run must stop now: its kill switch was off at start, or the
        environment's `agent_enabled` went off since. A memory lookup.

        A segment-level kill switch applies from the next run, not mid-run."""
        if not config.enabled:
            return True
        snapshot = self._snapshot
        if snapshot is None or not config.env_enabled:
            return False
        return not _enabled(snapshot.evaluator.get_environment_flags(), snapshot.flag_names)

    def seal(self, values: dict[str, Any]) -> dict[str, Any]:
        """The plain values of a RunConfig plus a signature, for the run state."""
        return {**values, SEAL_KEY: self._signature(values)}

    def _trusted_config(self, state_or_cfg: Any) -> RunConfig | None:
        """The saved RunConfig, only if this package wrote it. A client edit is ignored."""
        saved = saved_values(state_or_cfg)
        if saved is None or isinstance(saved, RunConfig):
            return saved
        seal = saved.get(SEAL_KEY)
        if seal is None:
            self._warn(
                "agent_flags",
                "unsealed",
                code="LFS015",
                what="the agent_flags in the run state has no seal, so it was ignored "
                "(an older version or app code wrote it)",
                recovery="this call reads fresh flags with no user identity",
                fix="let flags.node or flags.middleware() write agent_flags",
            )
            return None
        if not (isinstance(seal, str) and hmac.compare_digest(seal, self._signature(saved))):
            self._warn(
                "agent_flags",
                "seal",
                code="LFS015",
                what="the agent_flags in the run state has no valid seal, so it was ignored",
                recovery="this call reads fresh flags with no user identity",
                fix="let flags.node or flags.middleware() write agent_flags; "
                "never take it from a client",
            )
            return None
        config = config_from_values(saved)
        if config is None:
            self._warn(
                "agent_flags",
                "shape",
                code="LFS015",
                what="the agent_flags in the run state has a valid seal, "
                "but the values do not fit this version's RunConfig",
                recovery="this call reads fresh flags with no user identity",
                fix="let flags.node or flags.middleware() write agent_flags",
            )
        return config

    def _signature(self, values: Mapping[str, Any]) -> str:
        body = {k: v for k, v in values.items() if k != SEAL_KEY}
        payload = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
        return hmac.new(self._seal_key, payload.encode(), hashlib.sha256).hexdigest()

    def identify_run(self, ctx: Any) -> tuple[str | None, dict[str, Any]]:
        """The run's identifier and traits (B3). Without `identify`, look in the usual places.

        The server's logged-in user wins. Traits come from the same place as the identifier.
        """
        if self._identify:
            return self._identify(ctx)
        for path in _IDENTITY_PATHS:
            # A blank identity (e.g. an anonymous server user) is no identity: keep looking.
            if (value := _dig(ctx, path)) is not None and str(value).strip():
                traits = _dig(ctx, (*path[:-1], "traits"))
                return str(value), dict(traits) if isinstance(traits, Mapping) else {}
        return None, {}

    def expect_tools(self, tool_names: Iterable[str]) -> None:
        """Say which tools the app has, so a tool with no flag is reported (LFS010)."""
        self._expected_tools = list(dict.fromkeys(tool_names))
        self._warn_shared_tool_flags()
        if self._snapshot is not None and self._snapshot.source == "network":
            self._warn_missing_flags()

    def wait_ready(self, timeout: float = 5.0, strict: bool = False) -> bool:
        """For scripts and tests. Blocks until the first fetch from the network lands."""
        self._ensure_started()
        if self._ready.wait(timeout):
            return True
        what = f"flags not loaded from {self._api_url} after {timeout}s"
        details = {
            "cause": self._last_error or "no answer yet",
            "context": (
                f"langchain-flagsmith {package_version()}, flagsmith {SDK_VERSION}, "
                f"refresh {self.refresh_interval}s"
            ),
            "recovery": "reads use fallback values; nothing was sent (side effects: none); "
            "safe to retry",
            "fix": f"check Flagsmith with curl -sf {self._health_url()}, then rerun",
        }
        if strict:
            raise FlagsNotReady(what, **details)
        self._warn("flags", "not ready", code="LFS003", what=what, **details)
        return False

    def status(self) -> dict[str, Any]:
        snapshot = self._snapshot
        age = None if self._last_refresh is None else _now() - self._last_refresh
        return {
            "ready": self._ready.is_set(),
            "source": snapshot.source if snapshot else "fallback",
            "last_refresh_age_s": age,
            "missing_flags": self._missing_flags(),
            "sdk_version": SDK_VERSION,
        }

    def handle_webhook(self, body: bytes, signature: str | None) -> bool:
        """Refresh in the background on a Flagsmith webhook call. A bad signature is refused."""
        if not self._webhook_secret:
            self._warn(
                "webhook",
                "no secret",
                code="LFS030",
                what="a webhook call was refused because no webhook_secret is set",
                fix="pass webhook_secret= (the secret on the Flagsmith webhook) to AgentFlags",
            )
            return False
        if not webhook.is_valid(body, signature, self._webhook_secret):
            self._warn(
                "webhook",
                "bad signature",
                code="LFS030",
                what="a webhook call had a bad signature and was refused",
                fix="set webhook_secret to the secret on the Flagsmith webhook",
            )
            return False
        self._ensure_started()
        self._wake.set()
        return True

    def guarded(self, config: RunConfig, call: Callable[[str | None], T]) -> T:
        """Run `call(model_ref)`. A 404, 401 or 403 retries once on the fallback (LFS020)."""
        return guard.call_with_fallback(call, config.model, **self._guard_args(config.model))

    async def aguarded(self, config: RunConfig, call: Callable[[str | None], Awaitable[T]]) -> T:
        return await guard.acall_with_fallback(call, config.model, **self._guard_args(config.model))

    def track_feedback(self, identifier: str, score: float) -> None:
        """Send `llm_feedback` (1 thumbs up, 0 down). No-op without experiments."""
        if self._experiments:
            self._experiments.track_feedback(identifier, score)

    def flush(self) -> None:
        """Send buffered usage counts and experiment events now."""
        if self._usage:
            self._usage.flush()
        if self._experiments:
            self._experiments.flush()

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2)
        if self._usage:
            self._usage.close()
        if self._experiments:
            self._experiments.close()
        atexit.unregister(self.close)

    def _ensure_started(self) -> None:
        if self._thread is not None and self._pid == os.getpid():
            return
        with self._start_lock:
            if self._pid != os.getpid():
                self._reset_runtime()
            if self._thread is not None:
                return
            self._load_lkg()
            self._started_at = _now()
            self._thread = threading.Thread(
                target=self._run, name="langchain-flagsmith-refresh", daemon=True
            )
            self._thread.start()
            if self._usage:
                self._usage.start()
            atexit.register(self.close)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._refresh()
            self._wake.wait(self.refresh_interval)
            self._wake.clear()

    def _refresh(self) -> None:
        try:
            document = self._transport.fetch_document()
            snapshot = _Snapshot.build(document, "network")
        except Exception as exc:
            self._on_refresh_failed(exc)
            return
        self._snapshot = snapshot
        self._last_refresh = _now()
        self._save_lkg(document)
        # Warn before ready: wait_ready() callers then see the whole first refresh.
        self._warn_missing_flags()
        self._ready.set()

    def _on_refresh_failed(self, exc: Exception) -> None:
        self._last_error = cause_text(exc)
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            self._warn(
                "flags",
                f"http {status}",
                code="LFS004",
                what=f"Flagsmith answered {status} for {self._api_url}",
                cause=self._last_error,
                fix="a human must set FLAGSMITH_SERVER_KEY to a valid server-side key",
            )
        self._warn_if_stale()

    def _warn_if_stale(self) -> None:
        since = self._last_refresh if self._last_refresh is not None else self._started_at
        limit = STALE_AFTER_INTERVALS * self.refresh_interval
        if since is None or _now() - since < limit:
            return
        self._warn(
            "flags",
            f"stale since {since}",
            code="LFS021",
            what=f"no flag refresh for {STALE_AFTER_INTERVALS} intervals ({limit:g}s)",
            cause=self._last_error,
            recovery="reads keep using the last flags this process has",
            fix="check Flagsmith is reachable from this process",
        )

    def _load_lkg(self) -> None:
        document = lkg.read(self._lkg_path, self._lkg_secret) if self._lkg_path else None
        if document is None or self._snapshot is not None:
            return
        with contextlib.suppress(Exception):
            self._snapshot = _Snapshot.build(document, "lkg")

    def _save_lkg(self, document: dict[str, Any]) -> None:
        if self._lkg_path is None:
            return
        try:
            lkg.write(self._lkg_path, document, self._lkg_secret)
        except OSError as exc:
            self._warn(
                "lkg",
                "write",
                code="LFS031",
                what=f"the restart file {self._lkg_path} could not be written",
                cause=cause_text(exc),
                recovery="flags still work; a restart while Flagsmith is down uses fallbacks",
                fix="make the lkg_path folder writable, or pass lkg_path=None",
            )

    def _missing_flags(self) -> list[str]:
        if self._snapshot is None:
            return []
        present = {
            tool_flag(name[len(TOOL_PREFIX) :]) if name.startswith(TOOL_PREFIX) else name
            for name in self._snapshot.flag_names
        }
        expected = [FLAG_ENABLED, *(tool_flag(name) for name in self._expected_tools)]
        return [name for name in expected if name not in present]

    def _warn_missing_flags(self) -> None:
        for name in self._missing_flags():
            self._warn(
                name,
                "missing",
                code="LFS010",
                what=f"{name} has no flag in Flagsmith. It cannot be turned off from the dashboard",
                fix=f"create flag {name} (on) in Flagsmith, or rerun starter/seed.py",
            )

    def _warn_shared_tool_flags(self) -> None:
        by_flag: dict[str, list[str]] = {}
        for name in self._expected_tools:
            by_flag.setdefault(tool_flag(name), []).append(name)
        for flag, names in by_flag.items():
            if len(names) > 1:
                self._warn(
                    flag,
                    "shared",
                    code="LFS014",
                    what=f"tools {', '.join(names)} all use flag {flag}, so one switch "
                    "turns them all off",
                    fix="rename the tools so each name gives its own flag",
                )

    def _warn_if_plain_http(self) -> None:
        url = urlparse(self._api_url)
        host = (url.hostname or "").lower()
        if url.scheme != "http" or _is_local_host(host):
            return
        self._warn(
            "api_url",
            "plain http",
            code="LFS005",
            what=f"api_url {self._api_url} uses plain http, so the server key is sent unencrypted",
            fix="use https:// for a Flagsmith server outside this machine or private network",
        )

    def _health_url(self) -> str:
        return urljoin(self._api_url, "/health")

    def _guard_args(self, ref: str | None) -> dict[str, Any]:
        none = {"fallback_ref": None, "on_fallback": lambda exc: None}
        if self.catalog is None or ref is None:
            return none
        try:
            entry = self.catalog.resolve(ref)[0]
            fallback = self.catalog.fallback_ref(ref)
        except BadRef:
            # A ref saved in graph state that this catalog no longer has (e.g. after a
            # deploy). The adapter builds the default model for it, so there is no retry.
            return none
        return {
            "fallback_ref": fallback,
            "on_fallback": lambda exc: self._warn_fallback(ref, entry.name, fallback, exc),
            "is_error": entry.is_model_error or guard.is_model_error,
        }

    def _warn_fallback(
        self, ref: str, entry_name: str, fallback: str | None, exc: BaseException
    ) -> None:
        self._warn(
            ref,
            "model error",
            code="LFS020",
            what=f'model "{ref}" failed with HTTP {getattr(exc, "status_code", "?")}',
            cause=cause_text(exc),
            recovery=f'retried once on "{fallback}"',
            fix=f'check the model name in catalog entry "{entry_name}"',
        )


def _derive_key(environment_key: str, purpose: str) -> bytes:
    return hmac.new(
        environment_key.encode(), f"langchain-flagsmith/{purpose}".encode(), "sha256"
    ).digest()


def _enabled(flags: Any, flag_names: frozenset[str]) -> bool:
    """The `agent_enabled` toggle. On when the flag does not exist."""
    return FLAG_ENABLED not in flag_names or flags.is_feature_enabled(FLAG_ENABLED)


def _is_local_host(host: str) -> bool:
    """Loopback, a private IP, a one-word name (e.g. a Docker service) or a reserved suffix."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host == "localhost" or "." not in host or host.endswith(_LOCAL_SUFFIXES)
    return address.is_loopback or address.is_private


def _validate(
    environment_key: Any,
    api_url: Any,
    catalog: Any,
    identify: Any,
    refresh_interval: Any,
    request_timeout: Any,
    webhook_secret: Any,
) -> None:
    def bad(what: str, fix: str) -> None:
        raise ConfigError(what, fix=fix)

    if not (isinstance(environment_key, str) and environment_key.startswith("ser.")):
        bad(
            'environment_key does not start with "ser."',
            "use the server-side key from Environment settings > Keys (starts with ser.)",
        )
    if not (isinstance(api_url, str) and api_url.startswith(("http://", "https://"))):
        bad(
            "api_url is not an http(s) address",
            'pass the Flagsmith API address, e.g. "http://localhost:8000/api/v1/"',
        )
    for name, value in (
        ("refresh_interval", refresh_interval),
        ("request_timeout", request_timeout),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            bad(f"{name} is not a positive number of seconds", f"set {name} to a number above 0")
    if catalog is not None and not isinstance(catalog, Catalog):
        bad("catalog is not a Catalog", "pass Catalog(default=..., entries=[...]) or leave it out")
    if identify is not None and not callable(identify):
        bad("identify is not a function", "pass fn(ctx) -> (identifier, traits)")
    if webhook_secret is not None and not (isinstance(webhook_secret, str) and webhook_secret):
        bad(
            "webhook_secret is not a non-empty string",
            "pass the secret shown on the Flagsmith webhook, or leave it out",
        )
