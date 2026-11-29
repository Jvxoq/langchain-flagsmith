"""Typed errors and the one warning helper. Every message ends with a `fix:` line."""

from __future__ import annotations

import logging
import os
import re
import threading
import traceback
from collections import OrderedDict
from importlib.metadata import PackageNotFoundError, version

LOGGER = logging.getLogger("langchain_flagsmith")

DEBUG_ENV = "LANGCHAIN_FLAGSMITH_DEBUG"

CODES = {
    "LFS001": "An adapter is used without its extra",
    "LFS002": "Bad constructor argument",
    "LFS003": "No flags loaded after the wait_ready timeout",
    "LFS004": "Flagsmith answered 401 or 403",
    "LFS005": "api_url uses plain http for a remote host",
    "LFS010": "A tool or the kill switch has no flag",
    "LFS011": "A flag value failed its check",
    "LFS012": "A catalog builder raised",
    "LFS013": "A run has no identifier while experiments are on",
    "LFS014": "Two tools share one flag",
    "LFS015": "Run state flags failed their check",
    "LFS016": "llm_model is set but there is no catalog",
    "LFS020": "The guard fell back after a 404, 401 or 403",
    "LFS021": "No refresh for 3 intervals",
    "LFS030": "A webhook had a bad signature",
    "LFS031": "The restart file could not be written",
}

_KEY = re.compile(r"(?<![A-Za-z0-9])ser\.[A-Za-z0-9]{8,}")
_URL_CREDENTIAL = re.compile(r"(?P<scheme>https?://)(?P<user>[^:/@\s]+):(?P<password>[^@/\s]+)@")
_URL_TOKEN = re.compile(r"(?P<scheme>https?://)(?P<token>[^:/@\s]+)@")
_PROVIDER_KEY = re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}")
_BEARER = re.compile(
    r"(?i)(?P<head>authorization:\s*bearer\s+)\S+|\b(?P<word>bearer\s+)[A-Za-z0-9._~+/=-]{16,}"
)


def mask_keys(text: str) -> str:
    text = _KEY.sub("ser.****", text)
    text = _PROVIDER_KEY.sub("sk-****", text)
    text = _BEARER.sub(lambda m: f"{m['head'] or m['word']}****", text)
    text = _URL_CREDENTIAL.sub(lambda m: f"{m['scheme']}{m['user']}:****@", text)
    return _URL_TOKEN.sub(lambda m: f"{m['scheme']}****@", text)


def package_version() -> str:
    """The installed version, or "unknown" when the code runs from a copied folder."""
    try:
        return version("langchain-flagsmith")
    except PackageNotFoundError:
        return "unknown"


def cause_text(exc: BaseException) -> str:
    """One line for a cause. The full trace when LANGCHAIN_FLAGSMITH_DEBUG=1."""
    if os.environ.get(DEBUG_ENV) == "1":
        return "\n".join(
            "    " + line for line in "".join(traceback.format_exception(exc)).splitlines()
        ).lstrip()
    return f"{type(exc).__name__}: {exc}".splitlines()[0]


def format_message(
    what: str,
    code: str,
    fix: str,
    *,
    cause: str | None = None,
    context: str | None = None,
    recovery: str | None = None,
) -> str:
    lines = [f"{what} ({code})"]
    for label, text in (("cause", cause), ("context", context), ("recovery", recovery)):
        if text:
            lines.append(f"  {label}: {text}")
    lines.append(f"fix: {fix}")
    return mask_keys("\n".join(lines))


class FlagsError(Exception):
    """Base error. Carries `.code` and `.fix`. The message never holds a key."""

    code = ""

    def __init__(
        self,
        what: str,
        *,
        fix: str,
        cause: str | None = None,
        context: str | None = None,
        recovery: str | None = None,
    ):
        super().__init__(
            format_message(what, self.code, fix, cause=cause, context=context, recovery=recovery)
        )
        self.fix = fix


class ConfigError(FlagsError):
    code = "LFS002"


class MissingExtraError(FlagsError, ImportError):
    code = "LFS001"

    def __init__(self, extra: str, feature: str):
        super().__init__(
            f"{feature} needs the {extra} extra",
            fix=f'pip install "langchain-flagsmith[{extra}]"',
        )


class FlagsNotReady(FlagsError):
    code = "LFS003"


class WarnOnce:
    """Logs each (flag, reason) pair once to the `langchain_flagsmith` logger."""

    MAX_SEEN = 1024

    def __init__(self) -> None:
        self._seen: OrderedDict[tuple[str, str], None] = OrderedDict()
        self._lock = threading.Lock()

    def __call__(
        self,
        flag: str,
        reason: str,
        *,
        code: str,
        what: str,
        fix: str,
        cause: str | None = None,
        context: str | None = None,
        recovery: str | None = None,
    ) -> bool:
        with self._lock:
            if (flag, reason) in self._seen:
                return False
            self._seen[(flag, reason)] = None
            if len(self._seen) > self.MAX_SEEN:
                self._seen.popitem(last=False)
        message = format_message(what, code, fix, cause=cause, context=context, recovery=recovery)
        LOGGER.warning(message, extra={"code": code, "fix": mask_keys(fix)})
        return True
