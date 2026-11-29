"""The restart file: the last good Environment Document, kept on disk (B7)."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import tempfile
from pathlib import Path
from typing import Any

MAX_BYTES = 8 * 1024 * 1024
VERSION = 1


def default_path(environment_key: str) -> Path:
    cache_home = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    digest = hashlib.sha256(environment_key.encode()).hexdigest()[:12]
    return Path(cache_home) / "langchain-flagsmith" / f"{digest}.json"


def _checksum(document: dict[str, Any], secret: str | None) -> str:
    payload = json.dumps(document, sort_keys=True).encode()
    if secret is not None:
        return hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()
    return hashlib.sha256(payload).hexdigest()


def write(path: Path, document: dict[str, Any], secret: str | None = None) -> None:
    """Write to a temp file, then rename, so a reader never sees half a file. Mode 600."""
    envelope = {"version": VERSION, "checksum": _checksum(document, secret), "document": document}
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(envelope, handle)
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def read(path: Path, secret: str | None = None) -> dict[str, Any] | None:
    """The saved document, or None if it is missing, unreadable, too big, wrong-owner or
    fails its integrity check."""
    getuid = getattr(os, "getuid", None)  # missing on Windows
    try:
        stat = path.stat()
        if stat.st_size > MAX_BYTES:
            return None
        if getuid is not None and stat.st_uid != getuid():
            return None
        envelope = json.loads(path.read_text())
        if not isinstance(envelope, dict) or envelope.get("version") != VERSION:
            return None
        document = envelope.get("document")
        checksum = envelope.get("checksum")
        if not isinstance(document, dict) or not isinstance(checksum, str):
            return None
        if not hmac.compare_digest(checksum, _checksum(document, secret)):
            return None
    except (OSError, ValueError, RecursionError, MemoryError):
        # A deeply nested or huge file must not crash startup.
        return None
    return document
