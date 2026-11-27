"""The restart file: the last good Environment Document, kept on disk (B7)."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def default_path(environment_key: str) -> Path:
    cache_home = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    digest = hashlib.sha256(environment_key.encode()).hexdigest()[:12]
    return Path(cache_home) / "langchain-flagsmith" / f"{digest}.json"


def write(path: Path, document: dict[str, Any]) -> None:
    """Write to a temp file, then rename, so a reader never sees half a file. Mode 600."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(document, handle)
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def read(path: Path) -> dict[str, Any] | None:
    """The saved document, or None if it is missing, unreadable or owned by another user."""
    try:
        if path.stat().st_uid != os.getuid():
            return None
        document = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None
