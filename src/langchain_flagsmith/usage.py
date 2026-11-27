"""Flag usage counts (B16). One count per flag per run, sent from a background thread."""

from __future__ import annotations

import logging
import threading
from collections import Counter
from collections.abc import Callable, Iterable

INTERVAL_S = 10.0

LOGGER = logging.getLogger("langchain_flagsmith")


class UsageCounter:
    """Buffers counts in memory. `record` never touches the network."""

    def __init__(self, send: Callable[[dict[str, int]], None], interval: float = INTERVAL_S):
        self._send = send
        self._interval = interval
        self._counts: Counter[str] = Counter()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def record(self, names: Iterable[str]) -> None:
        with self._lock:
            self._counts.update(names)

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run, name="langchain-flagsmith-usage", daemon=True
            )
            self._thread.start()

    def flush(self) -> None:
        with self._lock:
            counts, self._counts = self._counts, Counter()
        if not counts:
            return
        try:
            self._send(dict(counts))
        except Exception as exc:
            LOGGER.debug("usage counts not sent: %s", exc)
            with self._lock:
                self._counts.update(counts)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2)
        self.flush()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self.flush()
