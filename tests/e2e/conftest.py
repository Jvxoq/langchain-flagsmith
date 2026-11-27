"""e2e fixtures. They need the starter stack running (./start.sh): Flagsmith :8000, agents
:8080 and :8081. `uv run pytest tests/unit` never collects this folder (testpaths)."""

from __future__ import annotations

import time

import helpers
import pytest
import requests
from helpers import ask, flipmod, is_seeded, restore_seeded


def pytest_configure(config):
    config.addinivalue_line("markers", "e2e: needs the running starter stack")


def pytest_collection_modifyitems(items):
    for item in items:
        item.add_marker(pytest.mark.e2e)


def settle(ports=tuple(helpers.PORTS), timeout: float = 20.0) -> None:
    """Wait until every agent shows the seeded state again."""
    end = time.monotonic() + timeout
    for port in ports:
        while not is_seeded(resp := ask(port)):
            if time.monotonic() > end:
                raise AssertionError(f"port {port} never returned to the seeded state: {resp}")
            time.sleep(0.2)


@pytest.fixture(scope="session")
def client():
    try:
        return flipmod.connect()
    except (FileNotFoundError, requests.RequestException) as exc:  # pragma: no cover
        pytest.exit(f"starter stack is not running ({exc}). Run ./start.sh first.", 2)


@pytest.fixture(autouse=True)
def seeded(client):
    """Every test starts and ends on the seeded flag state."""
    restore_seeded(client)
    settle()
    yield
    restore_seeded(client)
    settle()


@pytest.fixture
def variants(client):
    """Add a variant to a flag for one test. The option is deleted afterwards."""
    made: list[tuple[str, int]] = []

    def add(flag: str, key: str, value: str) -> None:
        made.append((flag, helpers.ensure_variant(client, flag, key, value)))

    yield add
    for flag, oid in made:
        helpers.drop_variant(client, flag, oid)


@pytest.fixture(params=sorted(helpers.PORTS), ids=lambda p: helpers.PORTS[p])
def port(request):
    return request.param
