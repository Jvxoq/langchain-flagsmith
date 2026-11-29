import logging
import sys
import time
from collections.abc import Callable

import pytest

from langchain_flagsmith import Catalog, Fixed
from langchain_flagsmith.testing import FakeFlagsmith


def wait_for(condition: Callable[[], bool], timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return condition()


@pytest.fixture
def logs(caplog):
    caplog.set_level(logging.DEBUG, logger="langchain_flagsmith")
    return caplog


def warnings_with(logs, code: str):
    return [r for r in logs.records if getattr(r, "code", None) == code]


@pytest.fixture
def fake() -> FakeFlagsmith:
    return FakeFlagsmith(
        {
            "agent_enabled": None,
            "llm_model": "fast",
            "llm_params": "",
            "system_prompt": "You are helpful.",
            "tool_get_time": "on",
            "tool_search_docs": "on",
        }
    )


@pytest.fixture
def catalog() -> Catalog:
    return Catalog(
        default="fast",
        entries=[Fixed("fast", lambda: "fast-model"), Fixed("smart", lambda: "smart-model")],
    )


@pytest.fixture
def make_flags(fake, catalog):
    created = []

    def make(**kwargs):
        kwargs.setdefault("catalog", catalog)
        flags = fake.agent_flags(**kwargs)
        created.append(flags)
        return flags

    yield make
    for flags in created:
        flags.close()


@pytest.fixture
def flags(make_flags):
    """A client with its first network fetch already done."""
    client = make_flags()
    assert client.wait_ready(2)
    return client


def skip_py310_async(request) -> None:
    """LangGraph cannot read the run config inside async code on Python 3.10 (no task context)."""
    if sys.version_info < (3, 11) and request.node.callspec.params.get("run") == "ainvoke":
        pytest.skip("LangGraph get_config() does not work in async code on Python 3.10")


@pytest.fixture(params=["invoke", "ainvoke"])
def run(request):
    """Calls a runnable by `invoke` or by `ainvoke`, so each test proves both."""

    async def call(runnable, *args, **kwargs):
        if request.param == "invoke":
            return runnable.invoke(*args, **kwargs)
        return await runnable.ainvoke(*args, **kwargs)

    return call


@pytest.fixture
def echo_catalog() -> Catalog:
    from langchain_flagsmith.testing import EchoChatModel

    return Catalog(
        default="fast",
        entries=[
            Fixed("fast", lambda: EchoChatModel(model_name="fast")),
            Fixed("smart", lambda: EchoChatModel(model_name="smart")),
        ],
    )


@pytest.fixture
def echo_flags(make_flags, echo_catalog):
    """A ready client whose catalog builds echo models."""
    client = make_flags(catalog=echo_catalog)
    assert client.wait_ready(2)
    return client
