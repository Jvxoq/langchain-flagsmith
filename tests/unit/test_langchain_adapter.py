import json
import subprocess
import sys

import pytest
from conftest import warnings_with
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from scripted import ScriptedModel

from langchain_flagsmith import Catalog, Fixed
from langchain_flagsmith.params import OpenAIParams
from langchain_flagsmith.runconfig import SAFE_MESSAGE
from langchain_flagsmith.testing import EchoChatModel


class ModelError(Exception):
    def __init__(self, status_code):
        super().__init__(f"http {status_code}")
        self.status_code = status_code


class CaptureMetadata(BaseCallbackHandler):
    def __init__(self):
        self.seen = []

    def on_chat_model_start(self, serialized, messages, *, metadata=None, **kwargs):
        self.seen.append(metadata)


@tool
def get_time() -> str:
    """The time."""
    return "noon"


@tool
def search_docs(query: str) -> str:
    """Search."""
    return query


ASK = [SystemMessage("Be brief."), HumanMessage("hi")]


async def test_model_call_carries_the_run_config_as_trace_metadata(
    fake, echo_catalog, make_flags, run
):
    fake.set("llm_model", "fast", variants={"smart": ("smart", 100)}, experiment=(7, "model test"))
    fake.set("system_prompt", "You are terse.")
    fake.set("tool_get_time", "off")
    client = make_flags(catalog=echo_catalog)
    assert client.wait_ready(2)
    capture = CaptureMetadata()
    model = client.model(client.run_config("u1"), default=EchoChatModel())
    await run(model, ASK, {"callbacks": [capture]})
    (metadata,) = capture.seen
    assert metadata["flagsmith.model"] == "smart"
    assert len(metadata["flagsmith.prompt_hash"]) == 12
    assert metadata["flagsmith.tools_off"] == ["get_time"]
    assert metadata["flagsmith.fallbacks"] == ["llm_params"]
    assert metadata["flagsmith.variants"] == {"llm_model": "smart"}
    assert metadata["flagsmith.experiments"] == {"llm_model": 7}


async def test_trace_metadata_holds_no_key_and_no_url(echo_flags, run):
    capture = CaptureMetadata()
    await run(
        echo_flags.model(echo_flags.run_config(), EchoChatModel()), ASK, {"callbacks": [capture]}
    )
    text = json.dumps(capture.seen)
    assert "ser." not in text
    assert "http" not in text
    assert "fake.test" not in text


async def test_flag_picks_the_model_from_the_catalog(fake, echo_catalog, make_flags, run):
    fake.set("llm_model", "smart")
    client = make_flags(catalog=echo_catalog)
    assert client.wait_ready(2)
    reply = await run(client.model(client.run_config(), EchoChatModel(model_name="mine")), ASK)
    assert "model=smart" in reply.content


async def test_state_holding_the_run_config_is_enough(echo_flags, run):
    state = {"messages": [], "agent_flags": echo_flags.seal(echo_flags.run_config().to_dict())}
    reply = await run(echo_flags.model(state, EchoChatModel(model_name="mine")), ASK)
    assert "model=fast" in reply.content


async def test_default_model_is_used_without_a_catalog(make_flags, run):
    flags = make_flags(catalog=None)
    assert flags.wait_ready(2)
    reply = await run(flags.model(flags.run_config(), EchoChatModel(model_name="mine")), ASK)
    assert "model=mine" in reply.content


async def test_no_model_anywhere_raises_a_config_error(make_flags, run):
    from langchain_flagsmith.errors import ConfigError

    flags = make_flags(catalog=None)
    assert flags.wait_ready(2)

    with pytest.raises(ConfigError) as caught:
        await run(flags.model(flags.run_config()), ASK)
    assert str(caught.value).splitlines()[-1].startswith("fix:")


async def test_bind_tools_passes_through_to_the_flagged_model(echo_flags, run):
    model = echo_flags.model(echo_flags.run_config()).bind_tools([get_time])
    reply = await run(model, ASK)
    assert "tools=get_time" in reply.content


def test_allowed_tools_drops_a_tool_that_is_off(fake, make_flags):
    fake.set("tool_get_time", "off")
    client = make_flags()
    assert client.wait_ready(2)
    tools = [get_time, search_docs, {"name": "get_time"}, {"function": {"name": "unflagged"}}]
    kept = client.allowed_tools(client.run_config(), tools)
    assert kept == [search_docs, {"function": {"name": "unflagged"}}]


def test_tool_blocked_follows_the_run_config(fake, make_flags):
    fake.set("tool_get_time", "off")
    client = make_flags()
    assert client.wait_ready(2)
    config = client.run_config()
    assert client.tool_blocked(config, "get_time")
    assert not client.tool_blocked(config, "search_docs")


def test_prompt_comes_from_the_run_config_or_the_default(fake, make_flags):
    fake.set("system_prompt", "Flag prompt")
    client = make_flags()
    assert client.wait_ready(2)
    assert client.prompt(client.run_config(), "x") == "Flag prompt"
    fake.set("system_prompt", "")
    client._refresh()
    assert client.prompt(client.run_config(), "x") == "x"


async def test_params_reach_the_flagged_model_and_not_the_fallback(fake, make_flags, run):
    flagged, fallback = ScriptedModel(), ScriptedModel(script=[])
    catalog = Catalog(
        "fast",
        [Fixed("fast", lambda: fallback), Fixed("smart", lambda: flagged, params=OpenAIParams())],
    )
    fake.set("llm_model", "smart")
    fake.set("llm_params", json.dumps({"max_tokens": 1024}))
    client = make_flags(catalog=catalog)
    assert client.wait_ready(2)
    flagged.fail_with = ModelError(404)
    await run(client.model(client.run_config(), None), ASK)
    assert flagged.kwargs_seen[0]["max_tokens"] == 1024
    assert "max_tokens" not in fallback.kwargs_seen[0]


async def test_404_from_the_flagged_model_retries_once_on_the_default(fake, make_flags, run, logs):
    flagged = ScriptedModel(fail_with=ModelError(404))
    catalog = Catalog(
        "fast",
        [Fixed("fast", lambda: EchoChatModel(model_name="fast")), Fixed("smart", lambda: flagged)],
    )
    fake.set("llm_model", "smart")
    client = make_flags(catalog=catalog)
    assert client.wait_ready(2)
    capture = CaptureMetadata()
    reply = await run(client.model(client.run_config(), None), ASK, {"callbacks": [capture]})
    assert "model=fast" in reply.content
    assert len(flagged.calls) == 1
    assert capture.seen[-1]["flagsmith.model"] == "fast"
    assert len(warnings_with(logs, "LFS020")) == 1


@pytest.mark.parametrize("status", [400, 429])
async def test_other_errors_reach_the_app_unchanged(fake, make_flags, run, status):
    flagged = ScriptedModel(fail_with=ModelError(status))
    catalog = Catalog(
        "fast", [Fixed("fast", lambda: EchoChatModel()), Fixed("smart", lambda: flagged)]
    )
    fake.set("llm_model", "smart")
    client = make_flags(catalog=catalog)
    assert client.wait_ready(2)
    with pytest.raises(ModelError):
        await run(client.model(client.run_config(), None), ASK)
    assert len(flagged.calls) == 1


def test_missing_extra_raises_lfs001_with_the_install_command():
    code = (
        "import sys\n"
        "for name in ('langchain_core', 'langchain', 'langgraph'):\n"
        "    sys.modules[name] = None\n"
        "from langchain_flagsmith.testing import FakeFlagsmith\n"
        "flags = FakeFlagsmith().agent_flags()\n"
        "calls = (lambda: flags.model({}), flags.middleware, lambda: flags.route_if_disabled({}))\n"
        "for call in calls:\n"
        "    try:\n"
        "        call()\n"
        "    except ImportError as exc:\n"
        "        print(exc.code, exc.fix)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        'LFS001 pip install "langchain-flagsmith[langchain]"',
        'LFS001 pip install "langchain-flagsmith[agent]"',
        'LFS001 pip install "langchain-flagsmith[langgraph]"',
    ]


async def test_model_with_the_kill_switch_off_answers_safely_and_calls_no_model(
    fake, make_flags, run
):
    fake.set("agent_enabled", None, enabled=False)
    fast = ScriptedModel()
    flags = make_flags(catalog=Catalog("fast", [Fixed("fast", lambda: fast)]))
    assert flags.wait_ready(2)

    reply = await run(flags.model(flags.run_config(), fast), ASK)

    assert reply.content == SAFE_MESSAGE
    assert fast.calls == []
