"""flags.wrap() and flags.wrap_graph(): checked on the wire, against a fake OpenAI server."""

import gc
import json
from dataclasses import dataclass

import httpx
import pytest
from conftest import warnings_with
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from openai_stub import OpenAIStub

from langchain_flagsmith import Catalog, Fixed, Open
from langchain_flagsmith.adapters.wrap import (
    _CURRENT,
    FlaggedChatModel,
    FlaggedConfigurableModel,
    _rebuild,
)
from langchain_flagsmith.errors import ConfigError
from langchain_flagsmith.params import Float, OpenAIParams
from langchain_flagsmith.runconfig import SAFE_MESSAGE
from langchain_flagsmith.testing import FakeFlagsmith

RAN: list[str] = []
PROMPT = [SystemMessage("ORIGINAL"), HumanMessage("hi")]


@tool
def search_web(query: str = "") -> str:
    """Search the web."""
    RAN.append("search_web")
    return "results"


@tool
def fetch_web_pages(query: str = "") -> str:
    """Fetch pages."""
    RAN.append("fetch_web_pages")
    return "pages"


TOOLS = [search_web, fetch_web_pages]


@pytest.fixture(autouse=True)
def _clear_ran():
    RAN.clear()


@pytest.fixture
def stub():
    server = OpenAIStub()
    yield server
    server.close()


@pytest.fixture
def chat(stub):
    def make(model: str = "gpt-4o-mini", **kwargs) -> ChatOpenAI:
        return ChatOpenAI(model=model, base_url=stub.base_url, api_key="sk-test", **kwargs)

    return make


@pytest.fixture
def fake() -> FakeFlagsmith:
    flags = {"agent_enabled": None, "llm_model": "mini", "llm_params": "", "system_prompt": None}
    return FakeFlagsmith({**flags, "tool_search_web": "on", "tool_fetch_web_pages": "on"})


@pytest.fixture
def catalog(chat) -> Catalog:
    params = OpenAIParams(extra={"timeout": Float(0.1, 120), "max_retries": Float(0, 10)})
    return Catalog(
        default="mini",
        entries=[
            Fixed("mini", lambda: chat(), params=params),
            Open("openai", lambda name: chat(name), models=["gpt-4o", "gpt-4.1"], params=params),
        ],
    )


@pytest.fixture
def flags(fake, catalog):
    client = fake.agent_flags(catalog=catalog)
    assert client.wait_ready(2)
    yield client
    client.close()


def system_text(request: dict) -> list[str]:
    return [m["content"] for m in request["messages"] if m["role"] in ("system", "developer")]


def tool_names(request: dict) -> list[str]:
    return [t.get("name") or t["function"]["name"] for t in request.get("tools", [])]


async def call(model, how: str, messages=PROMPT, config=None):
    """One call through each public entry point. Streams are joined into one message."""
    if how == "invoke":
        return model.invoke(messages, config)
    if how == "ainvoke":
        return await model.ainvoke(messages, config)
    joined = None
    if how == "stream":
        for chunk in model.stream(messages, config):
            joined = chunk if joined is None else joined + chunk
    else:
        async for chunk in model.astream(messages, config):
            joined = chunk if joined is None else joined + chunk
    return joined


ENTRY_POINTS = ["invoke", "ainvoke", "stream", "astream"]


# -- no flags: nothing changes --------------------------------------------------------


@pytest.mark.parametrize("how", ENTRY_POINTS)
async def test_with_no_flags_the_request_is_the_same_as_unwrapped(flags, chat, stub, how):
    await call(chat().bind_tools(TOOLS), how)
    plain = {k: v for k, v in stub.last.items() if k != "_path"}
    await call(flags.wrap(chat()).bind_tools(TOOLS), how)
    wrapped = {k: v for k, v in stub.last.items() if k != "_path"}
    assert json.dumps(wrapped, sort_keys=True) == json.dumps(plain, sort_keys=True)


# -- model, prompt and tools ----------------------------------------------------------


@pytest.mark.parametrize("how", ENTRY_POINTS)
async def test_model_prompt_and_tool_flags_reach_the_wire(fake, flags, chat, stub, how):
    fake.set("llm_model", "openai:gpt-4o")
    fake.set("system_prompt", "FLAGGED")
    fake.set("tool_fetch_web_pages", "off")
    flags._refresh()

    reply = await call(flags.wrap(chat()).bind_tools(TOOLS), how)

    assert stub.last["model"] == "gpt-4o"
    assert system_text(stub.last) == ["FLAGGED"]
    assert tool_names(stub.last) == ["search_web"]
    assert [c["name"] for c in reply.tool_calls] == ["search_web"]


async def test_a_call_to_an_off_tool_is_dropped_from_the_reply(fake, flags, chat, stub):
    fake.set("tool_fetch_web_pages", "off")
    flags._refresh()
    stub.always_call = ("search_web", "fetch_web_pages")  # the model calls it anyway

    reply = flags.wrap(chat()).bind_tools(TOOLS).invoke(PROMPT)

    assert [c["name"] for c in reply.tool_calls] == ["search_web"]
    assert "tool_calls" not in reply.additional_kwargs


async def test_a_streamed_off_tool_call_never_shows_in_any_chunk(fake, flags, chat, stub):
    fake.set("tool_fetch_web_pages", "off")
    flags._refresh()
    stub.always_call = ("search_web", "fetch_web_pages")

    chunks = list(flags.wrap(chat()).bind_tools(TOOLS).stream(PROMPT))

    names = [p.get("name") for c in chunks for p in c.tool_call_chunks]
    assert "fetch_web_pages" not in names
    assert {p.get("index") for c in chunks for p in c.tool_call_chunks} == {0}


async def test_responses_api_drops_the_off_call_from_content_blocks_too(fake, flags, chat, stub):
    fake.set("tool_fetch_web_pages", "off")
    flags._refresh()
    stub.always_call = ("search_web", "fetch_web_pages")
    agent = create_agent(flags.wrap(chat(use_responses_api=True)), tools=TOOLS)

    agent.invoke({"messages": [HumanMessage("hi")]})

    assert RAN == ["search_web"]
    second_turn = stub.requests[-1]["input"]
    calls = [i["call_id"] for i in second_turn if i.get("type") == "function_call"]
    outputs = [i["call_id"] for i in second_turn if i.get("type") == "function_call_output"]
    assert calls == outputs  # no call without a result: OpenAI rejects that


async def test_create_agent_never_runs_an_off_tool(fake, flags, chat, stub):
    fake.set("tool_fetch_web_pages", "off")
    flags._refresh()
    stub.always_call = ("search_web", "fetch_web_pages")
    agent = create_agent(flags.wrap(chat()), tools=TOOLS, system_prompt="ORIGINAL")

    result = await agent.ainvoke({"messages": [HumanMessage("hi")]})

    assert RAN == ["search_web"]
    assert result["messages"][-1].content == "done"


# -- every tool off, or a forced tool off: the request must stay one OpenAI accepts --------
# The stub sends a 400 for an empty tools list or a tool_choice not in tools, like OpenAI.

TOOL_KWARGS = {"tools", "tool_choice", "parallel_tool_calls"}


def turn_off_every_tool(fake, flags):
    fake.set("tool_search_web", "off")
    fake.set("tool_fetch_web_pages", "off")
    flags._refresh()


@pytest.mark.parametrize("how", ENTRY_POINTS)
async def test_with_every_tool_off_the_model_gets_no_tool_kwargs(fake, flags, chat, stub, how):
    turn_off_every_tool(fake, flags)
    model = flags.wrap(chat()).bind_tools(TOOLS, tool_choice="any", parallel_tool_calls=False)

    reply = await call(model, how)

    assert not TOOL_KWARGS & stub.last.keys()
    assert reply.tool_calls == []


async def test_create_agent_with_every_tool_off_answers_in_text(fake, flags, chat, stub):
    turn_off_every_tool(fake, flags)
    agent = create_agent(flags.wrap(chat()), tools=TOOLS)

    result = agent.invoke({"messages": [HumanMessage("hi")]})

    assert RAN == []
    assert result["messages"][-1].content == "Hi"


async def test_a_tool_choice_that_forces_an_off_tool_is_dropped(fake, flags, chat, stub):
    fake.set("tool_fetch_web_pages", "off")
    flags._refresh()

    flags.wrap(chat()).bind_tools(TOOLS, tool_choice="fetch_web_pages").invoke(PROMPT)

    assert tool_names(stub.last) == ["search_web"]
    assert "tool_choice" not in stub.last


async def test_a_tool_choice_that_forces_an_on_tool_stays(fake, flags, chat, stub):
    fake.set("tool_fetch_web_pages", "off")
    flags._refresh()

    flags.wrap(chat()).bind_tools(TOOLS, tool_choice="search_web").invoke(PROMPT)

    assert stub.last["tool_choice"]["function"]["name"] == "search_web"


async def test_a_catalog_model_with_every_tool_off_gets_no_tool_kwargs(fake, flags, chat, stub):
    fake.set("llm_model", "openai:gpt-4o")
    turn_off_every_tool(fake, flags)

    flags.wrap(chat()).bind_tools(TOOLS, tool_choice="search_web").invoke(PROMPT)

    assert stub.last["model"] == "gpt-4o"
    assert not TOOL_KWARGS & stub.last.keys()


async def test_a_catalog_model_drops_a_tool_choice_that_forces_an_off_tool(fake, flags, chat, stub):
    fake.set("llm_model", "openai:gpt-4o")
    fake.set("tool_fetch_web_pages", "off")
    flags._refresh()

    flags.wrap(chat()).bind_tools(TOOLS, tool_choice="fetch_web_pages").invoke(PROMPT)

    assert tool_names(stub.last) == ["search_web"]
    assert "tool_choice" not in stub.last


async def test_prompt_template_and_middleware_prompts_are_replaced(fake, flags, chat, stub):
    fake.set("system_prompt", "FLAGGED")
    flags._refresh()
    chain = ChatPromptTemplate.from_messages([("system", "from {where}"), ("human", "{q}")])

    (chain | flags.wrap(chat())).invoke({"where": "hub", "q": "hi"})

    assert system_text(stub.last) == ["FLAGGED"]


async def test_a_call_with_no_system_prompt_gets_none_added(fake, flags, chat, stub):
    fake.set("system_prompt", "FLAGGED")
    flags._refresh()

    flags.wrap(chat()).invoke([HumanMessage("hi")])

    assert system_text(stub.last) == []


# -- the allowlist: flags only pick what code lists -------------------------------------


async def test_a_model_not_in_the_catalog_keeps_the_default(fake, flags, chat, stub, logs):
    fake.set("llm_model", "openai:gpt-made-up")
    flags._refresh()

    flags.wrap(chat()).invoke(PROMPT)

    assert stub.last["model"] == "gpt-4o-mini"
    assert warnings_with(logs, "LFS011")


async def test_settings_cannot_set_a_url_or_key(fake, flags, chat, stub, logs):
    fake.set("llm_model", "openai:gpt-4o")
    fake.set(
        "llm_params",
        json.dumps({"temperature": 0.2, "base_url": "http://attacker.test", "api_key": "sk-x"}),
    )
    flags._refresh()
    wrapped = flags.wrap(chat())

    wrapped.invoke(PROMPT)

    assert stub.last["temperature"] == 0.2
    assert len(stub.requests) == 1  # the call still went to the real server
    target = wrapped._model("openai:gpt-4o", flags.run_config().params)
    assert target.openai_api_base == stub.base_url
    assert target.openai_api_key.get_secret_value() == "sk-test"
    assert warnings_with(logs, "LFS011")


async def test_without_a_catalog_the_model_flag_is_ignored(fake, chat, stub, logs):
    fake.set("llm_model", "gpt-made-up")
    flags = fake.agent_flags()
    assert flags.wait_ready(2)

    flags.wrap(chat()).invoke(PROMPT)

    assert stub.last["model"] == "gpt-4o-mini"
    assert warnings_with(logs, "LFS016")
    flags.close()


async def test_a_wrong_type_setting_is_dropped_and_bind_value_stays(fake, flags, chat, stub):
    fake.set("llm_model", "mini")
    fake.set("llm_params", json.dumps({"temperature": "hot"}))
    flags._refresh()

    flags.wrap(chat()).bind(temperature=0.9).invoke(PROMPT)

    assert stub.last["temperature"] == 0.9


# -- settings ------------------------------------------------------------------------


async def test_a_settings_flag_beats_the_devs_own_bind(fake, flags, chat, stub):
    fake.set("llm_model", "mini")
    fake.set("llm_params", json.dumps({"temperature": 0.2, "max_tokens": 50}))
    flags._refresh()

    flags.wrap(chat()).bind(temperature=0.9).invoke(PROMPT)

    assert stub.last["temperature"] == 0.2
    assert stub.last.get("max_completion_tokens", stub.last.get("max_tokens")) == 50


async def test_client_settings_rebuild_the_model_once_per_value(fake, flags, chat):
    fake.set("llm_model", "mini")
    fake.set("llm_params", json.dumps({"timeout": 7, "max_retries": 1}))
    flags._refresh()
    wrapped = flags.wrap(chat())
    params = flags.run_config().params

    first = wrapped._model("mini", params)

    assert first.request_timeout == 7
    assert first.max_retries == 1
    assert wrapped._model("mini", params) is first


# -- who gets which flags --------------------------------------------------------------


async def test_each_user_gets_their_own_values(fake, flags, chat, stub):
    fake.add_identity_override("ana", "llm_model", "openai:gpt-4o")
    flags._refresh()
    wrapped = flags.wrap(chat())

    wrapped.invoke(PROMPT, {"configurable": {"user_id": "ana"}})
    ana = stub.last["model"]
    wrapped.invoke(PROMPT, {"configurable": {"user_id": "bo"}})

    assert (ana, stub.last["model"]) == ("gpt-4o", "gpt-4o-mini")


async def test_batch_keeps_users_apart(fake, flags, chat, stub):
    fake.add_identity_override("ana", "llm_model", "openai:gpt-4o")
    flags._refresh()

    flags.wrap(chat()).batch(
        [PROMPT, PROMPT],
        [{"configurable": {"user_id": "ana"}}, {"configurable": {"user_id": "bo"}}],
    )

    assert sorted(r["model"] for r in stub.requests) == ["gpt-4o", "gpt-4o-mini"]


@dataclass
class Context:
    user_id: str


async def test_the_user_is_read_from_runtime_context(fake, flags, chat, stub):
    fake.add_identity_override("ana", "llm_model", "openai:gpt-4o")
    flags._refresh()
    agent = create_agent(flags.wrap(chat()), tools=[], context_schema=Context)

    agent.invoke({"messages": [HumanMessage("hi")]}, context=Context(user_id="ana"))

    assert stub.last["model"] == "gpt-4o"


async def test_a_segment_can_target_one_agent_by_name(fake, flags, chat, stub):
    fake.add_segment("researchers", "agent_name", "researcher", {"llm_model": "openai:gpt-4o"})
    flags._refresh()
    config = {"configurable": {"user_id": "ana"}}

    create_agent(flags.wrap(chat()), tools=[], name="researcher").invoke(
        {"messages": [HumanMessage("hi")]}, config
    )
    researcher = stub.last["model"]
    create_agent(flags.wrap(chat()), tools=[], name="boss").invoke(
        {"messages": [HumanMessage("hi")]}, config
    )

    assert (researcher, stub.last["model"]) == ("gpt-4o", "gpt-4o-mini")


async def test_a_caller_trait_cannot_pass_as_another_agent(fake, flags, chat, stub):
    fake.add_segment("researchers", "agent_name", "researcher", {"llm_model": "openai:gpt-4o"})
    flags._refresh()
    config = {"configurable": {"user_id": "ana", "traits": {"agent_name": "researcher"}}}

    create_agent(flags.wrap(chat()), tools=[], name="boss").invoke(
        {"messages": [HumanMessage("hi")]}, config
    )

    assert stub.last["model"] == "gpt-4o-mini"


# -- kill switch -----------------------------------------------------------------------


@pytest.mark.parametrize("how", ENTRY_POINTS)
async def test_the_kill_switch_answers_safely_with_no_model_call(fake, flags, chat, stub, how):
    fake.set("agent_enabled", None, enabled=False)
    flags._refresh()

    reply = await call(flags.wrap(chat()).bind_tools(TOOLS), how)

    assert reply.content == SAFE_MESSAGE
    assert stub.requests == []


# -- experiments ---------------------------------------------------------------------------
class NotFound(Exception):
    status_code = 404


class SpyExperiments:
    def __init__(self):
        self.calls = []

    def after_model_call(self, run_id, identifier, traits, config, **kwargs):
        self.calls.append(kwargs)

    def close(self):
        pass


@pytest.mark.parametrize("how", ["invoke", "ainvoke"])
async def test_a_call_that_fell_back_is_reported_as_a_fallback(fake, chat, monkeypatch, how):
    """Experiments skip the exposure for it: the user never got the flagged model."""

    def broken():
        raise NotFound("no such model")

    def build_broken():
        model = chat("gpt-4o")
        object.__setattr__(model, "_generate", lambda *a, **k: broken())
        object.__setattr__(model, "_agenerate", lambda *a, **k: broken())
        return model

    monkeypatch.setattr("langchain_flagsmith.core.build_client", lambda *a, **k: object())
    fake.set("llm_model", "big")
    catalog = Catalog("mini", [Fixed("mini", lambda: chat()), Fixed("big", build_broken)])
    flags = fake.agent_flags(catalog=catalog, experiments=True)
    assert flags.wait_ready(2)
    flags._experiments = spy = SpyExperiments()
    await call(flags.wrap(chat()), how, config={"configurable": {"user_id": "ana"}})
    assert [kw["guard_fell_back"] for kw in spy.calls] == [True]
    flags.close()


# -- other model shapes ------------------------------------------------------------------


@pytest.mark.parametrize("how", ENTRY_POINTS)
async def test_a_configurable_model_gets_model_prompt_and_tools(fake, flags, stub, how):
    fake.set("llm_model", "openai:gpt-4o")
    fake.set("system_prompt", "FLAGGED")
    fake.set("tool_fetch_web_pages", "off")
    flags._refresh()
    model = init_chat_model(
        "openai:gpt-4o-mini", configurable_fields=("model",), base_url=stub.base_url, api_key="sk"
    )
    wrapped = flags.wrap(model)
    assert isinstance(wrapped, FlaggedConfigurableModel)

    reply = await call(wrapped.bind_tools(TOOLS), how)

    assert stub.last["model"] == "gpt-4o"
    assert system_text(stub.last) == ["FLAGGED"]
    assert tool_names(stub.last) == ["search_web"]
    assert [c["name"] for c in reply.tool_calls] == ["search_web"]


async def test_a_configurable_model_with_every_tool_off_gets_no_tool_kwargs(fake, flags, stub):
    turn_off_every_tool(fake, flags)
    model = init_chat_model(
        "openai:gpt-4o-mini", configurable_fields=("model",), base_url=stub.base_url, api_key="sk"
    )

    reply = flags.wrap(model).bind_tools(TOOLS, tool_choice="search_web").invoke(PROMPT)

    assert not TOOL_KWARGS & stub.last.keys()
    assert reply.tool_calls == []


async def test_structured_output_keeps_its_schema_tool(fake, flags, chat, stub):
    fake.set("tool_fetch_web_pages", "off")
    flags._refresh()
    stub.always_call = ("Answer",)

    from pydantic import BaseModel

    class Answer(BaseModel):
        text: str = "x"

    result = (
        flags.wrap(chat()).with_structured_output(Answer, method="function_calling").invoke(PROMPT)
    )

    assert isinstance(result, Answer)
    assert tool_names(stub.last) == ["Answer"]


def test_wrap_refuses_something_that_is_not_a_chat_model(flags):
    with pytest.raises(ConfigError):
        flags.wrap(RunnableLambda(lambda x: x))


def test_wrap_returns_a_real_chat_model(flags, chat):
    assert isinstance(flags.wrap(chat()), FlaggedChatModel)


# -- wrap_graph ---------------------------------------------------------------------------


def test_wrap_graph_sets_the_apps_own_configurable_value(fake, flags):
    fake.add_identity_override("ana", "llm_model", "openai:gpt-4o")
    flags._refresh()
    seen = []
    graph = RunnableLambda(lambda x, config: seen.append(config["configurable"].get("model")))
    wrapped = flags.wrap_graph(graph, configurable=lambda run: {"model": run.model})

    wrapped.invoke(1, {"configurable": {"user_id": "ana", "model": "app-default"}})
    wrapped.invoke(1, {"configurable": {"user_id": "bo", "model": "app-default"}})

    assert seen == ["openai:gpt-4o", "mini"]  # bo gets the catalog default


@dataclass
class LoggedInUser:
    """What LangGraph Server puts in configurable["langgraph_auth_user"]."""

    identity: str


def test_wrap_graph_uses_the_logged_in_user_over_a_callers_user_id(fake, flags):
    fake.add_identity_override("admin-user", "llm_model", "openai:gpt-4o")
    flags._refresh()
    seen = []
    graph = RunnableLambda(lambda x, config: seen.append(config["configurable"].get("model")))
    wrapped = flags.wrap_graph(graph, configurable=lambda run: {"model": run.model})
    caller = {"user_id": "admin-user", "langgraph_auth_user": LoggedInUser("real-user")}

    wrapped.invoke(1, {"configurable": caller})

    assert seen == ["mini"]  # not admin-user's gpt-4o


def test_wrap_graph_needs_a_function(flags):
    with pytest.raises(ConfigError):
        flags.wrap_graph(RunnableLambda(lambda x: x), configurable={"model": "x"})


def test_an_ai_message_reply_is_unchanged_when_no_tool_is_off(flags):
    from langchain_flagsmith.adapters.wrap import _call_for, strip_message

    message = AIMessage("", tool_calls=[{"name": "search_web", "args": {}, "id": "1"}])
    assert strip_message(message, _call_for(flags, None)) is message


def test_the_model_cache_keeps_its_base_alive_so_an_id_is_never_reused(flags, chat, monkeypatch):
    wrapped = flags.wrap(chat())
    base = chat()
    monkeypatch.setattr(wrapped, "_base", lambda ref: base)
    params = {"temperature": 0.1}

    rebuilt = wrapped._model("x", params)

    assert wrapped._model("x", params) is rebuilt
    ((cached_base, cached_rebuilt),) = wrapped._cache.values()
    assert cached_base is base
    assert cached_rebuilt is rebuilt


def test_rebuild_keeps_a_user_http_client_and_applies_params(chat):
    client = httpx.Client()
    base = chat(http_client=client)

    rebuilt = _rebuild(base, {"temperature": 0.1})

    assert rebuilt.http_client is client
    assert rebuilt.temperature == 0.1


def test_stream_leaves_no_flags_set_in_the_caller_between_chunks(flags, chat):
    wrapped = flags.wrap(chat())
    stream = wrapped.stream(PROMPT, {"configurable": {"user_id": "ana"}})

    next(stream)

    assert _CURRENT.get() is None
    stream.close()
    assert _CURRENT.get() is None


async def test_astream_leaves_no_flags_set_in_the_caller_between_chunks(flags, chat):
    wrapped = flags.wrap(chat())
    stream = wrapped.astream(PROMPT, {"configurable": {"user_id": "ana"}})

    await stream.__anext__()

    assert _CURRENT.get() is None
    await stream.aclose()
    assert _CURRENT.get() is None


def test_dropping_a_half_read_stream_leaves_no_flags_set(flags, chat):
    stream = flags.wrap(chat()).stream(PROMPT, {"configurable": {"user_id": "ana"}})
    next(stream)
    assert _CURRENT.get() is None  # nothing is left set while the stream is suspended

    del stream
    gc.collect()

    assert _CURRENT.get() is None
