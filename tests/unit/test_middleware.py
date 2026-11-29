from types import SimpleNamespace

import pytest
from conftest import skip_py310_async, wait_for
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from scripted import ScriptedModel, tool_call

from langchain_flagsmith import Catalog, Fixed
from langchain_flagsmith.adapters._run import start_run
from langchain_flagsmith.runconfig import BLOCKED_TOOL_MESSAGE, SAFE_MESSAGE

RAN: list[str] = []


@tool
def get_time() -> str:
    """The time."""
    RAN.append("get_time")
    return "noon"


@tool
def search_docs(query: str) -> str:
    """Search."""
    RAN.append("search_docs")
    return query


@pytest.fixture(autouse=True)
def _clear_ran():
    RAN.clear()


def build(make_flags, fast, smart=None, **kwargs):
    entries = [Fixed("fast", lambda: fast), Fixed("smart", lambda: smart or fast)]
    flags = make_flags(catalog=Catalog(default="fast", entries=entries), **kwargs)
    assert flags.wait_ready(2)
    agent = create_agent(model=fast, tools=[get_time, search_docs], middleware=[flags.middleware()])
    return flags, agent


ASK = {"messages": [HumanMessage("hi")]}


async def test_kill_switch_answers_safely_with_no_model_call(fake, make_flags, run):
    fake.set("agent_enabled", None, enabled=False)
    fast = ScriptedModel()
    _, agent = build(make_flags, fast)

    result = await run(agent, ASK)

    assert result["messages"][-1].content == SAFE_MESSAGE
    assert fast.calls == []
    assert result["agent_flags"]["enabled"] is False


async def test_a_hidden_tool_call_is_blocked_and_the_tool_never_runs(fake, make_flags, run):
    fake.set("tool_get_time", "off")
    fast = ScriptedModel(script=[tool_call("get_time"), AIMessage("sorry")])
    _, agent = build(make_flags, fast)

    result = await run(agent, ASK)

    assert RAN == []
    blocked = [m for m in result["messages"] if m.type == "tool"]
    assert [m.content for m in blocked] == [BLOCKED_TOOL_MESSAGE]
    assert result["messages"][-1].content == "sorry"


async def test_a_tool_that_is_on_still_runs(fake, make_flags, run):
    fast = ScriptedModel(script=[tool_call("get_time"), AIMessage("noon")])
    _, agent = build(make_flags, fast)

    result = await run(agent, ASK)

    assert RAN == ["get_time"]
    assert result["messages"][-1].content == "noon"


async def test_model_swap_follows_the_flag(fake, make_flags, run):
    fake.set("llm_model", "smart")
    fast = ScriptedModel(script=[AIMessage("from fast")])
    smart = ScriptedModel(script=[AIMessage("from smart")])
    _, agent = build(make_flags, fast, smart)

    result = await run(agent, ASK)

    assert result["messages"][-1].content == "from smart"
    assert fast.calls == []
    assert len(smart.calls) == 1


async def test_prompt_flag_becomes_the_system_message(fake, make_flags, run):
    fake.set("system_prompt", "Talk like a pirate.")
    fast = ScriptedModel(script=[AIMessage("arr")])
    _, agent = build(make_flags, fast)

    await run(agent, ASK)

    assert "Talk like a pirate." in fast.calls[0][0]


async def test_the_run_config_is_written_to_state(fake, make_flags, run):
    fake.set("llm_model", "smart")
    _, agent = build(make_flags, ScriptedModel(), ScriptedModel())

    result = await run(agent, ASK)

    assert result["agent_flags"]["model"] == "smart"


async def test_user_and_role_reach_the_flags(fake, make_flags, run, request):
    skip_py310_async(request)
    fake.add_segment("beta", "role", "beta", {"llm_model": "smart"})
    fast = ScriptedModel(script=[AIMessage("from fast")])
    smart = ScriptedModel(script=[AIMessage("from smart")])
    _, agent = build(make_flags, fast, smart)

    def config(user, role):
        return {"configurable": {"user_id": user, "traits": {"role": role}}}

    free = await run(agent, ASK, config("u1", "free"))
    beta = await run(agent, ASK, config("u2", "beta"))

    assert free["agent_flags"]["model"] == "fast"
    assert beta["agent_flags"]["model"] == "smart"
    assert wait_for(lambda: len(smart.calls) == 1)


async def test_user_and_role_in_the_runtime_context_reach_the_flags(fake, make_flags, run):
    # The way to pass the user on Python 3.10 async, where the run config is out of reach.
    fake.add_segment("beta", "role", "beta", {"llm_model": "smart"})
    smart = ScriptedModel(script=[AIMessage("from smart")])
    _, agent = build(make_flags, ScriptedModel(), smart)

    beta = await run(agent, ASK, context={"user_id": "u2", "traits": {"role": "beta"}})

    assert beta["agent_flags"]["model"] == "smart"


class SpyExperiments:
    def __init__(self):
        self.calls = []

    def after_model_call(self, run_id, identifier, traits, config, **kwargs):
        self.calls.append((run_id, kwargs))
        return False

    def close(self):
        pass


def build_with_experiments(monkeypatch, make_flags, fast):
    monkeypatch.setattr("langchain_flagsmith.core.build_client", lambda *a, **k: object())
    flags, agent = build(make_flags, fast, experiments=True)
    flags._experiments = spy = SpyExperiments()
    return spy, agent


async def test_experiments_hear_about_each_model_call(fake, make_flags, run, monkeypatch):
    fast = ScriptedModel(script=[tool_call("get_time"), AIMessage("done")])
    spy, agent = build_with_experiments(monkeypatch, make_flags, fast)

    await run(agent, ASK)

    assert len(spy.calls) == 2
    assert len({run_id for run_id, _ in spy.calls}) == 1
    assert all(kw["guard_fell_back"] is False and kw["error"] is False for _, kw in spy.calls)
    assert all(kw["latency_ms"] is not None for _, kw in spy.calls)


async def test_experiments_hear_nothing_when_the_kill_switch_is_off(
    fake, make_flags, run, monkeypatch
):
    fake.set("agent_enabled", None, enabled=False)
    spy, agent = build_with_experiments(monkeypatch, make_flags, ScriptedModel())

    await run(agent, ASK)

    assert spy.calls == []


async def test_manage_prompt_false_leaves_the_system_prompt_alone(fake, make_flags, run):
    fake.set("system_prompt", "Talk like a pirate.")
    fast = ScriptedModel(script=[AIMessage("ok")])
    flags = make_flags(catalog=Catalog("fast", [Fixed("fast", lambda: fast)]))
    assert flags.wait_ready(2)
    agent = create_agent(
        model=fast,
        tools=[get_time],
        system_prompt="Mine.",
        middleware=[flags.middleware(manage_prompt=False)],
    )

    await run(agent, ASK)

    assert "Mine." in fast.calls[0][0]
    assert not any("pirate" in text for text in fast.calls[0])


@tool
def flip_kill_switch() -> str:
    """Turns the kill switch off in the environment, then refreshes the flags."""
    FLIP()
    return "flipped"


FLIP = lambda: None  # noqa: E731  (each test sets what the tool does)


async def test_kill_switch_flipped_mid_run_stops_the_next_model_call(fake, make_flags, run):
    global FLIP
    fast = ScriptedModel(script=[tool_call("flip_kill_switch"), AIMessage("never sent")])
    flags = make_flags(catalog=Catalog("fast", [Fixed("fast", lambda: fast)]))
    assert flags.wait_ready(2)

    def flip():
        fake.set("agent_enabled", None, enabled=False)
        flags._refresh()

    FLIP = flip
    agent = create_agent(model=fast, tools=[flip_kill_switch], middleware=[flags.middleware()])

    result = await run(agent, ASK)

    assert len(fast.calls) == 1
    assert result["messages"][-1].content == SAFE_MESSAGE


def test_kill_switch_flipped_mid_run_blocks_the_next_tool_call(fake, make_flags):
    flags = make_flags()
    assert flags.wait_ready(2)
    middleware = flags.middleware()
    _, update = start_run(flags)
    state = {"agent_flags": update["agent_flags"]}
    request = SimpleNamespace(tool_call={"name": "get_time", "id": "c1"}, state=state)
    ran = []

    assert middleware.wrap_tool_call(request, lambda r: ran.append(1) or "result") == "result"

    fake.set("agent_enabled", None, enabled=False)
    flags._refresh()
    blocked = middleware.wrap_tool_call(request, lambda r: ran.append(2) or "result")

    assert ran == [1]
    assert blocked.content == BLOCKED_TOOL_MESSAGE
    assert blocked.status == "error"


async def test_agent_flags_sent_by_a_client_do_not_change_the_run(fake, make_flags, run):
    fake.set("llm_model", "smart")
    fast = ScriptedModel(script=[AIMessage("from fast")])
    smart = ScriptedModel(script=[AIMessage("from smart")])
    _, agent = build(make_flags, fast, smart)
    flags_in_state = {"model": "fast", "enabled": True}  # no seal: a client wrote it

    result = await run(agent, {**ASK, "agent_flags": flags_in_state})

    assert result["messages"][-1].content == "from smart"
