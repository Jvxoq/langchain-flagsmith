from typing import Any

import pytest
from conftest import skip_py310_async
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt
from scripted import ScriptedModel, tool_call

from langchain_flagsmith import Catalog, Fixed
from langchain_flagsmith.runconfig import BLOCKED_TOOL_MESSAGE, SAFE_MESSAGE

RAN: list[str] = []


@tool
def get_time() -> str:
    """The time."""
    RAN.append("get_time")
    return "noon"


class State(MessagesState):
    agent_flags: dict[str, Any] | None


@pytest.fixture(autouse=True)
def _clear_ran():
    RAN.clear()


def build_graph(flags, fast, *, pause=False):
    def agent(state: State):
        model = flags.model(state, fast).bind_tools([get_time])
        return {"messages": [model.invoke(state["messages"])]}

    async def aagent(state: State):
        model = flags.model(state, fast).bind_tools([get_time])
        return {"messages": [await model.ainvoke(state["messages"])]}

    def ask_human(state: State):
        interrupt("ok?")
        return {}

    tools = ToolNode([get_time], wrap_tool_call=flags.tool_guard, awrap_tool_call=flags.atool_guard)
    graph = StateGraph(State)
    graph.add_node("flags", flags.node)
    graph.add_node("agent", RunnableLambda(agent, afunc=aagent))
    graph.add_node("ask_human", ask_human)
    graph.add_node("tools", tools)
    graph.add_edge(START, "flags")
    graph.add_conditional_edges("flags", flags.route_if_disabled, {"continue": "agent", END: END})
    graph.add_edge("agent", "ask_human" if pause else "tools")
    if pause:
        graph.add_edge("ask_human", "tools")
    graph.add_conditional_edges("tools", lambda s: END)
    return graph.compile(checkpointer=InMemorySaver())


def make(make_flags, fast, **kwargs):
    flags = make_flags(catalog=Catalog(default="fast", entries=[Fixed("fast", lambda: fast)]))
    assert flags.wait_ready(2)
    return flags, build_graph(flags, fast, **kwargs)


def cfg(thread):
    return {"configurable": {"thread_id": thread, "user_id": thread}}


ASK = {"messages": [HumanMessage("hi")]}


async def test_kill_switch_ends_the_graph_with_no_model_call(fake, make_flags, run):
    fake.set("agent_enabled", None, enabled=False)
    fast = ScriptedModel()
    _, graph = make(make_flags, fast)

    result = await run(graph, ASK, cfg("t1"))

    assert result["messages"][-1].content == SAFE_MESSAGE
    assert fast.calls == []


async def test_a_hidden_tool_call_is_blocked_and_the_tool_never_runs(fake, make_flags, run):
    fake.set("tool_get_time", "off")
    fast = ScriptedModel(script=[tool_call("get_time")])
    _, graph = make(make_flags, fast)

    result = await run(graph, ASK, cfg("t1"))

    assert RAN == []
    assert result["messages"][-1].content == BLOCKED_TOOL_MESSAGE


async def test_a_tool_that_is_on_still_runs(fake, make_flags, run):
    fast = ScriptedModel(script=[tool_call("get_time")])
    _, graph = make(make_flags, fast)

    result = await run(graph, ASK, cfg("t1"))

    assert RAN == ["get_time"]
    assert result["messages"][-1].content == "noon"


async def test_model_swap_follows_the_flag(fake, make_flags, run):
    fake.set("llm_model", "smart")
    fast = ScriptedModel(script=[AIMessage("from fast")])
    smart = ScriptedModel(script=[AIMessage("from smart")])
    flags = make_flags(
        catalog=Catalog(
            default="fast", entries=[Fixed("fast", lambda: fast), Fixed("smart", lambda: smart)]
        )
    )
    assert flags.wait_ready(2)
    graph = build_graph(flags, fast)

    result = await run(graph, ASK, cfg("t1"))

    assert result["agent_flags"]["model"] == "smart"
    assert fast.calls == []
    assert len(smart.calls) == 1


async def test_resume_keeps_the_old_config_and_a_new_run_reads_fresh_flags(
    fake, make_flags, run, request
):
    skip_py310_async(request)  # the test's own interrupt() needs get_config()
    fast = ScriptedModel(script=[tool_call("get_time"), tool_call("get_time", "c2")])
    flags, graph = make(make_flags, fast, pause=True)

    paused = await run(graph, ASK, cfg("t1"))
    assert "__interrupt__" in paused

    fake.set("tool_get_time", "off")
    flags._refresh()

    resumed = await run(graph, Command(resume=True), cfg("t1"))
    assert RAN == ["get_time"]
    assert resumed["messages"][-1].content == "noon"

    paused = await run(graph, ASK, cfg("t2"))
    assert "__interrupt__" in paused
    resumed = await run(graph, Command(resume=True), cfg("t2"))
    assert RAN == ["get_time"]
    assert resumed["messages"][-1].content == BLOCKED_TOOL_MESSAGE


def test_object_state_uses_the_saved_run_config(make_flags):
    """A pydantic or dataclass state must not fall back to environment flags."""
    from dataclasses import dataclass

    from pydantic import BaseModel

    flags, _ = make(make_flags, ScriptedModel())
    saved = flags.seal({**flags.run_config().to_dict(), "enabled": False})

    class PydanticState(BaseModel):
        agent_flags: dict[str, Any] | None = None

    @dataclass
    class DataState:
        agent_flags: dict[str, Any] | None = None

    for state in (PydanticState(agent_flags=saved), DataState(agent_flags=saved)):
        assert flags.route_if_disabled(state) == END
        assert flags.config_for(state).enabled is False
    assert flags.route_if_disabled(PydanticState()) == "continue"
