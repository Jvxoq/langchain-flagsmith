import subprocess
import sys

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from langchain_flagsmith import testing
from langchain_flagsmith.errors import MissingExtraError
from langchain_flagsmith.testing import EchoChatModel, FakeFlagsmith


@tool
def get_time() -> str:
    """The time."""
    return "noon"


def test_echo_reply_shows_model_prompt_and_tools():
    model = EchoChatModel(model_name="fast").bind_tools([get_time])
    reply = model.invoke([SystemMessage("You are   helpful.\nBe brief."), HumanMessage("hi")])
    assert reply.content == (
        '[echo model, no key set] model=fast prompt="You are helpful. Be brief." tools=get_time'
    )


def test_echo_prompt_is_cut_to_40_characters():
    reply = EchoChatModel().invoke([SystemMessage("x" * 100)])
    assert reply.content == f'[echo model, no key set] model=echo prompt="{"x" * 40}" tools='


def test_echo_with_no_system_message_or_tools_has_empty_fields():
    reply = EchoChatModel().invoke([HumanMessage("hi")])
    assert reply.content == '[echo model, no key set] model=echo prompt="" tools='


def test_bind_tools_leaves_the_original_model_unchanged():
    model = EchoChatModel()
    bound = model.bind_tools([get_time])
    assert model.tool_names == []
    assert bound.tool_names == ["get_time"]


def test_fake_edits_show_up_in_the_next_refresh():
    fake = FakeFlagsmith({"llm_model": "fast"})
    client = fake.agent_flags()
    try:
        assert client.wait_ready(2)
        fake.set("llm_model", "smart")
        client._refresh()
        assert client.run_config().model == "smart"
        fake.set("llm_model", "smart", enabled=False)
        client._refresh()
        assert client.run_config().model is None
    finally:
        client.close()


def test_fake_segment_overrides_a_flag_for_matching_traits_only(fake, make_flags):
    fake.add_segment("beta", "plan", "pro", {"llm_model": "smart"})
    client = make_flags()
    assert client.wait_ready(2)
    assert client.run_config("u1", {"plan": "pro"}).model == "smart"
    assert client.run_config("u2", {"plan": "free"}).model == "fast"


def test_fake_identity_override_applies_to_that_identifier_only(fake, make_flags):
    fake.add_identity_override("u1", "llm_model", "smart")
    client = make_flags()
    assert client.wait_ready(2)
    assert client.run_config("u1").model == "smart"
    assert client.run_config("u2").model == "fast"


def test_fake_recover_ends_a_failure(fake, make_flags):
    fake.fail()
    client = make_flags()
    assert not client.wait_ready(0.05)
    fake.recover()
    client._refresh()
    assert client.wait_ready(1)


def test_fake_does_not_write_a_restart_file_unless_asked(fake, make_flags, monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    make_flags().wait_ready(1)
    assert list(tmp_path.iterdir()) == []


def test_unknown_name_in_testing_module_is_an_attribute_error():
    with pytest.raises(AttributeError):
        _ = testing.Nothing


def test_import_works_without_langchain_core():
    code = (
        "import sys\n"
        "sys.modules['langchain_core'] = None\n"
        "import langchain_flagsmith\n"
        "from langchain_flagsmith.testing import FakeFlagsmith\n"
        "from langchain_flagsmith import testing\n"
        "try:\n"
        "    testing.EchoChatModel\n"
        "except ImportError as exc:\n"
        "    print(type(exc).__name__, exc.code)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "MissingExtraError LFS001"


def test_missing_extra_error_is_what_the_module_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, "langchain_flagsmith._echo", None)
    with pytest.raises(MissingExtraError) as caught:
        _ = testing.EchoChatModel
    assert caught.value.fix == 'pip install "langchain-flagsmith[langchain]"'
