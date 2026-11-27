import json

from conftest import warnings_with

from langchain_flagsmith import Catalog, Fixed, Open
from langchain_flagsmith.params import Int, OpenAIParams, Params


def test_flags_become_plain_values_in_one_run_config(flags):
    config = flags.run_config()
    assert (config.model, config.prompt, config.enabled) == ("fast", "You are helpful.", True)
    assert config.tools == {"get_time": True, "search_docs": True}
    assert config.source == "network"


def test_run_config_ignores_a_flag_flip_that_lands_mid_run(fake, flags):
    config = flags.run_config()
    fake.set("llm_model", "smart")
    flags._refresh()
    assert config.model == "fast"
    assert flags.run_config().model == "smart"


def test_value_flag_with_toggle_off_counts_as_missing(fake, flags):
    fake.set("system_prompt", "Bad prompt", enabled=False)
    flags._refresh()
    config = flags.run_config()
    assert config.prompt is None
    assert "system_prompt" in config.fallbacks


def test_prerequisite_that_is_off_sends_llm_model_back_to_the_default(fake, flags):
    fake.set("llm_model", "smart")
    fake.set("gateway_ready", None)
    fake.require("llm_model", "gateway_ready")
    flags._refresh()
    assert flags.run_config("user-1").model == "smart"

    fake.set("gateway_ready", None, enabled=False)
    flags._refresh()
    for identifier in ("user-1", None):
        config = flags.run_config(identifier)
        assert config.model == "fast"
        assert "llm_model" in config.fallbacks


def test_bad_llm_model_falls_back_for_that_flag_only(fake, flags, logs):
    fake.set("llm_model", "gpt-9")
    fake.set("system_prompt", "New prompt")
    flags._refresh()
    config = flags.run_config()
    assert config.model == "fast"
    assert config.prompt == "New prompt"
    assert "llm_model" in config.fallbacks
    assert "system_prompt" not in config.fallbacks
    (warning,) = warnings_with(logs, "LFS011")
    assert "set llm_model to one of: fast, smart" in warning.fix


def test_bad_flag_warns_once_across_many_runs(fake, flags, logs):
    fake.set("llm_model", "gpt-9")
    flags._refresh()
    for _ in range(5):
        flags.run_config()
    assert len(warnings_with(logs, "LFS011")) == 1


def test_tool_with_toggle_off_is_off_even_when_value_says_on(fake, flags):
    fake.set("tool_get_time", "on", enabled=False)
    flags._refresh()
    assert flags.run_config().tools["get_time"] is False


def test_tool_value_off_turns_the_tool_off_for_the_user(fake, flags):
    fake.set("tool_get_time", "off")
    flags._refresh()
    config = flags.run_config()
    assert config.tools["get_time"] is False
    assert config.tool_enabled("get_time") is False


def test_tool_with_no_flag_stays_on(flags):
    assert flags.run_config().tool_enabled("brand-new-tool") is True


def test_tool_name_with_dashes_maps_to_its_flag(fake, flags):
    fake.set("tool_web_search", "off")
    flags._refresh()
    assert flags.run_config().tool_enabled("Web-Search") is False


def test_tool_with_unknown_value_stays_on_with_a_warning(fake, flags, logs):
    fake.set("tool_get_time", "maybe")
    flags._refresh()
    assert flags.run_config().tools["get_time"] is True
    assert len(warnings_with(logs, "LFS011")) == 1


def test_missing_agent_enabled_keeps_the_agent_on(fake, make_flags):
    fake.remove("agent_enabled")
    client = make_flags()
    client.wait_ready(2)
    assert client.run_config().enabled is True


def test_agent_enabled_off_turns_the_agent_off(fake, flags):
    fake.set("agent_enabled", None, enabled=False)
    flags._refresh()
    assert flags.run_config().enabled is False


def test_missing_tool_flag_warns_once_at_the_first_good_refresh(fake, make_flags, logs):
    fake.remove("tool_get_time")
    client = make_flags()
    client.expect_tools(["get_time", "search_docs"])
    client.wait_ready(2)
    client._refresh()
    (warning,) = warnings_with(logs, "LFS010")
    assert "tool_get_time" in warning.getMessage()
    assert client.status()["missing_flags"] == ["tool_get_time"]


def test_missing_kill_switch_warns(fake, make_flags, logs):
    fake.remove("agent_enabled")
    make_flags().wait_ready(2)
    assert "agent_enabled" in warnings_with(logs, "LFS010")[0].getMessage()


def test_segment_override_gives_beta_users_the_smart_model(fake, flags):
    fake.add_segment("beta", "role", "beta", {"llm_model": "smart"})
    flags._refresh()
    assert flags.run_config("u1", {"role": "beta"}).model == "smart"
    assert flags.run_config("u2", {"role": "free"}).model == "fast"


def test_run_without_an_identifier_reads_environment_flags(fake, flags):
    fake.add_segment("beta", "role", "beta", {"llm_model": "smart"})
    flags._refresh()
    assert flags.run_config().model == "fast"


def test_split_flag_keeps_value_variant_key_and_experiment_id(fake, flags):
    fake.set("llm_model", "fast", variants={"smart": ("smart", 100)}, experiment=(7, "model test"))
    flags._refresh()
    config = flags.run_config("user-1")
    assert config.model == "smart"
    assert config.variants["llm_model"] == {
        "variant": "smart",
        "value": "smart",
        "experiment_id": 7,
    }


def test_split_gives_each_user_a_stable_variant(fake, flags):
    fake.set("llm_model", "fast", variants={"smart": ("smart", 50)})
    flags._refresh()
    seen = {f"user-{n}": flags.run_config(f"user-{n}").model for n in range(40)}
    assert set(seen.values()) == {"fast", "smart"}
    assert all(flags.run_config(user).model == model for user, model in seen.items())


def test_identity_override_beats_the_environment_value(fake, flags):
    fake.add_identity_override("me", "llm_model", "smart")
    flags._refresh()
    assert flags.run_config("me").model == "smart"
    assert flags.run_config("someone").model == "fast"


def test_split_variant_that_fails_its_check_falls_back_with_no_variant(fake, flags):
    fake.set("llm_model", "fast", variants={"typo": ("gpt-9", 100)})
    flags._refresh()
    config = flags.run_config("user-1")
    assert config.model == "fast"
    assert config.variants == {}
    assert "llm_model" in config.fallbacks


def test_experiments_without_an_identifier_warn_once(fake, make_flags, logs):
    client = make_flags(experiments=True)
    client.wait_ready(2)
    client.run_config()
    client.run_config()
    assert len(warnings_with(logs, "LFS013")) == 1


def test_default_identify_follows_the_documented_lookup_order(flags):
    class Runtime:
        context = {"user_id": "from-context"}

    assert flags.identify_run(Runtime()) == ("from-context", {})
    assert flags.identify_run({"configurable": {"user_id": "from-config"}}) == ("from-config", {})

    class Server:
        class server_info:  # noqa: N801
            class user:  # noqa: N801
                identity = "from-platform"

    assert flags.identify_run(Server()) == ("from-platform", {})
    assert flags.identify_run(object()) == (None, {})


def test_custom_identify_wins_over_the_default_lookup(make_flags):
    client = make_flags(identify=lambda ctx: (ctx["who"], {"role": "beta"}))
    assert client.identify_run({"who": "u1", "context": {"user_id": "ignored"}}) == (
        "u1",
        {"role": "beta"},
    )


def test_open_entry_model_name_not_on_the_list_falls_back_at_read_time(fake, make_flags, logs):
    catalog = Catalog(
        default="fast",
        entries=[
            Fixed("fast", lambda: "f"),
            Open("gateway", lambda name: name, models=["gpt-5.1"]),
        ],
    )
    fake.set("llm_model", "gateway:gpt-oss")
    client = make_flags(catalog=catalog)
    client.wait_ready(2)
    assert client.run_config().model == "fast"
    assert warnings_with(logs, "LFS011")


def test_open_entry_model_on_the_list_is_kept(fake, make_flags):
    catalog = Catalog(
        default="fast",
        entries=[
            Fixed("fast", lambda: "f"),
            Open("gateway", lambda name: name, models=["gpt-5.1"]),
        ],
    )
    fake.set("llm_model", "gateway:gpt-5.1")
    client = make_flags(catalog=catalog)
    client.wait_ready(2)
    assert client.run_config().model == "gateway:gpt-5.1"


def test_builder_that_raises_falls_back_with_lfs012(fake, make_flags, logs):
    def broken():
        raise ImportError("no module", name="langchain_anthropic")

    catalog = Catalog(default="fast", entries=[Fixed("fast", lambda: "f"), Fixed("smart", broken)])
    fake.set("llm_model", "smart")
    client = make_flags(catalog=catalog)
    client.wait_ready(2)
    assert client.run_config().model == "fast"
    (warning,) = warnings_with(logs, "LFS012")
    assert warning.fix == "pip install langchain-anthropic"


def test_without_a_catalog_the_flag_value_passes_through(fake, make_flags):
    fake.set("llm_model", "openai:gpt-5.1")
    client = make_flags(catalog=None)
    client.wait_ready(2)
    assert client.run_config().model == "openai:gpt-5.1"


def test_max_tokens_in_llm_params_reaches_the_run_config(fake, make_flags):
    catalog = Catalog(default="fast", entries=[Fixed("fast", lambda: "f", params=OpenAIParams())])
    fake.set("llm_params", json.dumps({"max_tokens": 1024}))
    client = make_flags(catalog=catalog)
    client.wait_ready(2)
    assert client.run_config().params == {"max_tokens": 1024}


def test_llm_params_key_the_entry_does_not_allow_is_dropped_with_a_warning(fake, make_flags, logs):
    catalog = Catalog(
        default="fast",
        entries=[Fixed("fast", lambda: "f", params=Params({"max_tokens": Int(1, 4096)}))],
    )
    fake.set("llm_params", json.dumps({"max_tokens": 1024, "temperature": 0.2}))
    client = make_flags(catalog=catalog)
    client.wait_ready(2)
    assert client.run_config().params == {"max_tokens": 1024}
    (warning,) = warnings_with(logs, "LFS011")
    assert "temperature" in warning.getMessage()


def test_llm_params_are_checked_against_the_model_this_run_uses(fake, make_flags):
    catalog = Catalog(
        default="fast",
        entries=[
            Fixed("fast", lambda: "f", params=Params({"max_tokens": Int(1, 4096)})),
            Fixed("smart", lambda: "s", params=Params({"top_k": Int(0, 100)})),
        ],
    )
    fake.set("llm_params", json.dumps({"max_tokens": 50, "top_k": 5}))
    fake.add_segment("beta", "role", "beta", {"llm_model": "smart"})
    client = make_flags(catalog=catalog)
    client.wait_ready(2)
    assert client.run_config("a", {"role": "free"}).params == {"max_tokens": 50}
    assert client.run_config("b", {"role": "beta"}).params == {"top_k": 5}


def test_llm_params_for_an_entry_without_params_are_ignored_with_a_warning(fake, flags, logs):
    fake.set("llm_params", json.dumps({"max_tokens": 10}))
    flags._refresh()
    assert flags.run_config().params == {}
    assert len(warnings_with(logs, "LFS011")) == 1


def test_llm_params_that_is_not_a_json_object_falls_back(fake, make_flags, logs):
    catalog = Catalog(default="fast", entries=[Fixed("fast", lambda: "f", params=OpenAIParams())])
    fake.set("llm_params", "not json")
    client = make_flags(catalog=catalog)
    client.wait_ready(2)
    assert client.run_config().params == {}
    assert "llm_params" in client.run_config().fallbacks
    assert len(warnings_with(logs, "LFS011")) == 1
