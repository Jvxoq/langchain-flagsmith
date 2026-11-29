import json
import tempfile
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest
from conftest import warnings_with

from langchain_flagsmith import AgentFlags, Catalog, Fixed, core
from langchain_flagsmith.errors import (
    CODES,
    ConfigError,
    FlagsNotReady,
    MissingExtraError,
    WarnOnce,
    cause_text,
    format_message,
    mask_keys,
    package_version,
)

KEY = "ser.fakefakefakefake"
ERRORS_DOC = Path(__file__).parents[2] / "docs" / "errors.md"


def logged(logs, code):
    (record,) = warnings_with(logs, code)
    return record.getMessage()


def lfs001(fake, make_flags, logs):
    return str(MissingExtraError("langchain", "EchoChatModel"))


def lfs002(fake, make_flags, logs):
    with pytest.raises(ConfigError) as caught:
        AgentFlags(KEY, api_url="not a url")
    return str(caught.value)


def lfs003(fake, make_flags, logs):
    fake.fail()
    with pytest.raises(FlagsNotReady) as caught:
        make_flags().wait_ready(0.05, strict=True)
    return str(caught.value)


def lfs004(fake, make_flags, logs):
    fake.fail(status=401)
    make_flags().wait_ready(0.05)
    return logged(logs, "LFS004")


def lfs005(fake, make_flags, logs):
    make_flags(api_url="http://flagsmith.example.com/api/v1/")
    return logged(logs, "LFS005")


def lfs010(fake, make_flags, logs):
    fake.remove("tool_get_time")
    client = make_flags()
    client.expect_tools(["get_time"])
    client.wait_ready(1)
    return logged(logs, "LFS010")


def lfs011(fake, make_flags, logs):
    fake.set("llm_model", "nonexistent")
    client = make_flags()
    client.wait_ready(1)
    client.run_config()
    return logged(logs, "LFS011")


def lfs012(fake, make_flags, logs):
    def broken():
        raise RuntimeError("boom")

    catalog = Catalog("fast", [Fixed("fast", lambda: 1), Fixed("smart", broken)])
    fake.set("llm_model", "smart")
    client = make_flags(catalog=catalog)
    client.wait_ready(1)
    client.run_config()
    return logged(logs, "LFS012")


def lfs013(fake, make_flags, logs):
    client = make_flags(experiments=True)
    client.wait_ready(1)
    client.run_config()
    return logged(logs, "LFS013")


def lfs014(fake, make_flags, logs):
    make_flags().expect_tools(["web-search", "Web_Search"])
    return logged(logs, "LFS014")


def lfs015(fake, make_flags, logs):
    client = make_flags()
    client.wait_ready(1)
    client.config_for({"agent_flags": {**client.run_config().to_dict(), "seal": "forged"}})
    return logged(logs, "LFS015")


def lfs016(fake, make_flags, logs):
    from langchain_core.messages import HumanMessage

    from langchain_flagsmith.testing import EchoChatModel

    fake.set("llm_model", "smart")
    client = make_flags(catalog=None)
    client.wait_ready(1)
    client.wrap(EchoChatModel(model_name="own")).invoke([HumanMessage("hi")])
    return logged(logs, "LFS016")


def lfs020(fake, make_flags, logs):
    fake.set("llm_model", "smart")
    client = make_flags()
    client.wait_ready(1)

    class NotFound(Exception):
        status_code = 404

    def call(ref):
        if ref == "smart":
            raise NotFound("no such model")
        return ref

    client.guarded(client.run_config(), call)
    return logged(logs, "LFS020")


def lfs021(fake, make_flags, logs):
    clock = [1000.0]
    original = core._now
    core._now = lambda: clock[0]
    try:
        client = make_flags(refresh_interval=10)
        client.wait_ready(1)
        fake.fail()
        clock[0] += 31
        client._refresh()
    finally:
        core._now = original
    return logged(logs, "LFS021")


def lfs030(fake, make_flags, logs):
    make_flags(webhook_secret="s").handle_webhook(b"{}", "bad")
    return logged(logs, "LFS030")


def lfs031(fake, make_flags, logs):
    blocker = Path(tempfile.mkdtemp()) / "file"
    blocker.write_text("x")
    make_flags(lkg_path=blocker / "env.json").wait_ready(1)
    return logged(logs, "LFS031")


SCENARIOS = {
    "LFS001": lfs001,
    "LFS002": lfs002,
    "LFS003": lfs003,
    "LFS004": lfs004,
    "LFS005": lfs005,
    "LFS010": lfs010,
    "LFS011": lfs011,
    "LFS012": lfs012,
    "LFS013": lfs013,
    "LFS014": lfs014,
    "LFS015": lfs015,
    "LFS016": lfs016,
    "LFS020": lfs020,
    "LFS021": lfs021,
    "LFS030": lfs030,
    "LFS031": lfs031,
}


def test_every_code_has_a_scenario():
    assert SCENARIOS.keys() == CODES.keys()


@pytest.mark.parametrize("code", SCENARIOS)
def test_message_names_its_code_ends_with_a_fix_line_and_hides_the_key(
    code, fake, make_flags, logs
):
    message = SCENARIOS[code](fake, make_flags, logs)
    lines = message.splitlines()
    assert f"({code})" in lines[0]
    assert lines[-1].startswith("fix: ")
    assert len(lines[-1]) > len("fix: ")
    assert KEY not in message
    assert "fakefakefake" not in message


def test_keys_are_masked_wherever_they_appear():
    text = "bad ser.abcdef123456 and (ser.ZZZZZZZZ99) but not user.abcdef123456 or ser.short"
    assert mask_keys(text) == "bad ser.**** and (ser.****) but not user.abcdef123456 or ser.short"


def test_message_with_a_key_in_any_part_is_masked():
    message = format_message(
        "failed for ser.aaaaaaaaaa",
        "LFS002",
        "use ser.bbbbbbbbbb",
        cause="ser.cccccccccc",
        context="ser.dddddddddd",
        recovery="ser.eeeeeeeeee",
    )
    assert "ser.a" not in message and "ser.b" not in message
    assert message.count("ser.****") == 5


def test_optional_lines_appear_in_a_fixed_order():
    message = format_message("what", "LFS010", "do this", cause="c", context="x", recovery="r")
    assert message.splitlines() == [
        "what (LFS010)",
        "  cause: c",
        "  context: x",
        "  recovery: r",
        "fix: do this",
    ]


def test_cause_is_one_line_by_default_and_a_full_trace_in_debug_mode(monkeypatch):
    try:
        raise ValueError("first\nsecond")
    except ValueError as exc:
        error = exc
    monkeypatch.delenv("LANGCHAIN_FLAGSMITH_DEBUG", raising=False)
    assert cause_text(error) == "ValueError: first"
    monkeypatch.setenv("LANGCHAIN_FLAGSMITH_DEBUG", "1")
    assert "Traceback" in cause_text(error)


def test_warn_once_logs_each_flag_and_reason_one_time(logs):
    warn = WarnOnce()
    args = {"code": "LFS011", "what": "w", "fix": "f"}
    assert warn("a", "r", **args) is True
    assert warn("a", "r", **args) is False
    assert warn("a", "other", **args) is True
    assert warn("b", "r", **args) is True
    assert len(warnings_with(logs, "LFS011")) == 3


def test_warning_record_carries_code_and_fix_for_log_filters(logs):
    WarnOnce()("a", "r", code="LFS011", what="w", fix="do f")
    (record,) = warnings_with(logs, "LFS011")
    assert record.fix == "do f"
    assert record.name == "langchain_flagsmith"


def test_flag_values_never_reach_an_error_message(fake, make_flags, logs):
    fake.set("llm_params", json.dumps({"api_key": "ser.leakleakleak"}))
    make_flags().wait_ready(1)
    assert "ser.leakleakleak" not in "".join(r.getMessage() for r in logs.records)


def test_missing_extra_is_an_import_error_with_the_install_command():
    error = MissingExtraError("langgraph", "the checkpoint adapter")
    assert isinstance(error, ImportError)
    assert error.fix == 'pip install "langchain-flagsmith[langgraph]"'


@pytest.mark.parametrize("code", CODES)
def test_every_code_has_a_row_in_the_errors_doc(code):
    assert any(line.startswith(f"| {code} |") for line in ERRORS_DOC.read_text().splitlines())


def test_package_version_is_unknown_when_the_package_is_not_installed(monkeypatch):
    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr("langchain_flagsmith.errors.version", missing)
    assert package_version() == "unknown"


def test_provider_keys_and_bearer_tokens_are_masked():
    text = (
        "sk-ant-api03-abcdefgh12345678 sk-proj-AbCd_1234efgh5678 Authorization: Bearer abc.def-123"
    )
    assert mask_keys(text) == "sk-**** sk-**** Authorization: Bearer ****"


def test_short_sk_words_are_left_alone():
    text = "the sk-learn task, sk-short and desk-abcdefghijklmnopqrstuvwxyz stay"
    assert mask_keys(text) == text


def test_bearer_masks_the_authorization_value_and_long_bare_tokens_only():
    assert mask_keys("Authorization:Bearer short") == "Authorization:Bearer ****"
    assert mask_keys("bearer abcdefghij1234567890") == "bearer ****"
    assert mask_keys("Bearer token expired") == "Bearer token expired"


def test_lfs015_says_unsealed_for_a_copy_with_no_seal(fake, make_flags, logs):
    client = make_flags()
    client.wait_ready(1)
    client.config_for({"agent_flags": client.run_config().to_dict()})
    assert "has no seal" in logged(logs, "LFS015")


def test_lfs015_says_shape_for_a_valid_seal_with_wrong_values(fake, make_flags, logs):
    client = make_flags()
    client.wait_ready(1)
    client.config_for({"agent_flags": client.seal({"model": "smart", "enabled": True})})
    assert "do not fit this version" in logged(logs, "LFS015")
