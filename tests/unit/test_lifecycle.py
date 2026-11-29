import os
import time

import pytest
from conftest import wait_for, warnings_with

from langchain_flagsmith import AgentFlags, core
from langchain_flagsmith.core import _is_local_host
from langchain_flagsmith.errors import ConfigError, FlagsNotReady, package_version


def test_constructor_makes_no_network_call_and_starts_no_thread(fake, make_flags):
    client = make_flags()
    assert fake.fetches == 0
    assert client._thread is None
    assert client.status()["source"] == "fallback"


def test_key_without_ser_prefix_raises_lfs002_without_echoing_the_key():
    with pytest.raises(ConfigError) as caught:
        AgentFlags("abcdef123456", api_url="http://x/api/v1/")
    assert caught.value.code == "LFS002"
    assert "abcdef123456" not in str(caught.value)
    assert caught.value.fix.startswith("use the server-side key")


@pytest.mark.parametrize(
    "bad",
    [
        {"api_url": "localhost:8000"},
        {"refresh_interval": 0},
        {"request_timeout": -1},
        {"catalog": "fast"},
        {"identify": "me"},
        {"webhook_secret": ""},
    ],
)
def test_bad_constructor_argument_raises_lfs002(bad):
    with pytest.raises(ConfigError):
        AgentFlags("ser.fakefakefakefake", **{"api_url": "http://x/api/v1/", **bad})


def test_scripts_get_real_values_after_wait_ready(fake, make_flags):
    fake.set("llm_model", "smart")
    client = make_flags()
    assert client.wait_ready(1) is True
    assert client.run_config().model == "smart"
    assert client.status()["ready"] is True


def test_wait_ready_times_out_with_false_and_lfs003(fake, make_flags, logs):
    fake.fail()
    client = make_flags()
    assert client.wait_ready(0.1) is False
    (warning,) = warnings_with(logs, "LFS003")
    assert "ConnectionError" in warning.getMessage()
    assert "ser." not in warning.getMessage()
    assert f"langchain-flagsmith {package_version()}" in warning.getMessage()


def test_wait_ready_strict_raises_flags_not_ready(fake, make_flags):
    fake.fail()
    client = make_flags()
    with pytest.raises(FlagsNotReady) as caught:
        client.wait_ready(0.1, strict=True)
    assert caught.value.code == "LFS003"
    assert str(caught.value).splitlines()[-1].startswith("fix:")


def test_flag_read_with_flagsmith_unreachable_takes_under_200_ms(fake, make_flags):
    fake.slow(0.6)
    client = make_flags()
    started = time.perf_counter()
    config = client.run_config("user-1")
    assert time.perf_counter() - started < 0.2
    assert config.source == "fallback"


def test_reads_use_the_fallback_until_the_first_fetch_lands(fake, make_flags):
    fake.set("llm_model", "smart")
    fake.slow(0.2)
    client = make_flags()
    assert client.run_config().model == "fast"
    assert client.wait_ready(2)
    assert client.run_config().model == "smart"


def test_background_thread_picks_up_changes_every_refresh_interval(fake, make_flags):
    client = make_flags(refresh_interval=0.02)
    client.wait_ready(2)
    fake.set("llm_model", "smart")
    assert wait_for(lambda: client.run_config().model == "smart")


def test_http_401_logs_lfs004(fake, make_flags, logs):
    fake.fail(status=401)
    make_flags().wait_ready(0.1)
    (warning,) = warnings_with(logs, "LFS004")
    assert "401" in warning.getMessage()


def test_http_403_logs_lfs004(fake, make_flags, logs):
    fake.fail(status=403)
    make_flags().wait_ready(0.1)
    assert len(warnings_with(logs, "LFS004")) == 1


def test_no_refresh_for_three_intervals_logs_lfs021_once(fake, make_flags, logs, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(core, "_now", lambda: clock[0])
    client = make_flags(refresh_interval=10)
    assert client.wait_ready(2)
    fake.fail()
    clock[0] += 29
    client._refresh()
    assert not warnings_with(logs, "LFS021")
    clock[0] += 2
    client._refresh()
    client.run_config()
    assert len(warnings_with(logs, "LFS021")) == 1


def test_status_reports_the_exact_keys_and_never_a_key(flags):
    status = flags.status()
    assert set(status) == {
        "ready",
        "source",
        "last_refresh_age_s",
        "missing_flags",
        "sdk_version",
    }
    assert status["source"] == "network"
    assert status["last_refresh_age_s"] >= 0
    assert "ser." not in str(status)


def test_flush_and_close_are_safe_to_call_twice(flags):
    thread = flags._thread
    flags.flush()
    flags.close()
    flags.close()
    assert not thread.is_alive()


def test_close_stops_the_refresh_thread(fake, make_flags):
    client = make_flags(refresh_interval=0.01)
    client.wait_ready(2)
    thread = client._thread
    client.close()
    assert not thread.is_alive()


def test_a_forked_child_starts_its_own_thread_and_keeps_the_last_flags(
    fake, make_flags, monkeypatch
):
    client = make_flags()
    client.wait_ready(2)
    parent_thread = client._thread
    monkeypatch.setattr(os, "getpid", lambda: os.getppid() + 12345)
    config = client.run_config()
    assert config.model == "fast"
    assert client._thread is not parent_thread
    assert client.status()["ready"] is True


@pytest.mark.parametrize(
    "host",
    [
        "localhost",
        "127.0.0.1",
        "::1",
        "10.1.2.3",
        "192.168.0.5",
        "flagsmith",
        "api.localhost",
        "box.local",
        "x.test",
        "svc.internal",
    ],
)
def test_local_hosts_are_recognised(host):
    assert _is_local_host(host) is True


@pytest.mark.parametrize("host", ["flagsmith.example.com", "8.8.8.8", "api.flagsmith.com"])
def test_remote_hosts_are_not_local(host):
    assert _is_local_host(host) is False


def test_plain_http_to_a_remote_host_logs_lfs005_once(make_flags, logs):
    make_flags(api_url="http://flagsmith.example.com/api/v1/")
    assert len(warnings_with(logs, "LFS005")) == 1


@pytest.mark.parametrize(
    "url", ["https://flagsmith.example.com/api/v1/", "http://localhost:8000/api/v1/"]
)
def test_https_or_local_http_logs_no_lfs005(make_flags, logs, url):
    make_flags(api_url=url)
    assert warnings_with(logs, "LFS005") == []


def test_two_tools_sharing_one_flag_log_lfs014_once_naming_both(make_flags, logs):
    make_flags().expect_tools(["web-search", "Web_Search", "other"])
    (warning,) = warnings_with(logs, "LFS014")
    assert "web-search" in warning.getMessage()
    assert "Web_Search" in warning.getMessage()
    assert "other" not in warning.getMessage()


def test_distinct_tool_flags_log_no_lfs014(make_flags, logs):
    make_flags().expect_tools(["a", "b"])
    assert warnings_with(logs, "LFS014") == []
