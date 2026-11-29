import json
import os
import stat

import pytest
from conftest import warnings_with

from langchain_flagsmith import lkg


def test_document_is_written_after_each_good_fetch_and_read_back(fake, make_flags, tmp_path):
    path = tmp_path / "state" / "env.json"
    client = make_flags(lkg_path=path)
    client.wait_ready(2)
    assert lkg.read(path, client._lkg_secret)["api_key"] == "fake-environment"


@pytest.mark.skipif(os.name == "nt", reason="Windows has no POSIX file modes")
def test_restart_file_has_mode_600(fake, make_flags, tmp_path):
    path = tmp_path / "env.json"
    make_flags(lkg_path=path).wait_ready(2)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_write_leaves_no_temp_file_behind(tmp_path):
    lkg.write(tmp_path / "env.json", {"a": 1})
    assert [p.name for p in tmp_path.iterdir()] == ["env.json"]


def test_start_reads_the_file_until_the_network_answers(fake, make_flags, tmp_path):
    path = tmp_path / "env.json"
    fake.set("tool_get_time", "off")
    make_flags(lkg_path=path).wait_ready(2)

    fake.set("tool_get_time", "on")
    fake.fail()
    restarted = make_flags(lkg_path=path)
    assert restarted.run_config().tools["get_time"] is False
    assert restarted.status()["source"] == "lkg"
    assert restarted.status()["ready"] is False


def test_wait_ready_ignores_the_file(fake, make_flags, tmp_path):
    path = tmp_path / "env.json"
    make_flags(lkg_path=path).wait_ready(2)
    fake.fail()
    assert make_flags(lkg_path=path).wait_ready(0.1) is False


def test_network_fetch_replaces_the_file_source(fake, make_flags, tmp_path):
    path = tmp_path / "env.json"
    make_flags(lkg_path=path).wait_ready(2)
    client = make_flags(lkg_path=path)
    assert client.wait_ready(2)
    assert client.status()["source"] == "network"


def test_unwritable_folder_logs_lfs031_and_flags_still_work(fake, make_flags, tmp_path, logs):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    client = make_flags(lkg_path=blocker / "env.json")
    assert client.wait_ready(2)
    assert client.run_config().model == "fast"
    (warning,) = warnings_with(logs, "LFS031")
    assert "lkg_path=None" in warning.fix


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="needs POSIX owners")
def test_file_owned_by_another_user_is_ignored(tmp_path, monkeypatch):
    path = tmp_path / "env.json"
    lkg.write(path, {"a": 1})
    monkeypatch.setattr(os, "getuid", lambda: os.stat(path).st_uid + 1)
    assert lkg.read(path) is None


def test_corrupt_file_is_ignored(tmp_path):
    path = tmp_path / "env.json"
    path.write_text("{not json")
    assert lkg.read(path) is None
    assert lkg.read(tmp_path / "missing.json") is None


def test_default_path_uses_xdg_cache_home_and_hides_the_key(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    path = lkg.default_path("ser.secretsecret")
    assert path.parent == tmp_path / "langchain-flagsmith"
    assert len(path.stem) == 12
    assert "secret" not in str(path)


def test_default_path_falls_back_to_home_cache(monkeypatch, tmp_path):
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(lkg.Path, "home", classmethod(lambda cls: tmp_path))
    assert lkg.default_path("ser.x").parent == tmp_path / ".cache" / "langchain-flagsmith"


def test_read_works_where_the_platform_has_no_getuid(tmp_path, monkeypatch):
    path = tmp_path / "env.json"
    lkg.write(path, {"a": 1})
    monkeypatch.delattr(lkg.os, "getuid", raising=False)
    assert lkg.read(path) == {"a": 1}


def test_restart_file_is_used_where_the_platform_has_no_getuid(
    fake, make_flags, tmp_path, monkeypatch
):
    path = tmp_path / "env.json"
    fake.set("tool_get_time", "off")
    client = make_flags(lkg_path=path)
    client.wait_ready(2)
    fake.fail()
    monkeypatch.delattr(lkg.os, "getuid", raising=False)
    config = make_flags(lkg_path=path).run_config()
    assert config.source == "lkg"
    assert config.tools["get_time"] is False


def test_file_over_the_size_cap_is_ignored(tmp_path, monkeypatch):
    path = tmp_path / "env.json"
    lkg.write(path, {"a": 1})
    monkeypatch.setattr(lkg, "MAX_BYTES", path.stat().st_size - 1)
    assert lkg.read(path) is None


def test_changed_document_fails_the_checksum(tmp_path):
    path = tmp_path / "env.json"
    lkg.write(path, {"a": 1}, "secret")
    envelope = json.loads(path.read_text())
    envelope["document"]["a"] = 2
    path.write_text(json.dumps(envelope))
    assert lkg.read(path, "secret") is None


def test_file_rewritten_with_a_recomputed_plain_checksum_fails_the_hmac(tmp_path):
    path = tmp_path / "env.json"
    lkg.write(path, {"a": 1})  # no secret: a plain hash anyone can compute
    assert lkg.read(path, "secret") is None


def test_file_read_with_the_wrong_secret_is_ignored(tmp_path):
    path = tmp_path / "env.json"
    lkg.write(path, {"a": 1}, "right")
    assert lkg.read(path, "right") == {"a": 1}
    assert lkg.read(path, "wrong") is None


def test_deeply_nested_json_is_ignored_not_a_crash(tmp_path):
    path = tmp_path / "env.json"
    path.write_text("[" * 100000)
    assert lkg.read(path) is None


def test_old_flat_file_without_an_envelope_is_ignored(tmp_path):
    path = tmp_path / "env.json"
    path.write_text(json.dumps({"api_key": "x"}))
    assert lkg.read(path) is None
