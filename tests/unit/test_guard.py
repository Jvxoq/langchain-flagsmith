import pytest
from conftest import warnings_with

from langchain_flagsmith import Catalog, Fixed, guard


class ModelError(Exception):
    def __init__(self, status_code):
        super().__init__(f"http {status_code}")
        self.status_code = status_code


def failing_then_ok(status, calls):
    def call(ref):
        calls.append(ref)
        if ref == "smart":
            raise ModelError(status)
        return f"ok:{ref}"

    return call


@pytest.fixture
def config(flags, fake):
    fake.set("llm_model", "smart")
    flags._refresh()
    return flags.run_config()


@pytest.mark.parametrize("status", [404, 401, 403])
def test_model_error_retries_once_on_the_fallback_and_logs_lfs020(flags, config, logs, status):
    calls = []
    assert flags.guarded(config, failing_then_ok(status, calls)) == "ok:fast"
    assert calls == ["smart", "fast"]
    (warning,) = warnings_with(logs, "LFS020")
    assert "catalog entry" in warning.fix


@pytest.mark.parametrize("status", [400, 429, 500])
def test_other_errors_pass_through_without_a_retry(flags, config, status):
    calls = []
    with pytest.raises(ModelError):
        flags.guarded(config, failing_then_ok(status, calls))
    assert calls == ["smart"]


def test_entry_with_no_fallback_never_retries(fake, make_flags):
    catalog = Catalog("fast", [Fixed("fast", lambda: 1), Fixed("smart", lambda: 2, fallback=None)])
    fake.set("llm_model", "smart")
    client = make_flags(catalog=catalog)
    assert client.wait_ready(2)
    calls = []
    with pytest.raises(ModelError):
        client.guarded(client.run_config(), failing_then_ok(404, calls))
    assert calls == ["smart"]


def test_second_failure_on_the_fallback_propagates(flags, config):
    calls = []

    def call(ref):
        calls.append(ref)
        raise ModelError(404)

    with pytest.raises(ModelError):
        flags.guarded(config, call)
    assert calls == ["smart", "fast"]


async def test_async_guard_retries_once_on_the_fallback(flags, config, logs):
    calls = []

    async def call(ref):
        calls.append(ref)
        if ref == "smart":
            raise ModelError(404)
        return f"ok:{ref}"

    assert await flags.aguarded(config, call) == "ok:fast"
    assert calls == ["smart", "fast"]
    assert warnings_with(logs, "LFS020")


async def test_async_guard_passes_other_errors_through(flags, config):
    async def call(ref):
        raise ModelError(429)

    with pytest.raises(ModelError):
        await flags.aguarded(config, call)


def test_entry_can_name_its_own_model_errors(fake, make_flags):
    class Quota(Exception):
        pass

    catalog = Catalog(
        "fast",
        [
            Fixed("fast", lambda: 1),
            Fixed("smart", lambda: 2, is_model_error=lambda exc: isinstance(exc, Quota)),
        ],
    )
    fake.set("llm_model", "smart")
    client = make_flags(catalog=catalog)
    assert client.wait_ready(2)

    def call(ref):
        if ref == "smart":
            raise Quota()
        return ref

    assert client.guarded(client.run_config(), call) == "fast"


def test_status_code_is_read_by_duck_typing():
    assert guard.is_model_error(ModelError(404))
    assert not guard.is_model_error(ValueError("x"))


def test_a_saved_ref_the_catalog_no_longer_has_runs_without_a_retry(flags, config):
    from dataclasses import replace

    stale = replace(config, model="gone")  # e.g. a checkpointed run from an older deploy
    calls = []
    assert flags.guarded(stale, lambda ref: calls.append(ref) or "ok") == "ok"
    assert calls == ["gone"]
