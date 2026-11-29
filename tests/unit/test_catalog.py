import threading

import pytest

from langchain_flagsmith import Catalog, Fixed, Open
from langchain_flagsmith.catalog import CACHE_MAX, BadRef, BuildFailed
from langchain_flagsmith.errors import ConfigError


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_fixed_entry_builds_its_model():
    catalog = Catalog("smart", [Fixed("smart", lambda: "claude")])
    assert catalog.build("smart") == "claude"


def test_open_entry_passes_the_model_name_to_its_builder():
    catalog = Catalog(
        "fast",
        [
            Fixed("fast", lambda: "f"),
            Open("gateway", lambda name: f"gw:{name}", models=["gpt-5.1"]),
        ],
    )
    assert catalog.build("gateway:gpt-5.1") == "gw:gpt-5.1"
    assert catalog.resolve("gateway:gpt-5.1")[1] == "gpt-5.1"


def test_model_name_not_on_the_models_list_is_a_bad_ref():
    catalog = Catalog(
        "fast", [Fixed("fast", lambda: "f"), Open("gateway", lambda n: n, models=["gpt-5.1"])]
    )
    with pytest.raises(BadRef, match="not on the model list"):
        catalog.build("gateway:gpt-oss")


@pytest.mark.parametrize("ref", ["missing", "fast:extra", "gateway", "gateway:"])
def test_refs_that_name_no_usable_entry_are_bad(ref):
    catalog = Catalog(
        "fast", [Fixed("fast", lambda: "f"), Open("gateway", lambda n: n, models=["m"])]
    )
    with pytest.raises(BadRef):
        catalog.resolve(ref)


def test_builder_that_raises_is_reported_and_not_retried_for_60_seconds():
    clock, calls = Clock(), []

    def broken():
        calls.append(1)
        raise RuntimeError("no key")

    catalog = Catalog("fast", [Fixed("fast", broken)], clock=clock)
    for _ in range(3):
        with pytest.raises(BuildFailed) as caught:
            catalog.build("fast")
    assert caught.value.cause == "RuntimeError: no key"
    assert len(calls) == 1
    clock.now = 61
    with pytest.raises(BuildFailed):
        catalog.build("fast")
    assert len(calls) == 2


def test_built_model_is_cached_for_ten_minutes():
    clock, calls = Clock(), []
    catalog = Catalog("fast", [Fixed("fast", lambda: calls.append(1) or object())], clock=clock)
    first = catalog.build("fast")
    clock.now = 599
    assert catalog.build("fast") is first
    clock.now = 601
    assert catalog.build("fast") is not first
    assert len(calls) == 2


def test_cache_ttl_is_set_per_entry():
    clock, calls = Clock(), []
    catalog = Catalog("fast", [Fixed("fast", lambda: calls.append(1), cache_ttl=5)], clock=clock)
    catalog.build("fast")
    clock.now = 6
    catalog.build("fast")
    assert len(calls) == 2


def test_cache_holds_at_most_64_models_and_drops_the_oldest():
    calls = []
    models = [f"m{number}" for number in range(CACHE_MAX + 1)]
    catalog = Catalog(
        "fast",
        [Fixed("fast", lambda: "f"), Open("gw", lambda n: calls.append(n) or n, models=models)],
    )
    for number in range(CACHE_MAX + 1):
        catalog.build(f"gw:m{number}")
    catalog.build("gw:m64")
    assert len(calls) == CACHE_MAX + 1
    catalog.build("gw:m0")
    assert len(calls) == CACHE_MAX + 2


def test_fallback_is_the_catalog_default_unless_the_entry_sets_it():
    catalog = Catalog(
        "fast",
        [
            Fixed("fast", lambda: "f"),
            Fixed("smart", lambda: "s"),
            Fixed("eu", lambda: "e", fallback=None),
            Fixed("pro", lambda: "p", fallback="smart"),
        ],
    )
    assert catalog.fallback_ref("smart") == "fast"
    assert catalog.fallback_ref("eu") is None
    assert catalog.fallback_ref("pro") == "smart"
    assert catalog.fallback_ref("fast") is None


@pytest.mark.parametrize(
    "default, entries",
    [
        ("nope", [Fixed("fast", lambda: 1)]),
        ("gw", [Open("gw", lambda n: n, models=["m"])]),
        ("fast", [Fixed("fast", lambda: 1), Open("gw", lambda n: n)]),
        ("fast", [Fixed("fast", lambda: 1), Open("gw", lambda n: n, models=[])]),
        ("fast", [Fixed("fast", lambda: 1), Fixed("fast", lambda: 2)]),
        ("fast", [Fixed("fast", lambda: 1), Fixed("a:b", lambda: 2)]),
    ],
)
def test_bad_catalog_raises_a_config_error(default, entries):
    with pytest.raises(ConfigError):
        Catalog(default, entries)


def test_failure_cause_is_masked_and_one_line():
    def broken():
        raise RuntimeError("bad key sk-ant-abcdefghijklmnop1234 and ser.abcdef123456")

    catalog = Catalog("fast", [Fixed("fast", broken)])
    with pytest.raises(BuildFailed) as caught:
        catalog.build("fast")
    assert caught.value.cause == "RuntimeError: bad key sk-**** and ser.****"
    assert caught.value.cause_name is None


def test_failure_names_the_missing_module_on_import_error():
    def broken():
        raise ImportError("no module", name="langchain_openai")

    catalog = Catalog("fast", [Fixed("fast", broken)])
    with pytest.raises(BuildFailed) as caught:
        catalog.build("fast")
    assert caught.value.cause_name == "langchain_openai"


def test_threads_that_miss_the_cache_together_call_the_builder_once():
    calls = []
    start = threading.Barrier(16)

    def slow_builder():
        calls.append(1)
        threading.Event().wait(0.05)
        return object()

    catalog = Catalog("fast", [Fixed("fast", slow_builder)])
    built = []

    def worker():
        start.wait()
        built.append(catalog.build("fast"))

    threads = [threading.Thread(target=worker) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(calls) == 1
    assert len(built) == 16
    assert all(model is built[0] for model in built)
