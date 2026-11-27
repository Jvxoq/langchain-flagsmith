from langchain_flagsmith.experiments import DEDUPE_MAX, Experiments, events_url
from langchain_flagsmith.runconfig import RunConfig


class Client:
    def __init__(self):
        self.exposures, self.events, self.flushed, self.closed = [], [], 0, 0

    def track_exposure_event(self, flag, identifier, value, traits, metadata):
        self.exposures.append((flag, identifier, value, metadata))

    def track_event(self, event, identifier, value, traits=None, metadata=None):
        self.events.append((event, identifier, value))

    def flush_events(self):
        self.flushed += 1

    def close(self):
        self.closed += 1


def config(*, enabled=True, experiment_id=7, fallbacks=()):
    variants = {
        "system_prompt": {"variant": "concise", "value": "x", "experiment_id": experiment_id}
    }
    return RunConfig(None, {}, "x", {}, enabled, variants, "live", list(fallbacks))


def make(**kw):
    client = Client()
    return client, Experiments(client, **kw)


def test_exposure_then_metrics_for_enrolled_run():
    client, exp = make()
    assert exp.after_model_call("r1", "u1", None, config(), tokens=50, latency_ms=12.34)
    assert client.exposures == [("system_prompt", "u1", "concise", {"experiment_id": 7})]
    assert client.events == [("llm_tokens", "u1", 50), ("llm_latency_ms", "u1", 12.3)]


def test_second_call_in_run_sends_metrics_not_second_exposure():
    client, exp = make()
    exp.after_model_call("r1", "u1", None, config(), tokens=5)
    exp.after_model_call("r1", "u1", None, config(), tokens=7)
    assert len(client.exposures) == 1
    assert [e[2] for e in client.events] == [5, 7]


def test_same_user_next_run_does_not_repeat_exposure_but_keeps_metrics():
    client, exp = make()
    exp.after_model_call("r1", "u1", None, config(), tokens=5)
    exp.after_model_call("r2", "u1", None, config(), tokens=6)
    assert len(client.exposures) == 1
    assert len(client.events) == 2


def test_nothing_sent_when_not_eligible():
    client, exp = make()
    for cfg, kw in [
        (config(enabled=False), {}),
        (config(experiment_id=None), {}),
        (config(fallbacks=["system_prompt"]), {}),
        (config(), {"guard_fell_back": True}),
        (config(), {"error": True}),
    ]:
        assert not exp.after_model_call("r", "u1", None, cfg, tokens=5, **kw)
    assert not exp.after_model_call("r", None, None, config(), tokens=5)
    assert client.exposures == [] and client.events == []


def test_error_after_exposure_sends_llm_error():
    client, exp = make()
    exp.after_model_call("r1", "u1", None, config(), tokens=5)
    exp.after_model_call("r1", "u1", None, config(), error=True)
    assert client.events[-1] == ("llm_error", "u1", 1)


def test_auto_metrics_off_keeps_exposure_only():
    client, exp = make(auto_metrics=False)
    exp.after_model_call("r1", "u1", None, config(), tokens=5)
    assert len(client.exposures) == 1 and client.events == []


def test_feedback_and_close_flush():
    client, exp = make()
    exp.track_feedback("u1", 1)
    exp.close()
    assert client.events == [("llm_feedback", "u1", 1)]
    assert client.closed == 1


def test_sdk_failure_never_raises():
    client, exp = make()

    def boom(*a, **k):
        raise RuntimeError("down")

    client.track_exposure_event = client.track_event = client.close = boom
    assert exp.after_model_call("r1", "u1", None, config(), tokens=5)
    exp.track_feedback("u1", 1)
    exp.close()


def test_dedupe_set_is_capped():
    _, exp = make()
    for i in range(DEDUPE_MAX + 50):
        exp.after_model_call(f"r{i}", f"u{i}", None, config(), tokens=1)
    assert len(exp._sent) == DEDUPE_MAX
    assert len(exp._runs) == DEDUPE_MAX


def test_events_url_ends_with_api():
    assert events_url("http://h:8000/api/v1/") == "http://h:8000/api/"
    assert events_url("http://h:8000") == "http://h:8000/api/"
    assert (
        events_url("https://edge.api.flagsmith.com/api/v1/")
        == "https://edge.api.flagsmith.com/api/"
    )
