from conftest import wait_for

from langchain_flagsmith.usage import UsageCounter


def test_background_thread_sends_counts_on_its_interval():
    sent = []
    counter = UsageCounter(sent.append, interval=0.01)
    counter.start()
    counter.record(["llm_model", "system_prompt"])
    counter.record(["llm_model"])
    assert wait_for(lambda: sent)
    counter.close()
    assert sent[0] == {"llm_model": 2, "system_prompt": 1}


def test_counts_that_fail_to_send_are_kept_for_the_next_try():
    attempts = []

    def send(counts):
        attempts.append(counts)
        if len(attempts) == 1:
            raise OSError("down")

    counter = UsageCounter(send, interval=60)
    counter.record(["a"])
    counter.flush()
    counter.flush()
    assert attempts == [{"a": 1}, {"a": 1}]


def test_empty_buffer_sends_nothing():
    sent = []
    UsageCounter(sent.append, interval=60).flush()
    assert sent == []


def test_close_sends_what_is_left():
    sent = []
    counter = UsageCounter(sent.append, interval=60)
    counter.start()
    counter.record(["a"])
    counter.close()
    assert sent == [{"a": 1}]


def test_run_config_makes_no_transport_call(fake, flags):
    fetches, posts = fake.fetches, len(fake.usage_posts)
    for _ in range(20):
        flags.run_config("user-1")
    assert fake.fetches == fetches
    assert len(fake.usage_posts) == posts


def test_flush_sends_one_count_per_flag_per_run(fake, flags):
    flags.flush()
    fake.usage_posts.clear()
    flags.run_config("a")
    flags.run_config("b")
    flags.flush()
    (counts,) = fake.usage_posts
    assert counts["llm_model"] == 2


def test_usage_counts_off_sends_nothing(fake, make_flags):
    client = make_flags(usage_counts=False)
    assert client.wait_ready(2)
    client.run_config()
    client.flush()
    client.close()
    assert fake.usage_posts == []
