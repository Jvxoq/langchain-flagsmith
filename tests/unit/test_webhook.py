import pytest
from conftest import wait_for, warnings_with
from flagsmith.webhooks import generate_signature

from langchain_flagsmith import webhook

BODY = b'{"event": "flag_updated"}'
SECRET = "hook-secret"


def sign(body=BODY, secret=SECRET):
    return generate_signature(body.decode(), secret)


def test_signature_made_with_the_secret_is_valid():
    assert webhook.is_valid(BODY, sign(), SECRET)


@pytest.mark.parametrize("signature", [None, "", "abc", "café"])
def test_wrong_or_odd_signature_is_invalid(signature):
    assert not webhook.is_valid(BODY, signature, SECRET)


def test_no_secret_means_every_call_is_invalid():
    assert not webhook.is_valid(BODY, sign(), None)


def test_good_webhook_triggers_a_refresh_even_with_a_long_interval(fake, make_flags):
    client = make_flags(webhook_secret=SECRET, refresh_interval=300)
    assert client.wait_ready(2)
    before = fake.fetches
    fake.set("llm_model", "smart")
    assert client.handle_webhook(BODY, sign())
    assert wait_for(lambda: client.run_config().model == "smart")
    assert fake.fetches > before


def test_bad_signature_is_refused_logged_and_does_not_refresh(fake, make_flags, logs):
    client = make_flags(webhook_secret=SECRET, refresh_interval=300)
    assert client.wait_ready(2)
    before = fake.fetches
    assert client.handle_webhook(BODY, sign(secret="other")) is False
    assert client.handle_webhook(BODY, "café") is False
    assert fake.fetches == before
    (warning,) = warnings_with(logs, "LFS030")
    assert "webhook_secret" in warning.fix


def test_webhook_without_a_configured_secret_is_refused(fake, make_flags):
    client = make_flags()
    assert client.handle_webhook(BODY, sign()) is False


def test_webhook_without_a_secret_says_the_secret_is_missing(fake, make_flags, logs):
    client = make_flags()
    client.handle_webhook(BODY, sign())
    (warning,) = warnings_with(logs, "LFS030")
    assert "no webhook_secret" in warning.getMessage()


def test_body_changed_after_signing_is_refused_and_logged(fake, make_flags, logs):
    client = make_flags(webhook_secret=SECRET, refresh_interval=300)
    assert client.wait_ready(2)
    before = fake.fetches
    signature = sign()
    assert client.handle_webhook(BODY + b" ", signature) is False
    assert fake.fetches == before
    assert len(warnings_with(logs, "LFS030")) == 1
