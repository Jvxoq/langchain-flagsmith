import importlib.util
import pathlib

SEED = pathlib.Path(__file__).resolve().parents[2] / "starter" / "seed.py"


def load_seed():
    spec = importlib.util.spec_from_file_location("seed_under_test", SEED)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_webhooks_are_the_two_local_agents(monkeypatch):
    monkeypatch.delenv("WEBHOOK_BASE_URL", raising=False)
    assert load_seed().webhook_urls() == [
        "http://agent.internal:8080/flagsmith/webhook",
        "http://graph-agent.internal:8081/flagsmith/webhook",
    ]


def test_base_url_gives_one_remote_webhook_without_double_slash(monkeypatch):
    monkeypatch.setenv("WEBHOOK_BASE_URL", "https://agent.example.com/")
    assert load_seed().webhook_urls() == ["https://agent.example.com/flagsmith/webhook"]


def test_blank_base_url_keeps_the_default(monkeypatch):
    monkeypatch.setenv("WEBHOOK_BASE_URL", "  ")
    assert len(load_seed().webhook_urls()) == 2
