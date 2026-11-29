"""Seed Flagsmith for the starter. Safe to run twice.

Run in compose (the `seed` service) or from the host:
    uv run --with requests python starter/seed.py
Base URL comes from FLAGSMITH_URL (default http://localhost:8000).
Set WEBHOOK_BASE_URL to send webhooks to one remote app instead of the two local agents.
Exit codes: 0 done, 1 unexpected (trace path printed), 2 missing service or key (with a fix: line).
The server key is never printed.
"""

from __future__ import annotations

import os
import pathlib
import secrets
import sys
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import contextlib

from flagsmith_api import Api, FlagsmithApiError  # noqa: E402

ROOT = pathlib.Path(
    os.environ.get("STARTER_ROOT") or pathlib.Path(__file__).resolve().parent.parent
)
STATE = ROOT / ".flagsmith"
BASE = os.environ.get("FLAGSMITH_URL", "http://localhost:8000").rstrip("/")
EMAIL = "admin@example.com"
# Flagsmith rejects a host with no dot ("Enter a valid URL"), so the agents get a
# network alias with a dot in docker-compose.yml: agent.internal and graph-agent.internal.
WEBHOOK_URLS = [
    "http://agent.internal:8080/flagsmith/webhook",
    "http://graph-agent.internal:8081/flagsmith/webhook",
]


def webhook_urls() -> list[str]:
    """Webhook targets. WEBHOOK_BASE_URL (e.g. https://agent.example.com) points them at one app."""
    base = os.environ.get("WEBHOOK_BASE_URL", "").strip().rstrip("/")
    return [f"{base}/flagsmith/webhook"] if base else list(WEBHOOK_URLS)


DEFAULT_PROMPT = (
    "You are a helpful assistant for a team that uses Flagsmith. "
    "Answer in a few clear sentences. Use a tool when it helps."
)
CONCISE_PROMPT = (
    "You are a helpful assistant for a team that uses Flagsmith. "
    "Answer in one or two short sentences. Use a tool only when you must."
)
# B14 metrics: name, event, aggregation, direction
METRICS = [
    ("llm_tokens", "llm_tokens", "sum", "down"),
    ("llm_latency_ms", "llm_latency_ms", "mean", "down"),
    ("llm_error", "llm_error", "occurrence", "down"),
    ("llm_feedback", "llm_feedback", "mean", "up"),
]
EXPERIMENT = "concise-prompt"
# name, value (None = plain on/off flag), variants
FLAGS = [
    ("agent_enabled", None, None),
    ("llm_model", "fast", None),
    ("llm_params", "{}", None),
    ("system_prompt", DEFAULT_PROMPT, [("concise", CONCISE_PROMPT, 0)]),
    ("tool_search_docs", "on", None),
    ("tool_get_time", "on", None),
    ("gateway_ready", None, None),
]


def write_private(path: pathlib.Path, text: str) -> None:
    """Write a secrets file that is mode 600 from the moment it exists."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.chmod(path, 0o600)  # an older file may still have a looser mode
    with os.fdopen(fd, "w") as handle:
        handle.write(text)


def hand_back() -> None:
    """Give the files this job wrote to the repo's owner.

    On Linux the seed container runs as root, so its files are root-owned. docker compose
    reads .flagsmith/keys.env on the host as the user, and a root-owned 0600 file breaks it.
    """
    owner = ROOT.stat()
    for path in [STATE, *STATE.rglob("*"), ROOT / "flagsmith_flags.txt"]:
        with contextlib.suppress(OSError):
            os.chown(path, owner.st_uid, owner.st_gid)


def read_env_file(path: pathlib.Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                out[k.strip()] = v.strip()
    return out


def model_line() -> str:
    env = {**read_env_file(ROOT / ".env"), **{k: v for k, v in os.environ.items() if v}}
    if env.get("OPENAI_API_KEY"):
        return "openai gpt-5-mini / gpt-5"
    if env.get("ANTHROPIC_API_KEY"):
        return "anthropic claude-haiku-5-5 / claude-sonnet-5-5"
    return "echo model (no key in .env)"


def fail(code: int, what: str, fix: str) -> None:
    print(f"{what}\nfix: {fix}", file=sys.stderr)
    sys.exit(code)


def main() -> None:
    STATE.mkdir(exist_ok=True)
    old = read_env_file(STATE / "keys.env")
    (STATE / "READY.txt").unlink(missing_ok=True)  # written last, so a half run is never "ready"

    api = Api(BASE)
    try:
        api.wait_healthy(120)
    except FlagsmithApiError:
        fail(
            2,
            f"Flagsmith did not answer at {BASE}/health within 120s (LFS-S01)",
            "run docker compose up -d flagsmith (or set FLAGSMITH_URL), then rerun starter/seed.py",
        )

    # 1-2. admin, org, project, env
    password = old.get("FLAGSMITH_ADMIN_PASSWORD") or secrets.token_urlsafe(12) + "Aa1"
    if not old.get("FLAGSMITH_ADMIN_PASSWORD"):  # save it first, so a half run can be rerun
        write_private(STATE / "keys.env", f"FLAGSMITH_ADMIN_PASSWORD={password}\n")
        old["FLAGSMITH_ADMIN_PASSWORD"] = password
    try:
        api.sign_up_or_login(EMAIL, password)
    except FlagsmithApiError as err:
        fail(
            2,
            f"cannot sign in as {EMAIL} ({err})",
            "if this is a fresh database, delete .flagsmith/keys.env and rerun; "
            "locally you can also run docker compose down -v",
        )
    org = api.get_or_create_org("Agent Org")
    proj = api.get_or_create_project(org["id"], "agent-demo")
    env = api.get_or_create_env(proj["id"], "Development")
    ek, pid = env["api_key"], proj["id"]

    # 3. flags with the permanent `agent` tag (the API does not enforce it, see spike S0.5)
    tag = api.get_or_create_tag(pid, "agent", permanent=True)
    F = {}
    existing = api.list_features(pid)
    for name, value, variants in FLAGS:
        F[name] = api.get_or_create_feature(
            pid,
            name,
            value=value,
            enabled=True,
            tags=[tag["id"]],
            variants=variants,
            existing=existing,
        )
    (ROOT / "flagsmith_flags.txt").write_text("".join(f"{n}\n" for n, _, _ in FLAGS))

    # 4. segment `beta` and its override. Create it BEFORE the prerequisite (S0.6).
    seg = api.get_or_create_segment(pid, "beta", "role", "beta")
    rows = api.list_feature_segments(env["id"], F["llm_model"]["id"])
    if not any(r["segment"] == seg["id"] for r in rows):
        api.set_segment_override(ek, F["llm_model"]["id"], seg["id"], value="smart", priority=1)

    # 5. llm_model depends on gateway_ready (the beta override adds no system segment row,
    # so the rows from step 4 are enough)
    if not any(r.get("is_system_segment") for r in rows):
        api.add_prerequisite(ek, F["llm_model"]["id"], F["gateway_ready"]["id"])

    # 6. one webhook per agent, one shared random secret
    secret = old.get("FLAGSMITH_WEBHOOK_SECRET") or secrets.token_hex(16)
    urls = webhook_urls()
    hooks = api.list_webhooks(ek)
    for url in urls:
        api.get_or_create_webhook(ek, url, secret, existing=hooks)

    # Experiments store events in the Flagsmith database (spike S0.2)
    api.enable_flagsmith_database_warehouse(ek)

    # Experiment parts (T5.3): the B14 metrics and one draft experiment on system_prompt
    known_metrics = api.list_metrics(ek)
    metrics = {
        name: api.create_metric(
            ek, name, event, aggregation=agg, direction=direction, existing=known_metrics
        )
        for name, event, agg, direction in METRICS
    }
    prompt = F["system_prompt"]
    options = {o["key"]: o["id"] for o in prompt["multivariate_options"]}
    api.create_experiment(
        ek,
        prompt["id"],
        EXPERIMENT,
        "A shorter system prompt cuts tokens and keeps the feedback score.",
        metrics["llm_tokens"]["id"],
        DEFAULT_PROMPT,
        [(options["concise"], 0)],
    )

    # 7. keys, then READY last
    skey = old.get("FLAGSMITH_SERVER_KEY")
    if not (skey and api.server_key_works(skey)):
        skey = api.get_or_create_server_key(ek)
    keys = STATE / "keys.env"
    write_private(
        keys,
        "\n".join(
            [
                f"FLAGSMITH_SERVER_KEY={skey}",
                f"FLAGSMITH_WEBHOOK_SECRET={secret}",
                f"FLAGSMITH_ADMIN_TOKEN={api.token}",
                f"FLAGSMITH_ADMIN_EMAIL={EMAIL}",
                f"FLAGSMITH_ADMIN_PASSWORD={password}",
                f"FLAGSMITH_ENV_KEY={ek}",
                "",
            ]
        ),
    )
    (STATE / "cache").mkdir(exist_ok=True)
    lines = [
        "Flagsmith is ready.",
        f"  Dashboard:  {BASE}   login: {EMAIL}, password in .flagsmith/keys.env",
    ]
    remote = bool(os.environ.get("WEBHOOK_BASE_URL", "").strip())
    if remote:
        lines.append("  Webhooks:   " + ", ".join(urls))
        lines.append(f"  Model:      {model_line()}")
    else:
        lines.append(
            "  Agents:     http://localhost:8080 (create_agent), http://localhost:8081 (LangGraph)"
        )
        lines.append(f"  Model:      {model_line()}")
        lines.append(
            '  Try it:     curl -s localhost:8080/ask --data-urlencode "q=What can you do?"'
        )
    lines.append("  Flip it:    python starter/flip.py llm_model smart     (or use the dashboard)")
    (STATE / "READY.txt").write_text("\n".join(lines) + "\n")
    hand_back()
    print(
        f"seed ok: {len(FLAGS)} flags, segment beta, {len(urls)} webhooks, "
        f"{len(METRICS)} metrics, draft experiment {EXPERIMENT}, keys in {keys}"
    )


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        log = STATE / "seed-error.log"
        try:
            STATE.mkdir(exist_ok=True)
            trace = traceback.format_exc()
            key = os.environ.get("FLAGSMITH_SERVER_KEY")
            log.write_text(trace.replace(key, "ser.****") if key else trace)
            hand_back()
        except OSError:
            pass
        print(f"seed failed (unexpected). Trace: {log}", file=sys.stderr)
        sys.exit(1)
