"""Simulate users for the `system_prompt` experiment (T5.4).

Hypothesis: the `concise` prompt uses fewer tokens than `default`, with no drop in quality.
Needs a running Flagsmith (starter/seed.py makes the draft experiment).
This script starts the experiment and sets the 50/50 split if they are not set yet.

    uv run python examples/simulate.py --fake --users 60
    uv run python examples/simulate.py            # real model: SIM_BASE_URL, SIM_API_KEY, SIM_MODEL

Depends on the core wiring: AgentFlags(experiments=True) must send exposures and
llm_tokens through flags.middleware(), and flags.track_feedback / flags.close must exist.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

QUESTIONS = Path(__file__).with_name("simulate_questions.jsonl")
BETA_SHARE = 0.2
MAX_WORKERS = 8
NO_KEY = "set SIM_API_KEY in .env, or rerun with --fake"


def load_env() -> None:
    """Load .env, then the starter's keys. The shell wins, then .env, then keys.env."""
    root = Path(__file__).resolve().parents[1]
    for path in (root / ".env", root / ".flagsmith" / "keys.env"):
        if not path.is_file():
            continue
        for line in path.read_text().splitlines():
            if line.lstrip().startswith("#"):
                continue
            name, sep, value = line.partition("=")
            value = value.strip()
            if value[:1] in "\"'" and value[-1:] == value[:1] and len(value) > 1:
                value = value[1:-1]
            else:
                value = re.sub(r"\s+#.*$", "", value)
            if sep and name.strip():
                os.environ.setdefault(name.strip(), value)


def ensure_experiment(name: str = "concise-prompt", pct: float = 50) -> str:
    """Start the draft experiment and set the split, unless already started. Returns one line."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "starter"))
    from flip import connect, set_experiment_split, set_split

    c = connect()
    path = f"/api/v1/environments/{c.env_key}/experiments/"
    exp = next((e for e in c.api._results(c.api._req("GET", path)) if e["name"] == name), None)
    if exp is None:
        return f"experiment {name} not found, run ./start.sh to seed it"
    started = bool(exp.get("started_at"))
    if not started:
        c.api.start_experiment(c.env_key, exp["id"])
    set_split("system_prompt", {"concise": pct}, c)
    set_experiment_split(name, {"concise": pct}, c)
    word = "already started" if started else "started"
    return f"experiment {name} {word}, split {100 - pct:g}/{pct:g}"


def load_questions() -> list[dict[str, str]]:
    return [json.loads(line) for line in QUESTIONS.read_text().splitlines() if line.strip()]


def build_model(fake: bool) -> Any:
    if fake:
        from langchain_flagsmith.testing import EchoChatModel

        return EchoChatModel()
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        base_url=os.environ.get("SIM_BASE_URL") or None,
        api_key=os.environ["SIM_API_KEY"],
        model=os.environ.get("SIM_MODEL", "deepseek-v4.1-flash"),
    )


def identify(ctx: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    configurable = ctx.get("configurable") or {}
    return configurable.get("user_id"), {"role": configurable.get("role", "user")}


def message_tokens(messages: list[Any]) -> int:
    total = 0
    for message in messages:
        usage = getattr(message, "usage_metadata", None)
        if usage:
            total += int(usage.get("total_tokens", 0))
    return total


def grade(model: Any, fake: bool, question: dict[str, str], answer: str) -> tuple[int, int]:
    """Returns (grade 1 to 5, tokens used by grading)."""
    if fake:
        return random.randint(1, 5), 0
    prompt = (
        "Grade the answer from 1 (wrong) to 5 (correct and complete) against the reference.\n"
        f"Question: {question['question']}\nReference: {question['reference']}\n"
        f"Answer: {answer}\nReply with one digit."
    )
    reply = model.invoke(prompt)
    found = re.search(r"[1-5]", str(reply.content))
    return (int(found.group()) if found else 1), message_tokens([reply])


class Sim:
    def __init__(self, flags: Any, agent: Any, model: Any, fake: bool, max_tokens: int):
        self.flags, self.agent, self.model, self.fake = flags, agent, model, fake
        self.max_tokens = max_tokens
        self.lock = threading.Lock()
        self.tokens = 0
        self.rows: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: {"tokens": [], "grades": []}
        )

    def over_cap(self) -> bool:
        with self.lock:
            return self.tokens >= self.max_tokens

    def run_user(self, number: int, question: dict[str, str]) -> bool:
        if self.over_cap():
            return False
        uid = f"u{number:04d}"
        role = "beta" if random.random() < BETA_SHARE else "user"
        traits = {"role": role}
        variant = self.flags.run_config(uid, traits).variants.get("system_prompt", {})
        name = str(variant.get("variant") or "default")
        result = self.agent.invoke(
            {"messages": [("user", question["question"])]},
            config={"configurable": {"user_id": uid, "role": role}},
        )
        messages = result["messages"]
        used = message_tokens(messages) or len(str(messages[-1].content).split())
        score, grading_tokens = grade(self.model, self.fake, question, str(messages[-1].content))
        self.flags.track_feedback(uid, 1 if score >= 4 else 0)
        with self.lock:
            self.tokens += used + grading_tokens
            self.rows[name]["tokens"].append(used)
            self.rows[name]["grades"].append(score)
        return True


def print_table(rows: dict[str, dict[str, list[float]]]) -> None:
    print(f"{'variant':<10}{'users':>7}{'tokens':>9}{'mean grade':>12}")
    for name in sorted(rows):
        tokens, grades = rows[name]["tokens"], rows[name]["grades"]
        print(f"{name:<10}{len(grades):>7}{sum(tokens):>9}{sum(grades) / len(grades):>12.2f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fake", action="store_true", help="echo model, random grades, no key")
    parser.add_argument("--users", type=int, default=200)
    args = parser.parse_args(argv)
    load_env()
    if not args.fake and not os.environ.get("SIM_API_KEY"):
        print(NO_KEY, file=sys.stderr)
        return 2
    key = os.environ.get("FLAGSMITH_SERVER_KEY")
    if not key:
        print("set FLAGSMITH_SERVER_KEY in .env (the ser. key)", file=sys.stderr)
        return 2

    try:
        print(ensure_experiment())
    except Exception as exc:
        print(
            f"could not start the experiment ({exc}). "
            "In Flagsmith, open Experiments > concise-prompt and click Start.",
            file=sys.stderr,
        )

    from langchain.agents import create_agent

    from langchain_flagsmith import AgentFlags, Catalog, Fixed
    from langchain_flagsmith.errors import FlagsNotReady

    model = build_model(args.fake)
    flags = AgentFlags(
        key,
        api_url=os.environ.get("FLAGSMITH_API_URL", "http://localhost:8000/api/v1/"),
        # Same entry names as the starter's llm_model flag, all on one model.
        catalog=Catalog(
            default="fast",
            entries=[Fixed(n, lambda: model) for n in ("fast", "smart")],
        ),
        identify=identify,
        experiments=True,
    )
    try:
        flags.wait_ready(10, strict=True)
    except FlagsNotReady as exc:
        print(f"{exc}", file=sys.stderr)
        return 2
    agent = create_agent(model, middleware=[flags.middleware()])
    sim = Sim(flags, agent, model, args.fake, int(os.environ.get("SIM_MAX_TOKENS", 300_000)))
    questions = load_questions()
    random.seed(7)
    started = 0
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        futures = [
            pool.submit(sim.run_user, n, questions[(n - 1) % len(questions)])
            for n in range(1, args.users + 1)
        ]
        started = sum(1 for f in futures if f.result())
    flags.close()
    if started < args.users:
        print(f"stopped at token cap after {started} users")
    print_table(sim.rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
